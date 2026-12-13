"""Strongly-typed YAML configuration and parameter estimator for OmniSonic."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class VAEConfig:
    sample_rate: int = 44100
    audio_channels: int = 2
    latent_dim: int = 64
    hop_length: int = 2048
    base_channels: int = 64
    channel_mults: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    strides: list[int] = field(default_factory=lambda: [4, 4, 8, 8, 2])
    latent_scale: float = 0.75
    kl_weight: float = 1e-4

    def validate(self) -> None:
        if len(self.channel_mults) != len(self.strides):
            raise ValueError("channel_mults and strides must have identical length")
        prod = 1
        for s in self.strides:
            if s % 2 != 0:
                raise ValueError(f"All VAE strides must be even for exact bijection, got {s}")
            prod *= s
        if prod != self.hop_length:
            raise ValueError(f"Product of strides ({prod}) must equal hop_length ({self.hop_length})")


@dataclass
class ConditionerConfig:
    vocab_size: int = 4096
    d_model: int = 1024
    n_layers: int = 8
    n_heads: int = 16
    max_text_len: int = 512
    num_instruments: int = 96
    num_sfx: int = 80
    num_vocal_styles: int = 24
    num_languages: int = 6
    free_text_max_bytes: int = 128


@dataclass
class DiTConfig:
    hidden_size: int = 1536
    depth: int = 26
    num_heads: int = 24
    mlp_ratio: float = 2.6667
    ada_bottleneck: int = 384
    max_frames: int = 4096
    max_align_pos: float = 1024.0
    rope_base: float = 10000.0
    default_steps: int = 24
    default_sway_coef: float = 1.5

    @property
    def intermediate_size(self) -> int:
        raw = int(round(self.hidden_size * self.mlp_ratio))
        # Align to multiple of 64 for tensor core efficiency
        return ((raw + 63) // 64) * 64


@dataclass
class TrainConfig:
    precision: str = "bf16"
    fsdp_sharding: str = "FULL_SHARD"
    activation_checkpointing: bool = True
    ema_decay: float = 0.9999
    lr_vae: float = 1.5e-4
    lr_dit: float = 1.0e-4
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    warmup_steps: int = 2000
    disc_start_step: int = 5000
    batch_size_per_gpu: int = 4
    grad_accum_steps: int = 2
    vae_segment_sec: float = 4.0
    dit_segment_sec: float = 60.0
    cfg_drop_all: float = 0.10
    cfg_drop_lyrics: float = 0.10
    cfg_drop_timeline: float = 0.10
    save_every_steps: int = 1000
    sample_every_steps: int = 2000
    max_vae_steps: int = 120000
    max_dit_steps: int = 300000


@dataclass
class DataConfig:
    num_workers: int = 4
    mix_probability: float = 0.50
    max_sfx_per_mix: int = 4
    max_stems_per_mix: int = 6
    target_lufs_rms: float = 0.16


@dataclass
class OmniSonicConfig:
    model_name: str = "OmniSonic-1.2B"
    vae: VAEConfig = field(default_factory=VAEConfig)
    conditioner: ConditionerConfig = field(default_factory=ConditionerConfig)
    dit: DiTConfig = field(default_factory=DiTConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    @property
    def frame_rate(self) -> float:
        return self.vae.sample_rate / float(self.vae.hop_length)

    def duration_to_frames(self, duration_sec: float) -> int:
        frames = max(1, int(round(duration_sec * self.frame_rate)))
        return min(frames, self.dit.max_frames)

    def parameter_count_estimate(self) -> dict[str, int]:
        d = self.dit.hidden_size
        mlp_h = self.dit.intermediate_size
        b = self.dit.ada_bottleneck
        # Self-attn (4*d^2) + Cross-attn (4*d^2) + SwiGLU (3*d*mlp_h) + AdaLN (d*b + b*6*d)
        per_block = 8 * d * d + 3 * d * mlp_h + d * b + b * 6 * d
        dit_blocks = self.dit.depth * per_block
        cd = self.conditioner.d_model
        # Cond transformer: 8 * (4*cd^2 + 3*cd*(cd*8/3))
        cond_mlp = ((int(round(cd * 2.6667)) + 63) // 64) * 64
        cond_blocks = self.conditioner.n_layers * (4 * cd * cd + 3 * cd * cond_mlp)
        cond_misc = (
            self.conditioner.vocab_size * cd
            + cd * d
            + (self.conditioner.num_instruments + self.conditioner.num_sfx + 2) * d
            + 12 * d * d
        )
        stage2_total = dit_blocks + cond_blocks + cond_misc

        # Stage 1 rough estimate
        c = self.vae.base_channels
        stage1_est = 0
        for m in self.vae.channel_mults:
            ch = c * m
            stage1_est += 2 * (3 * (7 * ch * ch + ch * ch) + 2 * ch * (ch * 2) * 4)
        return {
            "stage1_vae_est": int(stage1_est),
            "stage2_dit_blocks_est": int(dit_blocks),
            "stage2_conditioners_est": int(cond_blocks + cond_misc),
            "stage2_total_est": int(stage2_total),
        }

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OmniSonicConfig":
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        cfg = cls(
            model_name=raw.get("model_name", "OmniSonic-1.2B"),
            vae=VAEConfig(**raw.get("vae", {})),
            conditioner=ConditionerConfig(**raw.get("conditioner", {})),
            dit=DiTConfig(**raw.get("dit", {})),
            train=TrainConfig(**raw.get("train", {})),
            data=DataConfig(**raw.get("data", {})),
        )
        cfg.vae.validate()
        return cfg
