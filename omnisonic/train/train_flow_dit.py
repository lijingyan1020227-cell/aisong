"""Stage 2 from-scratch FSDP Rectified Flow training for OmniSonicFlowDiT (~1.22B) & Conditioners."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load

from omnisonic.conditioners_utils.g2p_multilingual import MultilingualLyricTokenizer
from omnisonic.conditioners_utils.prompt_parser import parse_one_line_prompt
from omnisonic.config import OmniSonicConfig
from omnisonic.data.mixer_dataset import build_dataloader
from omnisonic.models.conditioners import OmniSonicConditioner
from omnisonic.models.flow_dit import OmniSonicDiTBlock, OmniSonicFlowDiT
from omnisonic.models.sampler import sample_rectified_flow, spec_to_condition_tensors
from omnisonic.models.vae import SnakeAudioVAE
from omnisonic.train.dist_utils import (
    CheckpointManager,
    EMAModel,
    cleanup_distributed,
    is_preempt_requested,
    register_preemption_handlers,
    setup_distributed,
    wrap_fsdp,
)


class OmniSonicStage2Bundle(nn.Module):
    """Jointly wraps Conditioner + FlowDiT for clean unified FSDP sharding & checkpointing."""

    def __init__(self, cfg: OmniSonicConfig) -> None:
        super().__init__()
        self.conditioner = OmniSonicConditioner(cfg.conditioner, cfg.dit.hidden_size)
        self.dit = OmniSonicFlowDiT(cfg.dit, latent_dim=cfg.vae.latent_dim)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        duration_sec: torch.Tensor,
        bpm: torch.Tensor,
        token_ids: torch.Tensor,
        token_mask: torch.Tensor,
        lang_ids: torch.Tensor,
        instrument_multihot: torch.Tensor,
        sfx_envelope: torch.Tensor,
        sfx_pan: torch.Tensor,
        vocal_style_ids: torch.Tensor,
        prompt_bytes: torch.Tensor,
        drop_lyrics_mask: torch.Tensor | None = None,
        drop_timeline_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        text_seq, valid_mask, frame_cond, global_cond = self.conditioner(
            token_ids=token_ids,
            token_mask=token_mask,
            lang_ids=lang_ids,
            instrument_multihot=instrument_multihot,
            sfx_envelope=sfx_envelope,
            sfx_pan=sfx_pan,
            vocal_style_ids=vocal_style_ids,
            prompt_bytes=prompt_bytes,
            drop_lyrics_mask=drop_lyrics_mask,
            drop_timeline_mask=drop_timeline_mask,
        )
        return self.dit(
            z_t=z_t,
            t=t,
            duration_sec=duration_sec,
            bpm=bpm,
            text_seq=text_seq,
            text_mask=valid_mask,
            frame_cond=frame_cond,
            global_cond=global_cond,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OmniSonicFlowDiT (1.2B) with FSDP & Rectified Flow")
    parser.add_argument("--config", type=Path, default=Path("configs/flagship_1_2b.yaml"))
    parser.add_argument("--shards", type=str, default="")
    parser.add_argument("--vae-ckpt", type=Path, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--gcs-bucket", type=str, default=os.environ.get("OMNISONIC_BUCKET", ""))
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--vram-fraction", type=float, default=1.0)
    parser.add_argument("--synthetic-debug", action="store_true")
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()

    register_preemption_handlers()
    rank, world_size, local_rank, device = setup_distributed()
    if args.vram_fraction < 1.0 and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, device=device)
    cfg = OmniSonicConfig.from_yaml(args.config)
    max_steps = args.max_steps or cfg.train.max_dit_steps

    # Frozen Stage 1 SnakeAudioVAE
    vae = SnakeAudioVAE(cfg.vae).to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    vae_ckpt_path = args.vae_ckpt or (args.ckpt_dir / "production" / "vae.safetensors")
    if vae_ckpt_path.exists():
        vae.load_state_dict(safetensors_load(str(vae_ckpt_path)), strict=False)
    else:
        vae_mgr = CheckpointManager(args.ckpt_dir, stage="vae", gcs_bucket=args.gcs_bucket)
        _, vae_state = vae_mgr.load_latest(rank=rank)
        if vae_state is not None:
            vae.load_state_dict(vae_state, strict=False)

    bundle = OmniSonicStage2Bundle(cfg)
    ckpt_mgr = CheckpointManager(args.ckpt_dir, stage="flow_dit", gcs_bucket=args.gcs_bucket)
    start_step, dit_state = ckpt_mgr.load_latest(rank=rank)
    if dit_state is not None:
        bundle.load_state_dict(dit_state, strict=False)

    bundle = wrap_fsdp(
        bundle,
        block_cls=OmniSonicDiTBlock,
        precision=cfg.train.precision,
        sharding=cfg.train.fsdp_sharding,
        activation_checkpointing=cfg.train.activation_checkpointing,
        device=device,
    )

    ema = EMAModel(bundle, decay=cfg.train.ema_decay)
    optimizer = torch.optim.AdamW(
        bundle.parameters(),
        lr=cfg.train.lr_dit,
        betas=(0.9, 0.95),
        weight_decay=cfg.train.weight_decay,
    )

    use_bf16 = cfg.train.precision == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    loader = iter(
        build_dataloader(
            cfg,
            shard_dir_or_glob=args.shards or None,
            segment_sec=cfg.train.dit_segment_sec,
            synthetic_debug=args.synthetic_debug,
        )
    )

    if rank == 0:
        est = cfg.parameter_count_estimate()
        print(f"[flow_dit] Config={cfg.model_name}, est_stage2_params={est['stage2_total_est']:,}, world={world_size}")

    optimizer.zero_grad(set_to_none=True)
    for step in range(start_step + 1, max_steps + 1):
        # Cosine LR with linear warmup
        if step <= cfg.train.warmup_steps:
            lr_mult = step / float(max(1, cfg.train.warmup_steps))
        else:
            progress = (step - cfg.train.warmup_steps) / float(max(1, max_steps - cfg.train.warmup_steps))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159265)).item())
        for pg in optimizer.param_groups:
            pg["lr"] = cfg.train.lr_dit * lr_mult

        total_loss = 0.0
        for micro in range(cfg.train.grad_accum_steps):
            batch = next(loader)
            wav = batch["wav"].to(device, non_blocking=True)
            with torch.no_grad():
                posterior, _ = vae.encode(wav)
                z_1 = posterior.sample() * cfg.vae.latent_scale  # [B, C_z, T]

            bsz = z_1.shape[0]
            z_0 = torch.randn_like(z_1)
            # Logit-normal timestep sampling (Rectified Flow best practice)
            t = torch.sigmoid(torch.randn(bsz, device=device, dtype=torch.float32))
            t_view = t.view(bsz, 1, 1).to(z_1.dtype)
            z_t = (1.0 - t_view) * z_0 + t_view * z_1
            v_target = z_1 - z_0

            # Multi-stream CFG dropout
            r = torch.rand(bsz, device=device)
            drop_all = r < cfg.train.cfg_drop_all
            drop_lyrics = drop_all | ((r >= cfg.train.cfg_drop_all) & (r < cfg.train.cfg_drop_all + cfg.train.cfg_drop_lyrics))
            drop_timeline = drop_all | (
                (r >= cfg.train.cfg_drop_all + cfg.train.cfg_drop_lyrics)
                & (r < cfg.train.cfg_drop_all + cfg.train.cfg_drop_lyrics + cfg.train.cfg_drop_timeline)
            )

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                v_pred = bundle(
                    z_t=z_t.to(amp_dtype),
                    t=t.to(amp_dtype),
                    duration_sec=batch["duration_sec"].to(device, dtype=amp_dtype),
                    bpm=batch["bpm"].to(device, dtype=amp_dtype),
                    token_ids=batch["token_ids"].to(device),
                    token_mask=batch["token_mask"].to(device),
                    lang_ids=batch["lang_id"].to(device),
                    instrument_multihot=batch["instrument_multihot"].to(device, dtype=amp_dtype),
                    sfx_envelope=batch["sfx_envelope"].to(device, dtype=amp_dtype),
                    sfx_pan=batch["sfx_pan"].to(device, dtype=amp_dtype),
                    vocal_style_ids=batch["vocal_style_ids"].to(device),
                    prompt_bytes=batch["prompt_bytes"].to(device),
                    drop_lyrics_mask=drop_lyrics,
                    drop_timeline_mask=drop_timeline,
                )
                loss = F.mse_loss(v_pred.float(), v_target.float()) / float(cfg.train.grad_accum_steps)

            loss.backward()
            total_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(bundle.parameters(), cfg.train.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        ema.update(bundle)

        if rank == 0 and (step % 10 == 0 or step == max_steps):
            print(f"[flow_dit][step {step}/{max_steps}] rf_mse={total_loss:.5f} lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)

        if (step % cfg.train.save_every_steps == 0) or (step == max_steps) or is_preempt_requested():
            ckpt_mgr.save(
                step,
                ema.shadow,
                rank=rank,
                promote_filename="flow_dit_ema.safetensors" if args.promote else None,
            )
            if is_preempt_requested():
                break

        if rank == 0 and step % cfg.train.sample_every_steps == 0 and world_size == 1:
            # Render quick verification clip on single-GPU runs
            raw_bundle = bundle.module if hasattr(bundle, "module") else bundle
            spec = parse_one_line_prompt("日系搖滾女聲，前奏雷雨與拔刀音效，電吉他配大提琴", duration_sec=6.0)
            tok = MultilingualLyricTokenizer(cfg.conditioner.vocab_size)
            nf = cfg.duration_to_frames(6.0)
            cond_t = spec_to_condition_tensors(
                spec, nf, cfg.frame_rate, cfg.conditioner.num_instruments, cfg.conditioner.num_sfx, tok, device
            )
            wav_sample = sample_rectified_flow(
                vae, raw_bundle.conditioner, raw_bundle.dit, cond_t, num_frames=nf, steps=8, seed=42
            )
            sample_dir = args.ckpt_dir / "samples"
            sample_dir.mkdir(parents=True, exist_ok=True)
            import soundfile as sf
            sf.write(sample_dir / f"step_{step:07d}.wav", wav_sample[0].cpu().numpy().T, cfg.vae.sample_rate)

    if args.promote and rank == 0:
        ckpt_mgr.promote_latest("flow_dit_ema.safetensors")

    cleanup_distributed()


if __name__ == "__main__":
    main()
