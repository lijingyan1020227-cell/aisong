"""Procedural Dynamic Stem + SFX + Vocal Mixer and WebDataset/Synthetic DataLoader."""

from __future__ import annotations

import io
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import DataLoader, IterableDataset

from omnisonic.conditioners_utils.g2p_multilingual import MultilingualLyricTokenizer
from omnisonic.conditioners_utils.taxonomy import (
    INSTRUMENT_TO_ID,
    LANG_TO_ID,
    SFX_TO_ID,
    VOCAL_STYLE_TO_ID,
)
from omnisonic.config import OmniSonicConfig


def _schroeder_reverb(wav: torch.Tensor, sr: int = 44100, wet: float = 0.14) -> torch.Tensor:
    """Lightweight deterministic stereo delay-feedback bus to glue stems + vocals + SFX."""
    delays = (int(0.0297 * sr), int(0.0371 * sr), int(0.0411 * sr))
    out = wav.clone()
    acc = torch.zeros_like(wav)
    for idx, d in enumerate(delays):
        if d < wav.shape[-1]:
            shifted = torch.zeros_like(wav)
            shifted[:, d:] = wav[:, :-d] * (0.45 ** (idx + 1))
            # Flip stereo slightly for natural width
            if idx % 2 == 1:
                shifted = shifted.flip(0)
            acc = acc + shifted
    return (1.0 - wet) * out + wet * (acc / len(delays))


class ProceduralStemSFXMixer:
    """Dynamically pitch-aligns, mixes, pans, and sidechains vocal + instrument stems + SFX."""

    def __init__(self, cfg: OmniSonicConfig) -> None:
        self.cfg = cfg
        self.sr = cfg.vae.sample_rate
        self.tokenizer = MultilingualLyricTokenizer(cfg.conditioner.vocab_size)

    def _fit_length(self, wav: torch.Tensor, target_len: int) -> torch.Tensor:
        cur = wav.shape[-1]
        if cur == target_len:
            return wav
        if cur > target_len:
            start = random.randint(0, cur - target_len)
            return wav[:, start : start + target_len]
        repeats = (target_len // max(1, cur)) + 1
        return wav.repeat(1, repeats)[:, :target_len]

    def mix_episode(
        self,
        vocal_item: dict[str, Any] | None,
        stem_items: list[dict[str, Any]],
        sfx_items: list[dict[str, Any]],
        target_sec: float,
    ) -> dict[str, Any]:
        target_samples = int(round(target_sec * self.sr))
        rem = target_samples % self.cfg.vae.hop_length
        if rem != 0:
            target_samples += self.cfg.vae.hop_length - rem
        num_frames = target_samples // self.cfg.vae.hop_length
        frame_rate = self.sr / float(self.cfg.vae.hop_length)

        target_key = random.randint(0, 11)
        target_bpm = float(random.choice([78, 92, 110, 120, 128, 142, 160]))

        inst_mh = torch.zeros(num_frames, self.cfg.conditioner.num_instruments, dtype=torch.float32)
        sfx_env = torch.zeros(num_frames, self.cfg.conditioner.num_sfx, dtype=torch.float32)
        sfx_pan = torch.zeros(num_frames, 2, dtype=torch.float32)
        vocal_ids = torch.zeros(num_frames, dtype=torch.long)

        inst_bus = torch.zeros(2, target_samples, dtype=torch.float32)
        inst_names: list[str] = []
        for s in stem_items:
            wav = self._fit_length(s["wav"], target_samples)
            src_key = int(s.get("key_semitone", target_key))
            semi_diff = ((target_key - src_key + 6) % 12) - 6
            if abs(semi_diff) > 0 and abs(semi_diff) <= 3 and s.get("stem_role") != "drums":
                try:
                    ratio = 2.0 ** (float(semi_diff) / 12.0)
                    orig_f = max(400, int(round(2000.0 * ratio)))
                    wav = torchaudio.functional.resample(wav, orig_f, 2000, lowpass_filter_width=16)
                    wav = self._fit_length(wav, target_samples)
                except Exception:
                    pass
            gain = random.uniform(0.45, 0.85)
            inst_bus = inst_bus + wav * gain
            for iname in s.get("instruments", ["piano"]):
                iid = INSTRUMENT_TO_ID.get(iname, 0)
                if iid > 0:
                    inst_mh[:, iid] = 1.0
                    if iname not in inst_names:
                        inst_names.append(iname)

        vocal_bus = torch.zeros(2, target_samples, dtype=torch.float32)
        lyrics = ""
        lang = "instrumental"
        v_style = "none"
        if vocal_item is not None:
            v_wav = self._fit_length(vocal_item["wav"], target_samples)
            vocal_bus = vocal_bus + v_wav * random.uniform(0.85, 1.15)
            lang = vocal_item.get("language", "zh")
            v_style = vocal_item.get("vocal_style", "female_pop")
            lyrics = vocal_item.get("lyrics", "<vocalise:ah>")
            vid = VOCAL_STYLE_TO_ID.get(v_style, 1)
            # Active vocal energy mask per latent frame for sidechain & vocal-style timeline
            v_energy = v_wav.abs().mean(dim=0).view(num_frames, self.cfg.vae.hop_length).mean(dim=-1)
            active = v_energy > 0.01
            vocal_ids[active] = vid
            # Gentle -2dB sidechain ducking on instruments when vocals sing
            env_up = active.float().repeat_interleave(self.cfg.vae.hop_length)[:target_samples]
            inst_bus = inst_bus * (1.0 - 0.20 * env_up.unsqueeze(0))

        sfx_bus = torch.zeros(2, target_samples, dtype=torch.float32)
        sfx_descs: list[str] = []
        for sfx in sfx_items:
            swav = sfx["wav"]
            slen = min(swav.shape[-1], target_samples // 2)
            if slen < 1024:
                continue
            start_samp = random.randint(0, max(0, target_samples - slen))
            pan_val = random.uniform(-0.7, 0.7)
            angle = (pan_val + 1.0) * 0.25 * math.pi
            lg, rg = math.cos(angle), math.sin(angle)
            gain = random.uniform(0.55, 0.95)
            seg = swav[:, :slen] * gain
            # Smooth fade in/out
            fade = min(2048, slen // 4)
            if fade > 0:
                ramp = torch.linspace(0.0, 1.0, fade)
                seg[:, :fade] *= ramp
                seg[:, -fade:] *= ramp.flip(0)
            sfx_bus[0, start_samp : start_samp + slen] += seg[0] * lg
            sfx_bus[1, start_samp : start_samp + slen] += seg[1] * rg

            sname = sfx.get("sfx_label", "rain")
            sid = SFX_TO_ID.get(sname, 0)
            if sid > 0:
                f0 = int(start_samp // self.cfg.vae.hop_length)
                f1 = min(num_frames, int((start_samp + slen) // self.cfg.vae.hop_length) + 1)
                span = max(1, f1 - f0)
                win = torch.hann_window(max(2, span))[:span] * gain
                sfx_env[f0:f1, sid] = torch.maximum(sfx_env[f0:f1, sid], win)
                sfx_pan[f0:f1, 0] += lg * win
                sfx_pan[f0:f1, 1] += rg * win
                sfx_descs.append(f"{start_samp / self.sr:.1f}s:{sname}")

        mix = _schroeder_reverb(inst_bus + vocal_bus, sr=self.sr, wet=0.14) + sfx_bus
        peak = mix.abs().max().item()
        if peak > 1e-5:
            mix = mix * (0.88 / max(peak, 1.0))
        mix = torch.tanh(mix)

        prompt = f"{lang} {v_style} {', '.join(inst_names)} sfx: {', '.join(sfx_descs)}"
        tokens, mask = self.tokenizer.batch_encode([lyrics], languages=[lang], max_len=self.cfg.conditioner.max_text_len)
        raw_bytes = list(prompt.encode("utf-8")[: self.cfg.conditioner.free_text_max_bytes])
        b_pad = [b + 1 for b in raw_bytes] + [0] * (self.cfg.conditioner.free_text_max_bytes - len(raw_bytes))

        return {
            "wav": mix,
            "token_ids": torch.tensor(tokens[0], dtype=torch.long),
            "token_mask": torch.tensor(mask[0], dtype=torch.bool),
            "lang_id": torch.tensor(LANG_TO_ID.get(lang, 0), dtype=torch.long),
            "instrument_multihot": inst_mh,
            "sfx_envelope": sfx_env,
            "sfx_pan": sfx_pan,
            "vocal_style_ids": vocal_ids,
            "prompt_bytes": torch.tensor(b_pad, dtype=torch.long),
            "duration_sec": torch.tensor(target_samples / float(self.sr), dtype=torch.float32),
            "bpm": torch.tensor(target_bpm, dtype=torch.float32),
        }


class SyntheticMusicDebugDataset(IterableDataset):
    """Deterministic procedural harmonic+vocal-formant+SFX dataset for offline CI & pipeline smoke tests."""

    def __init__(self, cfg: OmniSonicConfig, segment_sec: float) -> None:
        super().__init__()
        self.cfg = cfg
        self.segment_sec = segment_sec
        self.mixer = ProceduralStemSFXMixer(cfg)

    def _synth_tone(self, freq: float, length: int) -> torch.Tensor:
        t = torch.arange(length, dtype=torch.float32) / float(self.cfg.vae.sample_rate)
        sig = 0.3 * torch.sin(2 * math.pi * freq * t) + 0.12 * torch.sin(4 * math.pi * freq * t)
        return torch.stack([sig, sig * 0.92], dim=0)

    def __iter__(self):
        sr = self.cfg.vae.sample_rate
        n_samp = int(round(self.segment_sec * sr))
        rem = n_samp % self.cfg.vae.hop_length
        if rem != 0:
            n_samp += self.cfg.vae.hop_length - rem
        while True:
            vocal = {
                "wav": self._synth_tone(random.choice([261.6, 293.7, 329.6, 392.0]), n_samp),
                "language": random.choice(["zh", "en", "ja", "vocalise"]),
                "vocal_style": random.choice(["female_pop", "female_anime_rock", "vocalise_angelic_ah"]),
                "lyrics": "[Verse] <vocalise:ah> [Chorus] <vocalise:oh>",
            }
            stems = [
                {
                    "wav": self._synth_tone(random.choice([130.8, 164.8, 196.0]), n_samp),
                    "instruments": [random.choice(["piano", "electric_guitar", "guzheng", "cello"])],
                    "key_semitone": 0,
                }
            ]
            sfx = [
                {
                    "wav": torch.randn(2, sr) * 0.15,
                    "sfx_label": random.choice(["rain", "thunder", "sword_unsheathe"]),
                }
            ]
            yield self.mixer.mix_episode(vocal, stems, sfx, target_sec=self.segment_sec)


class WebDatasetMusicIterable(IterableDataset):
    """Streams WebDataset .tar shards (local or gs:// via pipe) and applies dynamic Stem+SFX mixing."""

    def __init__(self, cfg: OmniSonicConfig, shard_urls: list[str], segment_sec: float) -> None:
        super().__init__()
        self.cfg = cfg
        self.shard_urls = shard_urls
        self.segment_sec = segment_sec
        self.mixer = ProceduralStemSFXMixer(cfg)

    def __iter__(self):
        import webdataset as wds

        vocal_pool: list[dict[str, Any]] = []
        stem_pool: list[dict[str, Any]] = []
        sfx_pool: list[dict[str, Any]] = []

        dataset = (
            wds.WebDataset(self.shard_urls, resampled=True, handler=wds.warn_and_continue)
            .shuffle(100)
        )
        for sample in dataset:
            if "wav" not in sample or "json" not in sample:
                continue
            wav_np, sr = sf.read(io.BytesIO(sample["wav"]), dtype="float32", always_2d=True)
            wav = torch.from_numpy(wav_np.T)
            if sr != self.cfg.vae.sample_rate:
                wav = torchaudio.functional.resample(wav, sr, self.cfg.vae.sample_rate)
            meta = json.loads(sample["json"].decode("utf-8"))
            item = {"wav": wav, **meta}

            dom = meta.get("domain", "songs")
            if dom == "vocals":
                vocal_pool = (vocal_pool + [item])[-32:]
            elif dom == "stems":
                stem_pool = (stem_pool + [item])[-48:]
            elif dom == "sfx":
                sfx_pool = (sfx_pool + [item])[-48:]

            if (vocal_pool or stem_pool) and random.random() < self.cfg.data.mix_probability:
                v_pick = random.choice(vocal_pool) if vocal_pool and random.random() < 0.8 else None
                s_picks = random.sample(stem_pool, k=min(len(stem_pool), random.randint(1, self.cfg.data.max_stems_per_mix))) if stem_pool else [item]
                x_picks = random.sample(sfx_pool, k=min(len(sfx_pool), random.randint(0, self.cfg.data.max_sfx_per_mix))) if sfx_pool else []
                yield self.mixer.mix_episode(v_pick, s_picks, x_picks, target_sec=self.segment_sec)
            else:
                yield self.mixer.mix_episode(
                    item if dom == "vocals" else None,
                    [item] if dom != "vocals" else [],
                    [],
                    target_sec=self.segment_sec,
                )


def _collate_pad_text(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    max_s = max(b["token_ids"].shape[0] for b in batch)
    padded_tok, padded_mask = [], []
    for b in batch:
        pad_n = max_s - b["token_ids"].shape[0]
        padded_tok.append(torch.nn.functional.pad(b["token_ids"], (0, pad_n), value=0))
        padded_mask.append(torch.nn.functional.pad(b["token_mask"], (0, pad_n), value=False))
    out: dict[str, torch.Tensor] = {
        "token_ids": torch.stack(padded_tok, dim=0),
        "token_mask": torch.stack(padded_mask, dim=0),
    }
    for k in batch[0]:
        if k not in ("token_ids", "token_mask"):
            out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out


def build_dataloader(
    cfg: OmniSonicConfig,
    shard_dir_or_glob: str | None,
    segment_sec: float,
    synthetic_debug: bool = False,
) -> DataLoader:
    if synthetic_debug or not shard_dir_or_glob:
        ds: IterableDataset = SyntheticMusicDebugDataset(cfg, segment_sec=segment_sec)
    else:
        p = Path(shard_dir_or_glob)
        if p.is_dir():
            urls = sorted(str(f) for f in p.glob("*.tar"))
        else:
            urls = sorted(str(f) for f in Path().glob(shard_dir_or_glob)) if not shard_dir_or_glob.startswith("gs://") else [shard_dir_or_glob]
        if not urls:
            ds = SyntheticMusicDebugDataset(cfg, segment_sec=segment_sec)
        else:
            ds = WebDatasetMusicIterable(cfg, shard_urls=urls, segment_sec=segment_sec)

    return DataLoader(
        ds,
        batch_size=cfg.train.batch_size_per_gpu,
        num_workers=cfg.data.num_workers,
        collate_fn=_collate_pad_text,
        pin_memory=torch.cuda.is_available(),
    )
