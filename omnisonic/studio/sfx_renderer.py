"""Beat-synced real ESC-50 Foley & high-definition physical modal SFX renderer."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

from omnisonic.conditioners_utils.prompt_parser import TimelineSFXEvent


def _load_real_sfx_pool(sfx_dir: Path) -> dict[str, list[Path]]:
    pool: dict[str, list[Path]] = {}
    if not sfx_dir.exists():
        return pool
    for jpath in sfx_dir.glob("*.json"):
        try:
            meta = json.loads(jpath.read_text(encoding="utf-8"))
            label = meta.get("sfx_label")
            wpath = jpath.with_suffix(".wav")
            if label and wpath.exists():
                pool.setdefault(label, []).append(wpath)
        except Exception:
            continue
    return pool


def _synth_sword_unsheathe(sr: int = 44100, dur_s: float = 1.6) -> torch.Tensor:
    """High-Q inharmonic steel blade modal resonator + metallic friction draw."""
    n = int(sr * dur_s)
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    # Scrape transient (0.0 .. 0.18s)
    noise = torch.randn(n)
    scrape_env = torch.exp(-((t - 0.08) ** 2) / (2 * 0.04 ** 2))
    # High-pass emphasize metallic zing
    scrape = (noise - torch.roll(noise, 2)) * scrape_env * 0.35

    # Inharmonic steel ring modes with subtle shimmer
    modes = [
        (2890.0, 2.8, 0.45),
        (4310.0, 3.6, 0.40),
        (6180.0, 4.8, 0.35),
        (8420.0, 6.2, 0.25),
        (11250.0, 8.0, 0.15),
    ]
    ring = torch.zeros(n, dtype=torch.float32)
    attack = torch.clamp((t - 0.05) / 0.012, 0.0, 1.0)
    for freq, decay, amp in modes:
        ring += amp * torch.sin(2.0 * math.pi * freq * t) * torch.exp(-decay * torch.clamp(t - 0.05, min=0.0))
    mono = scrape + ring * attack * 0.48
    # Stereo width
    r = torch.roll(mono, int(0.004 * sr)) * 0.96
    return torch.stack([mono, r], dim=0)


def _synth_riser_sweep(sr: int = 44100, dur_s: float = 3.0) -> torch.Tensor:
    n = int(sr * dur_s)
    t = torch.linspace(0.0, 1.0, n)
    freq = 90.0 * torch.exp(t * 4.2)
    phase = 2.0 * math.pi * torch.cumsum(freq / sr, dim=0)
    tone = torch.sin(phase) * 0.3 + torch.sin(2.0 * phase) * 0.15
    noise = torch.randn(n) * 0.25
    env = (t ** 2.2) * 0.75
    l = (tone + noise) * env
    r = (tone - noise * 0.6) * env
    return torch.stack([l, r], dim=0)


def _synth_sub_impact(sr: int = 44100, dur_s: float = 2.0) -> torch.Tensor:
    n = int(sr * dur_s)
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    freq = 125.0 * torch.exp(-9.5 * t) + 34.0
    phase = 2.0 * math.pi * torch.cumsum(freq / sr, dim=0)
    sub = torch.tanh(torch.sin(phase) * 1.8) * torch.exp(-2.2 * t) * 0.85
    punch = (torch.randn(n) * torch.exp(-32.0 * t)) * 0.55
    mono = sub + punch
    return torch.stack([mono, mono], dim=0)


def _synth_wind_chime(sr: int = 44100, dur_s: float = 2.4) -> torch.Tensor:
    n = int(sr * dur_s)
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    out = torch.zeros(2, n, dtype=torch.float32)
    freqs = [1567.98, 1760.0, 2093.0, 2349.32, 2637.02, 3135.96]
    for idx, f in enumerate(freqs):
        t0 = idx * 0.14
        dt = torch.clamp(t - t0, min=0.0)
        on = (t >= t0).float()
        sig = (torch.sin(2.0 * math.pi * f * dt) + 0.3 * torch.sin(4.02 * math.pi * f * dt)) * torch.exp(-2.4 * dt) * on * 0.16
        pan_l = math.cos((idx / len(freqs)) * 0.5 * math.pi)
        pan_r = math.sin((idx / len(freqs)) * 0.5 * math.pi)
        out[0] += sig * pan_l
        out[1] += sig * pan_r
    return out


def render_sfx_timeline(
    events: list[TimelineSFXEvent],
    chorus_start_sec: float | None,
    total_samples: int,
    sr: int = 44100,
    seed: int | None = None,
) -> torch.Tensor:
    """Renders real ESC-50 recordings + physical studio SFX onto stereo bus."""
    out = torch.zeros(2, total_samples, dtype=torch.float32)
    if not events and chorus_start_sec is None:
        return out

    rng = random.Random(seed)
    pool = _load_real_sfx_pool(Path("data_cache/raw/normalized/sfx"))

    placed: list[TimelineSFXEvent] = list(events)
    # Automatically lock cinematic riser + sub impact to Chorus drop if any SFX are present!
    if chorus_start_sec is not None and chorus_start_sec > 2.5 and events:
        if all(e.sfx_name != "riser_sweep" for e in placed):
            placed.append(TimelineSFXEvent("riser_sweep", 0, max(0.0, chorus_start_sec - 2.2), chorus_start_sec, gain=0.65, pan=0.0))
        if all(e.sfx_name != "impact_boom" for e in placed):
            placed.append(TimelineSFXEvent("impact_boom", 0, chorus_start_sec, min(total_samples / sr, chorus_start_sec + 1.8), gain=0.75, pan=0.0))

    for ev in placed:
        s0 = max(0, min(total_samples - 1, int(round(ev.start_sec * sr))))
        dur_req = max(0.8, ev.end_sec - ev.start_sec)

        clip: torch.Tensor | None = None
        name = ev.sfx_name
        if name in ("sword_unsheathe", "metal_clash", "blade_whoosh"):
            clip = _synth_sword_unsheathe(sr, dur_s=max(1.4, min(2.5, dur_req)))
        elif name in ("riser_sweep", "reverse_cymbal"):
            clip = _synth_riser_sweep(sr, dur_s=max(1.5, dur_req))
        elif name in ("impact_boom", "sub_drop"):
            clip = _synth_sub_impact(sr, dur_s=1.8)
        elif name == "wind_chime":
            clip = _synth_wind_chime(sr, dur_s=2.4)
        elif name in pool and pool[name]:
            chosen = rng.choice(pool[name])
            try:
                arr, file_sr = sf.read(str(chosen), dtype="float32", always_2d=True)
                w = torch.from_numpy(arr.T)
                if file_sr != sr:
                    w = torchaudio.functional.resample(w, file_sr, sr)
                if w.shape[0] == 1:
                    w = w.repeat(2, 1)
                elif w.shape[0] > 2:
                    w = w[:2]
                target_n = int(round(dur_req * sr))
                if w.shape[-1] < target_n:
                    reps = (target_n // max(1, w.shape[-1])) + 1
                    w = w.repeat(1, reps)
                clip = w[:, :target_n]
                peak = clip.abs().max().item()
                if peak > 1e-4:
                    clip = clip * (0.75 / peak)
            except Exception:
                clip = None

        if clip is None:
            # Fallback to thunder/rain pool or impact
            if "thunder" in pool and pool["thunder"] and "storm" in name:
                arr, file_sr = sf.read(str(rng.choice(pool["thunder"])), dtype="float32", always_2d=True)
                clip = torch.from_numpy(arr.T)[:2]
                if clip.shape[0] == 1:
                    clip = clip.repeat(2, 1)
            else:
                clip = _synth_sub_impact(sr, dur_s=1.2) * 0.5

        n = min(clip.shape[-1], total_samples - s0)
        if n <= 64:
            continue
        seg = clip[:, :n].clone()
        fade = min(int(0.08 * sr), n // 4)
        if fade > 0:
            ramp = torch.linspace(0.0, 1.0, fade)
            seg[:, :fade] *= ramp
            seg[:, -fade:] *= ramp.flip(0)

        angle = (ev.pan + 1.0) * 0.25 * math.pi
        lg, rg = math.cos(angle) * 1.15, math.sin(angle) * 1.15
        out[0, s0 : s0 + n] += seg[0] * lg * ev.gain
        out[1, s0 : s0 + n] += seg[1] * rg * ev.gain

    return out
