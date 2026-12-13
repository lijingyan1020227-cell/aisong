"""Continuous unbroken studio human phrase vocal engine for natural zero-splice singing."""

from __future__ import annotations

import math
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from omnisonic.conditioners_utils.prompt_parser import ParsedSongSpec
from omnisonic.studio.opencpop_singer import _pitch_shift_formant_locked, _wsola_time_stretch

_PHRASE_BANK_CACHE: tuple[int, list[dict]] | None = None


def load_continuous_phrase_bank() -> list[dict] | None:
    global _PHRASE_BANK_CACHE
    bank_p = Path(os.environ.get("OMNISONIC_PHRASE_BANK", "data_cache/opencpop_bank/continuous_phrases.pt"))
    if not bank_p.exists():
        return None
    mtime = bank_p.stat().st_mtime_ns
    if _PHRASE_BANK_CACHE is not None and _PHRASE_BANK_CACHE[0] == mtime:
        return _PHRASE_BANK_CACHE[1]
    try:
        data = torch.load(str(bank_p), map_location="cpu", weights_only=False)
        phrases = data.get("phrases") if isinstance(data, dict) else None
        if not phrases:
            return None
        _PHRASE_BANK_CACHE = (mtime, phrases)
        return phrases
    except Exception:
        return None


def _compute_best_key_shift(clip: dict, song_root_pc: int, song_scale: str) -> tuple[float, float]:
    """Finds minimal pitch-class shift in [-2.5, +2.5] aligning phrase into song key (tonic > 4th/5th)."""
    eff_src = int(clip["src_root_pc"])
    c_scale = str(clip.get("src_scale", "minor"))
    if c_scale == "major" and song_scale != "major":
        eff_src = (eff_src - 3) % 12
    elif c_scale == "minor" and song_scale == "major":
        eff_src = (eff_src + 3) % 12

    candidates = [
        (0.0, song_root_pc),
        (0.35, (song_root_pc + 7) % 12),
        (0.40, (song_root_pc + 5) % 12),
    ]
    best_cost = 1e9
    best_shift = 0.0
    for pen, tgt_pc in candidates:
        diff = float(((tgt_pc - eff_src + 6) % 12) - 6)
        cost = pen + abs(diff) * 0.28 + (3.0 if abs(diff) > 2.5 else 0.0)
        if cost < best_cost:
            best_cost = cost
            best_shift = diff
    return best_shift, best_cost


def _lowpass_stereo_soft(wav: torch.Tensor, sr: int = 44100, lp_hz: float = 4800.0) -> torch.Tensor:
    n = wav.shape[-1]
    if n < 32:
        return wav
    spec = torch.fft.rfft(wav, dim=-1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sr), device=wav.device)
    gain = 1.0 / torch.sqrt(1.0 + (freqs / lp_hz) ** 6)
    return torch.fft.irfft(spec * gain.unsqueeze(0), n=n, dim=-1)


def render_continuous_phrase_vocals(
    spec: ParsedSongSpec,
    section_bars: list[tuple[str, int, int]],
    song_root_pc: int,
    song_scale: str,
    total_samples: int,
    sr: int = 44100,
    seed: int | None = None,
) -> tuple[torch.Tensor, dict[int, list[int]], str, list[dict]] | None:
    """Renders unbroken studio human vocal phrases, returning (stereo_vox, bar_sung_pcs, lyrics, timeline)."""
    phrases = load_continuous_phrase_bank()
    if not phrases or spec.language == "instrumental":
        return None

    rng = random.Random(seed)
    is_male = spec.vocal_style.startswith("male")
    sec_per_beat = 60.0 / max(40.0, spec.bpm)
    total_bars = max(4, int(round((total_samples / float(sr)) / (4.0 * sec_per_beat))))

    pools: dict[str, list[int]] = {"Verse": [], "PreChorus": [], "Chorus": []}
    for idx, ph in enumerate(phrases):
        pools.setdefault(ph.get("role", "Verse"), []).append(idx)

    lead_mono = torch.zeros(total_samples, dtype=torch.float32)
    chorus_double_l = torch.zeros(total_samples, dtype=torch.float32)
    chorus_double_r = torch.zeros(total_samples, dtype=torch.float32)
    bar_sung_pcs: dict[int, list[int]] = {}
    used_indices: set[int] = set()

    lyric_sections: dict[str, list[str]] = {}
    timeline: list[dict] = []

    has_chorus = False
    for sec_name, sec_b0, sec_b1 in section_bars:
        if sec_name == "Intro":
            timeline.append({
                "section": "Intro",
                "start_sec": round(sec_b0 * 4.0 * sec_per_beat, 2),
                "end_sec": round(sec_b1 * 4.0 * sec_per_beat, 2),
                "lines": ["(前奏器樂 / 音效開場)"],
            })
            continue

        role_key = "Chorus" if sec_name == "Chorus" else ("PreChorus" if sec_name == "PreChorus" else "Verse")
        cand_indices = pools.get(role_key) or list(range(len(phrases)))
        sec_lines_out: list[str] = []

        # On Outro >= 1 bar, sing one warm closing phrase up to (total_sec - 1.2s) then fade
        if sec_name == "Outro":
            windows = [(sec_b0, min(total_bars, sec_b0 + 2))]
        else:
            windows = []
            b = sec_b0
            while b < sec_b1:
                win_b1 = min(sec_b1, b + 2)
                windows.append((b, win_b1))
                b = win_b1

        for win_idx, (wb0, wb1) in enumerate(windows):
            win_bars = max(1, wb1 - wb0)
            t0_sec = wb0 * 4.0 * sec_per_beat
            raw_win_dur = win_bars * 4.0 * sec_per_beat
            if sec_name == "Outro":
                max_end_sec = max(t0_sec + 1.8, (total_samples / float(sr)) - 1.4)
                tgt_dur_sec = min(raw_win_dur * 0.92, max_end_sec - t0_sec)
            else:
                tgt_dur_sec = raw_win_dur * 0.94

            s0 = max(0, int(round(t0_sec * sr)))
            tgt_samp = min(total_samples - s0, int(round(tgt_dur_sec * sr)))
            if tgt_samp < int(1.0 * sr) or s0 >= total_samples:
                continue

            # Score all unused candidate phrases in this role pool by duration fit (~1.0x) & key proximity
            scored: list[tuple[float, int, float]] = []
            avail = [idx for idx in cand_indices if idx not in used_indices]
            if not avail:
                avail = list(range(len(phrases)))
            for idx in avail:
                clip = phrases[idx]
                ratio = tgt_dur_sec / max(0.5, float(clip["dur_sec"]))
                dur_pen = abs(math.log(max(0.45, min(2.2, ratio)))) * 2.4
                if ratio < 0.72 or ratio > 1.38:
                    dur_pen += 1.6
                shift, k_cost = _compute_best_key_shift(clip, song_root_pc, song_scale)
                jitter = rng.uniform(0.0, 0.25)
                scored.append((dur_pen + k_cost + jitter, idx, shift))

            scored.sort(key=lambda x: x[0])
            top_k = scored[: min(3, len(scored))]
            _, chosen_idx, semi_shift = rng.choice(top_k)
            used_indices.add(chosen_idx)
            clip = phrases[chosen_idx]

            eff_shift = semi_shift - (5.0 if is_male else 0.0)
            wav = clip["pcm"].float() / 32767.0
            if abs(eff_shift) >= 0.08:
                wav = _pitch_shift_formant_locked(wav, eff_shift, sr=sr)

            if wav.numel() < tgt_samp:
                stretched = _wsola_time_stretch(wav, tgt_samp, win_len=1984, search_tol=360)
            else:
                # Slight natural tempo compress via WSOLA without dropping onset/tail
                stretched = _wsola_time_stretch(wav, tgt_samp, win_len=1984, search_tol=360)

            n_p = min(tgt_samp, stretched.numel(), total_samples - s0)
            seg = stretched[:n_p].clone()
            att = min(int(0.025 * sr), n_p // 6)
            rel = min(int(0.045 * sr), n_p // 4)
            if att > 4:
                seg[:att] *= torch.sin(torch.linspace(0.0, math.pi / 2.0, att)) ** 2
            if rel > 4:
                seg[-rel:] *= torch.cos(torch.linspace(0.0, math.pi / 2.0, rel)) ** 2

            dyn = 1.05 if sec_name == "Chorus" else (0.96 if sec_name == "PreChorus" else (0.85 if sec_name == "Outro" else 0.92))
            lead_mono[s0 : s0 + n_p] += seg * dyn

            # Track bar-level transposed dominant pitch classes for vocal-locked accompaniment
            shift_int = int(round(eff_shift))
            hpcs = clip.get("half_pcs") or [[song_root_pc], [song_root_pc]]
            bar_sung_pcs[wb0] = [(pc + shift_int) % 12 for pc in hpcs[0]]
            if win_bars >= 2 and wb0 + 1 < total_bars:
                bar_sung_pcs[wb0 + 1] = [(pc + shift_int) % 12 for pc in hpcs[-1]]

            # Lush Stereo Double-Tracking on Chorus sides ONLY (fast modulated delay, zero Mid phase smear!)
            if sec_name == "Chorus" and n_p > 512:
                has_chorus = True
                t_ax = torch.arange(n_p, dtype=torch.float32) / float(sr)
                mod = 0.00055 * sr * torch.sin(2.0 * math.pi * 0.85 * t_ax)
                idx_d = (torch.arange(n_p, dtype=torch.float32) - mod).clamp(0.0, float(n_p - 1))
                lo_d = torch.floor(idx_d).long()
                hi_d = (lo_d + 1).clamp(max=n_p - 1)
                fr_d = idx_d - lo_d.float()
                dt_mod = (1.0 - fr_d) * seg[lo_d] + fr_d * seg[hi_d]
                d1 = int(0.014 * sr)
                d2 = int(0.022 * sr)
                n_d1 = min(max(0, n_p - d1), dt_mod.numel())
                n_d2 = min(max(0, n_p - d2), seg.numel())
                if n_d1 > 0:
                    chorus_double_l[s0 + d1 : s0 + d1 + n_d1] += dt_mod[:n_d1] * dyn
                if n_d2 > 0:
                    chorus_double_r[s0 + d2 : s0 + d2 + n_d2] += seg[:n_d2] * dyn

            zh_line = str(clip.get("zh_text") or "").strip()
            if zh_line:
                sec_lines_out.append(zh_line)

        if sec_lines_out:
            lyric_sections.setdefault(sec_name, []).extend(sec_lines_out)
        timeline.append({
            "section": sec_name,
            "start_sec": round(sec_b0 * 4.0 * sec_per_beat, 2),
            "end_sec": round(min(total_samples / float(sr), sec_b1 * 4.0 * sec_per_beat), 2),
            "lines": sec_lines_out or ["(人聲演繹)"],
        })

    # Gentle warm male chest shift if explicitly selected male vocal
    if is_male and lead_mono.abs().max() > 1e-4:
        n_fft = 2048
        hop = 441
        win = torch.hann_window(n_fft)
        spec_m = torch.stft(lead_mono, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
        mag = spec_m.abs()
        phase = torch.angle(spec_m)
        f_bins = mag.shape[0]
        idx_f = torch.arange(f_bins, dtype=torch.float32)
        idx_src = (idx_f / 0.87).clamp(0.0, float(f_bins - 1))
        lo = torch.floor(idx_src).long()
        hi = (lo + 1).clamp(max=f_bins - 1)
        frac = (idx_src - lo.float()).unsqueeze(1)
        env = F.avg_pool1d(torch.log(mag.clamp(min=1e-5)).transpose(0, 1).unsqueeze(1), 35, 1, 17).squeeze(1).transpose(0, 1)
        target_env = (1.0 - frac) * env[lo] + frac * env[hi]
        corr = torch.exp((target_env - env).clamp(-0.6, 0.6))
        lead_mono = torch.istft(torch.polar(mag * corr, phase), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, length=total_samples)

    if has_chorus:
        dbl_pair = _lowpass_stereo_soft(torch.stack([chorus_double_l, chorus_double_r], dim=0), sr=sr, lp_hz=4800.0)
        # Keep double-track strictly stereo-wide (opposite L/R weighting) so Mid sum stays phase-pure
        stereo = torch.stack(
            [
                lead_mono + 0.14 * dbl_pair[0] - 0.14 * dbl_pair[1] * 0.6,
                lead_mono + 0.14 * dbl_pair[1] - 0.14 * dbl_pair[0] * 0.6,
            ],
            dim=0,
        )
    else:
        stereo = torch.stack([lead_mono, lead_mono], dim=0)

    # Format clean Traditional Chinese lyrics matching sung order
    sec_order = ["Verse", "PreChorus", "Chorus", "Outro"]
    ly_blocks = []
    for sn in sec_order:
        if sn in lyric_sections and lyric_sections[sn]:
            tag = "Verse 1" if sn == "Verse" else sn
            ly_blocks.append(f"[{tag}]\n" + "\n".join(lyric_sections[sn]))
    resolved_lyrics = "\n\n".join(ly_blocks) if ly_blocks else spec.lyrics

    return stereo, bar_sung_pcs, resolved_lyrics, timeline
