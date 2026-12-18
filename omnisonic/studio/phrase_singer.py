"""Multi-singer, multi-language (ZH/JA/EN), prompt-faithful continuous studio phrase vocal engine."""

from __future__ import annotations

import math
import os
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from omnisonic.conditioners_utils.prompt_parser import ParsedSongSpec
from omnisonic.studio.opencpop_singer import _pitch_shift_formant_locked, _wsola_time_stretch

_PHRASE_BANK_CACHE: tuple[str, int, list[dict]] | None = None


def load_continuous_phrase_bank() -> list[dict] | None:
    """Loads multi-singer phrase bank first, falling back cleanly to continuous_phrases.pt."""
    global _PHRASE_BANK_CACHE
    env_p = os.environ.get("OMNISONIC_PHRASE_BANK")
    candidates = [Path(env_p)] if env_p else [
        Path("data_cache/opencpop_bank/multisinger_phrases.pt"),
        Path("data_cache/opencpop_bank/continuous_phrases.pt"),
    ]
    bank_p = next((c for c in candidates if c.exists()), None)
    if bank_p is None:
        return None

    mtime = bank_p.stat().st_mtime_ns
    if _PHRASE_BANK_CACHE is not None and _PHRASE_BANK_CACHE[0] == str(bank_p) and _PHRASE_BANK_CACHE[1] == mtime:
        return _PHRASE_BANK_CACHE[2]
    try:
        data = torch.load(str(bank_p), map_location="cpu", weights_only=False)
        phrases = data.get("phrases") if isinstance(data, dict) else None
        if not phrases:
            return None
        _PHRASE_BANK_CACHE = (str(bank_p), mtime, phrases)
        return phrases
    except Exception:
        return None


def _norm_txt(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", (text or "").lower())


def _compute_best_key_shift(
    clip: dict,
    song_root_pc: int,
    song_scale: str,
    target_mid_midi: float,
    raw_male_fallback: bool = False,
    allow_low_drop: bool = False,
    allow_high_lift: bool = False,
) -> tuple[float, float]:
    """Finds key-aligned pitch shift aligning phrase to song key and requested register arc."""
    eff_src = int(clip.get("src_root_pc", 0))
    c_scale = str(clip.get("src_scale", "minor"))
    is_tgt_major = song_scale in ("major", "pentatonic_major")
    if c_scale == "major" and not is_tgt_major:
        eff_src = (eff_src - 3) % 12
    elif c_scale != "major" and is_tgt_major:
        eff_src = (eff_src + 3) % 12

    rel_deg = (song_root_pc + (9 if is_tgt_major else 3)) % 12
    candidates = [
        (0.0, song_root_pc),
        (0.28, (song_root_pc + 7) % 12),
        (0.32, (song_root_pc + 5) % 12),
        (0.38, rel_deg),
    ]
    clip_med = float(clip.get("med_midi", 64.0)) - (5.0 if raw_male_fallback else 0.0)
    best_cost = 1e9
    best_shift = 0.0
    for pen, tgt_pc in candidates:
        diff = float(((tgt_pc - eff_src + 6) % 12) - 6)
        shifted_med = clip_med + diff
        reg_cost = abs(shifted_med - target_mid_midi) * 0.22
        if allow_low_drop:
            reg_cost += max(0.0, shifted_med - 53.5) * 0.55
            over_pen = 3.2 if (diff > 2.8 or diff < -5.5) else 0.0
            shift_cost = (abs(diff) * 0.08 if diff <= 0.0 else abs(diff) * 0.30) + over_pen
        elif allow_high_lift:
            reg_cost += max(0.0, 64.0 - shifted_med) * 0.45
            over_pen = 3.2 if (diff < -2.8 or diff > 4.5) else 0.0
            shift_cost = (abs(diff) * 0.10 if diff >= 0.0 else abs(diff) * 0.30) + over_pen
        else:
            over_pen = 3.2 if abs(diff) > 2.8 else 0.0
            shift_cost = abs(diff) * 0.22 + over_pen
        cost = pen + shift_cost + reg_cost
        if cost < best_cost:
            best_cost = cost
            best_shift = diff
    return best_shift, best_cost


def _lowpass_stereo_soft(wav: torch.Tensor, sr: int = 44100, lp_hz: float = 5200.0) -> torch.Tensor:
    n = wav.shape[-1]
    if n < 32:
        return wav
    spec = torch.fft.rfft(wav, dim=-1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sr), device=wav.device)
    gain = 1.0 / torch.sqrt(1.0 + (freqs / lp_hz) ** 6)
    return torch.fft.irfft(spec * gain.unsqueeze(0), n=n, dim=-1)


def _desired_technique(vocal_style: str) -> str:
    if any(k in vocal_style for k in ("rock", "anime", "screamo")):
        return "belting"
    if any(k in vocal_style for k in ("airy", "ballad", "folk")):
        return "airy"
    if any(k in vocal_style for k in ("soprano", "tenor", "choir")):
        return "vibrato"
    return "pop_mix"


def _boltzmann_pick(scored: list[tuple[float, int, float]], rng: random.Random, top_k: int = 8, temp: float = 0.55) -> tuple[int, float]:
    cand = scored[: min(top_k, len(scored))]
    min_c = cand[0][0]
    weights = [math.exp(-max(0.0, (c[0] - min_c)) / max(0.1, temp)) for c in cand]
    chosen = rng.choices(cand, weights=weights, k=1)[0]
    return chosen[1], chosen[2]


def _render_stretched_clip(
    clip: dict,
    semi_shift: float,
    raw_male_fallback: bool,
    tgt_samp: int,
    sr: int,
    gain: float,
) -> torch.Tensor:
    eff_shift = semi_shift - (5.0 if raw_male_fallback else 0.0)
    wav = clip["pcm"].float() / 32767.0
    if abs(eff_shift) >= 0.08:
        wav = _pitch_shift_formant_locked(wav, eff_shift, sr=sr)

    stretched = _wsola_time_stretch(wav, tgt_samp, win_len=1984, search_tol=360)
    n_p = min(tgt_samp, stretched.numel())
    seg = stretched[:n_p].clone()
    att = min(int(0.022 * sr), n_p // 6)
    rel = min(int(0.038 * sr), n_p // 4)
    if att > 4:
        seg[:att] *= torch.sin(torch.linspace(0.0, math.pi / 2.0, att)) ** 2
    if rel > 4:
        seg[-rel:] *= torch.cos(torch.linspace(0.0, math.pi / 2.0, rel)) ** 2
    return seg * gain


def _apply_voiced_rider(mono: torch.Tensor, sr: int = 44100, target_rms: float = 0.20) -> torch.Tensor:
    """Smooth 200ms vocal rider bringing soft chest/tail phrases forward cleanly without pumping silence."""
    n = mono.numel()
    if n < 256:
        return mono
    win = max(16, int(0.20 * sr))
    pad = win // 2
    sq = F.avg_pool1d((mono * mono).view(1, 1, -1), kernel_size=win, stride=1, padding=pad).view(-1)[:n]
    rms_env = torch.sqrt(sq.clamp(min=1e-9))
    voiced_gate = torch.clamp((rms_env - 0.018) / 0.030, 0.0, 1.0)
    raw_gain = (target_rms / rms_env.clamp(min=0.055)).clamp(0.75, 1.85)
    eff_gain = 1.0 + (raw_gain - 1.0) * voiced_gate
    return (mono * eff_gain).clamp(-0.94, 0.94)


def _apply_male_formant_warmth(lead_mono: torch.Tensor) -> torch.Tensor:
    """Fallback formant warmth ONLY when rendering male vocals from female fallback clips."""
    if lead_mono.abs().max() < 1e-4:
        return lead_mono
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
    return torch.istft(torch.polar(mag * corr, phase), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, length=lead_mono.numel())


def render_continuous_phrase_vocals(
    spec: ParsedSongSpec,
    section_bars: list[tuple[str, int, int]],
    song_root_pc: int,
    song_scale: str,
    total_samples: int,
    sr: int = 44100,
    seed: int | None = None,
) -> tuple[torch.Tensor, dict[int, list[int]], str, list[dict]] | None:
    """Renders non-repeating, prompt-faithful multi-singer continuous vocal phrases + harmony."""
    phrases = load_continuous_phrase_bank()
    if not phrases or spec.language == "instrumental":
        return None

    rng = random.Random(seed)
    p_low = (spec.raw_prompt or "").lower()
    sec_per_beat = 60.0 / max(40.0, spec.bpm)
    total_bars = max(4, int(round((total_samples / float(sr)) / (4.0 * sec_per_beat))))

    is_duet = spec.vocal_style == "duet_male_female"
    is_choir = spec.vocal_style in ("epic_choir", "gospel_choir")
    is_male_req = spec.vocal_style.startswith("male")
    des_tech = _desired_technique(spec.vocal_style)

    # Identify if English is requested alongside Chinese in mixed/bilingual prompts
    mixed_en = spec.language == "mixed" and any(k in p_low for k in ("中英", "英文", "英語", "english"))
    desired_fast = spec.bpm >= 116.0 or spec.melody_character in ("rhythmic_rap", "energetic_leap", "bouncy_pop")

    lead_mono = torch.zeros(total_samples, dtype=torch.float32)
    harm_l = torch.zeros(total_samples, dtype=torch.float32)
    harm_r = torch.zeros(total_samples, dtype=torch.float32)
    bar_sung_pcs: dict[int, list[int]] = {}
    used_indices: set[int] = set()
    used_texts: set[str] = set()
    prev_contour = ""
    used_raw_female_for_male = False

    lyric_sections: dict[str, list[str]] = {}
    timeline: list[dict] = []
    has_harm_layer = False

    def _filter_pool(tgt_gender: str, tgt_lang: str, role_key: str) -> tuple[list[int], bool]:
        # Strict match: (gender, lang, role) -> (gender, lang) -> (any, lang) -> (gender, zh) -> all
        c1 = [i for i, p in enumerate(phrases) if p.get("gender", "female") == tgt_gender and p.get("lang", "zh") == tgt_lang and p.get("role") == role_key]
        if len(c1) >= 4:
            return c1, False
        c2 = [i for i, p in enumerate(phrases) if p.get("gender", "female") == tgt_gender and p.get("lang", "zh") == tgt_lang]
        if len(c2) >= 3:
            return c2, False
        c3 = [i for i, p in enumerate(phrases) if p.get("lang", "zh") == tgt_lang]
        if c3 and tgt_gender != "male":
            return c3, False
        c4 = [i for i, p in enumerate(phrases) if p.get("gender", "female") == tgt_gender]
        if c4:
            return c4, False
        return list(range(len(phrases))), (tgt_gender == "male")

    def _pick_and_score(
        cand_indices: list[int],
        tgt_dur_sec: float,
        tgt_mid_midi: float,
        raw_male_fb: bool,
        allow_fallback_dup: bool = False,
        prefer_diff_singer: str | None = None,
    ) -> tuple[int, float]:
        avail = [i for i in cand_indices if i not in used_indices and _norm_txt(phrases[i].get("zh_text", "")) not in used_texts]
        if not avail and not allow_fallback_dup:
            # Expand to same-gender/lang or any unused text in bank before ever repeating text
            avail = [i for i in range(len(phrases)) if _norm_txt(phrases[i].get("zh_text", "")) not in used_texts]
        if not avail:
            avail = cand_indices or list(range(len(phrases)))

        scored: list[tuple[float, int, float]] = []
        for idx in avail:
            clip = phrases[idx]
            ratio = tgt_dur_sec / max(0.5, float(clip["dur_sec"]))
            dur_pen = abs(math.log(max(0.45, min(2.2, ratio)))) * 2.2
            if ratio < 0.70 or ratio > 1.40:
                dur_pen += 1.8

            shift, k_cost = _compute_best_key_shift(
                clip,
                song_root_pc,
                song_scale,
                tgt_mid_midi,
                raw_male_fallback=raw_male_fb,
                allow_low_drop=(spec.register_bias == "low" and clip.get("gender") == "male"),
                allow_high_lift=(spec.register_bias == "high" and clip.get("gender") != "male"),
            )

            # Technique affinity
            c_tech = str(clip.get("technique", "pop_mix"))
            tech_pen = 0.0 if c_tech == des_tech else (0.35 if c_tech in ("pop_mix", "vibrato", "glissando") else 1.1)

            # Pace & melodic contour variety
            sps = float(clip.get("pace_sps", 2.0))
            pace_pen = (0.7 if sps < 1.9 else 0.0) if desired_fast else (0.7 if sps > 3.2 else 0.0)
            span = float(clip.get("pitch_span", 6.0))
            span_pen = 0.6 if (spec.melody_character == "energetic_leap" and span < 4.5) else 0.0
            contour_pen = 1.8 if (prev_contour and clip.get("contour_dir") == prev_contour) else 0.0
            singer_pen = 1.2 if (prefer_diff_singer and clip.get("singer_id") == prefer_diff_singer) else 0.0

            scored.append((dur_pen + k_cost + tech_pen + pace_pen + span_pen + contour_pen + singer_pen, idx, shift))

        scored.sort(key=lambda x: x[0])
        return _boltzmann_pick(scored, rng, top_k=8, temp=0.55)

    for sec_name, sec_b0, sec_b1 in section_bars:
        if sec_name == "Intro":
            # Musical vocal pickup / ad-lib phrase tail entering softly in 2nd half of Intro (~0.8s..1.9s)
            intro_t0 = sec_b0 * 4.0 * sec_per_beat
            intro_t1 = min(total_samples / float(sr), sec_b1 * 4.0 * sec_per_beat)
            intro_span = intro_t1 - intro_t0
            if intro_span >= 1.2:
                pickup_t0 = intro_t0 + max(0.55, intro_span * 0.36)
                pickup_dur = intro_t1 - pickup_t0 + 0.08
                p_samp = min(total_samples - int(round(pickup_t0 * sr)), int(round(pickup_dur * sr)))
                if p_samp >= int(0.8 * sr):
                    g_in = "male" if (is_male_req or is_duet) else "female"
                    l_in = "zh" if spec.language in ("zh", "mixed", "vocalise") else spec.language
                    c_idx_pool, fb_m = _filter_pool(g_in, l_in, "Verse")
                    base_mid = (54.0 if g_in == "male" else 63.0) + (2.5 if spec.register_bias == "high" else (-2.5 if spec.register_bias == "low" else 0.0))
                    c_i, c_sh = _pick_and_score(c_idx_pool, pickup_dur, base_mid, fb_m)
                    used_indices.add(c_i)
                    used_texts.add(_norm_txt(phrases[c_i].get("zh_text", "")))
                    prev_contour = str(phrases[c_i].get("contour_dir", ""))
                    if fb_m:
                        used_raw_female_for_male = True
                    seg_in = _render_stretched_clip(phrases[c_i], c_sh, fb_m, p_samp, sr, gain=0.62)
                    # Smooth warm veil so intro pickup blends with instruments
                    fi_n = min(int(0.18 * sr), seg_in.numel() // 3)
                    if fi_n > 4:
                        seg_in[:fi_n] *= torch.sin(torch.linspace(0.0, math.pi / 2.0, fi_n)) ** 2
                    s0_in = max(0, int(round(pickup_t0 * sr)))
                    n_put = min(seg_in.numel(), total_samples - s0_in)
                    lead_mono[s0_in : s0_in + n_put] += seg_in[:n_put]
                    bar_sung_pcs[sec_b0] = (phrases[c_i].get("bar_pcs") or [[song_root_pc]])[-1]
            timeline.append({
                "section": "Intro",
                "start_sec": round(intro_t0, 2),
                "end_sec": round(intro_t1, 2),
                "lines": ["(前奏器樂 / 音效與人聲氣息開場)"],
            })
            continue

        role_key = "Chorus" if sec_name == "Chorus" else ("PreChorus" if sec_name == "PreChorus" else "Verse")
        sec_lines_out: list[str] = []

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
                max_end_sec = max(t0_sec + 1.1, (total_samples / float(sr)) - 0.50)
                tgt_dur_sec = min(raw_win_dur * 0.96, max_end_sec - t0_sec)
            else:
                # 98.5% tight legibility fill + 90ms cross-breath overlap
                tgt_dur_sec = raw_win_dur * 0.985 + 0.08

            s0 = max(0, int(round(t0_sec * sr)))
            tgt_samp = min(total_samples - s0, int(round(tgt_dur_sec * sr)))
            if tgt_samp < int(0.85 * sr) or s0 >= total_samples:
                continue

            # Select singer gender & language per section / window (true duet & bilingual contrast!)
            if is_duet:
                if sec_name == "Verse":
                    tgt_gender = "male" if (win_idx % 2 == 0) else "female"
                elif sec_name == "PreChorus":
                    tgt_gender = "female" if (win_idx % 2 == 0) else "male"
                elif sec_name == "Chorus":
                    tgt_gender = "female"
                else:
                    tgt_gender = "male"
            elif is_choir:
                tgt_gender = "male" if (sec_name == "Verse" and win_idx % 2 == 1) else "female"
            else:
                tgt_gender = "male" if is_male_req else "female"

            if spec.language == "mixed":
                second_lang = "en" if mixed_en else "ja"
                if sec_name in ("PreChorus", "Chorus"):
                    tgt_lang = second_lang if (sec_name == "PreChorus" or win_idx % 2 == 0) else "zh"
                else:
                    tgt_lang = "zh"
            elif spec.language in ("ja", "en", "zh"):
                tgt_lang = spec.language
            else:
                tgt_lang = "zh"

            # Melodic intensity arc per section & register bias
            arc_boost = {"Verse": 0.0 + win_idx * 1.1, "PreChorus": 2.0 + win_idx * 0.9, "Chorus": 3.2 + (win_idx % 2) * 1.0, "Outro": -1.0}.get(sec_name, 0.0)
            if spec.register_bias == "low":
                arc_boost *= 0.55
            reg_off = 3.5 if spec.register_bias == "high" else (-4.5 if spec.register_bias == "low" else 0.0)
            tgt_mid = (54.0 if tgt_gender == "male" else 63.5) + arc_boost + reg_off

            cand_indices, raw_male_fb = _filter_pool(tgt_gender, tgt_lang, role_key)
            chosen_idx, semi_shift = _pick_and_score(cand_indices, tgt_dur_sec, tgt_mid, raw_male_fb)
            used_indices.add(chosen_idx)
            clip = phrases[chosen_idx]
            used_texts.add(_norm_txt(clip.get("zh_text", "")))
            prev_contour = str(clip.get("contour_dir", ""))
            if raw_male_fb:
                used_raw_female_for_male = True

            dyn = 1.08 if sec_name == "Chorus" else (0.98 if sec_name == "PreChorus" else (0.86 if sec_name == "Outro" else 0.94))
            seg = _render_stretched_clip(clip, semi_shift, raw_male_fb, tgt_samp, sr, gain=dyn)
            n_p = min(seg.numel(), total_samples - s0)
            lead_mono[s0 : s0 + n_p] += seg[:n_p]

            # Record per-bar sung pitch classes for vocal-locked band harmony
            eff_int = int(round(semi_shift - (5.0 if raw_male_fb else 0.0)))
            bpcs = clip.get("bar_pcs") or clip.get("half_pcs") or [[song_root_pc]] * 4
            if len(bpcs) >= 4 and win_bars >= 2 and wb0 + 1 < total_bars:
                bar_sung_pcs[wb0] = [((pc + eff_int) % 12) for pc in (bpcs[0] + bpcs[1])[:3]]
                bar_sung_pcs[wb0 + 1] = [((pc + eff_int) % 12) for pc in (bpcs[2] + bpcs[3])[:3]]
            else:
                bar_sung_pcs[wb0] = [((pc + eff_int) % 12) for pc in bpcs[0]]
                if win_bars >= 2 and wb0 + 1 < total_bars:
                    bar_sung_pcs[wb0 + 1] = [((pc + eff_int) % 12) for pc in bpcs[-1]]

            # Real secondary harmony / duet / choir voices on Chorus & final PreChorus bar!
            need_harm = (sec_name == "Chorus") or (sec_name == "PreChorus" and win_idx == len(windows) - 1)
            if need_harm and n_p > 512:
                has_harm_layer = True
                if is_duet:
                    partner_g = "male"
                    h_pool, h_fb = _filter_pool(partner_g, tgt_lang, role_key)
                    h_idx, h_sh = _pick_and_score(h_pool, tgt_dur_sec, 56.5 + reg_off, h_fb, allow_fallback_dup=True)
                    h_seg = _render_stretched_clip(phrases[h_idx], h_sh, h_fb, n_p, sr, gain=0.60)
                    # Blend real duet partner clearly into stereo field
                    nh = min(h_seg.numel(), total_samples - s0)
                    lead_mono[s0 : s0 + nh] += h_seg[:nh] * 0.48
                    harm_l[s0 : s0 + nh] += h_seg[:nh] * 0.85
                    d_r = min(nh, int(0.014 * sr))
                    if nh > d_r:
                        harm_r[s0 + d_r : s0 + nh] += h_seg[: nh - d_r] * 0.80
                elif is_choir:
                    # Layer male tenor (L) + extra female soprano/alto (R) around lead
                    for h_g, h_gain, buf_a, buf_b in (("male", 0.56, harm_l, harm_r), ("female", 0.52, harm_r, harm_l)):
                        h_pool, h_fb = _filter_pool(h_g, tgt_lang, "Chorus")
                        h_idx, h_sh = _pick_and_score(h_pool, tgt_dur_sec, tgt_mid - (7.0 if h_g == "male" else -3.0), h_fb, prefer_diff_singer=str(clip.get("singer_id")))
                        h_seg = _render_stretched_clip(phrases[h_idx], h_sh, h_fb, n_p, sr, gain=h_gain)
                        nh = min(h_seg.numel(), total_samples - s0)
                        buf_a[s0 : s0 + nh] += h_seg[:nh]
                        buf_b[s0 : s0 + nh] += h_seg[:nh] * 0.35
                else:
                    # Wide stereo double + optional 2nd singer harmony texture on Chorus
                    t_ax = torch.arange(n_p, dtype=torch.float32) / float(sr)
                    mod = 0.00055 * sr * torch.sin(2.0 * math.pi * 0.85 * t_ax)
                    idx_d = (torch.arange(n_p, dtype=torch.float32) - mod).clamp(0.0, float(n_p - 1))
                    lo_d = torch.floor(idx_d).long()
                    hi_d = (lo_d + 1).clamp(max=n_p - 1)
                    fr_d = idx_d - lo_d.float()
                    dt_mod = (1.0 - fr_d) * seg[lo_d] + fr_d * seg[hi_d]
                    d1 = int(0.014 * sr)
                    d2 = int(0.022 * sr)
                    if n_p > d1:
                        harm_l[s0 + d1 : s0 + n_p] += dt_mod[: n_p - d1]
                    if n_p > d2:
                        harm_r[s0 + d2 : s0 + n_p] += seg[: n_p - d2]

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

    if used_raw_female_for_male:
        lead_mono = _apply_male_formant_warmth(lead_mono)

    # Smooth 200ms voiced auto-rider keeps quiet chest phrases crystal clear
    lead_mono = _apply_voiced_rider(lead_mono, sr=sr, target_rms=0.20)

    if has_harm_layer:
        dbl_pair = _lowpass_stereo_soft(torch.stack([harm_l, harm_r], dim=0), sr=sr, lp_hz=5400.0)
        w = 0.34 if (is_duet or is_choir) else 0.16
        stereo = torch.stack(
            [
                lead_mono + w * dbl_pair[0] - (w * 0.45) * dbl_pair[1],
                lead_mono + w * dbl_pair[1] - (w * 0.45) * dbl_pair[0],
            ],
            dim=0,
        )
    else:
        stereo = torch.stack([lead_mono, lead_mono], dim=0)

    sec_order = ["Verse", "PreChorus", "Chorus", "Outro"]
    ly_blocks = []
    for sn in sec_order:
        if sn in lyric_sections and lyric_sections[sn]:
            tag = "Verse 1" if sn == "Verse" else sn
            ly_blocks.append(f"[{tag}]\n" + "\n".join(lyric_sections[sn]))
    resolved_lyrics = "\n\n".join(ly_blocks) if ly_blocks else spec.lyrics

    return stereo, bar_sung_pcs, resolved_lyrics, timeline
