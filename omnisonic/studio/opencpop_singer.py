"""Real-human studio singing engine using Opencpop acesinger_1 syllable/diphone clips + WSOLA waveform DSP."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio

try:
    from pypinyin import Style as _PyStyle, pinyin as _pypinyin
except Exception:  # pragma: no cover
    _pypinyin = None

from omnisonic.conditioners_utils.prompt_parser import ParsedSongSpec
from omnisonic.data.symbolic_corpus import SCALES, NoteEvent

_OPENC_BANK_CACHE: dict | None = None

# Full Hiragana/Katakana -> Mandarin Pinyin syllable map for bilingual zh/ja singing in one studio voice
_KANA_TO_PINYIN: dict[str, tuple[str, str]] = {
    "あ": ("", "a"), "い": ("y", "i"), "う": ("w", "u"), "え": ("", "ei"), "お": ("", "ou"),
    "か": ("k", "a"), "き": ("q", "i"), "く": ("k", "u"), "け": ("k", "ei"), "こ": ("k", "ou"),
    "が": ("g", "a"), "ぎ": ("j", "i"), "ぐ": ("g", "u"), "げ": ("g", "ei"), "ご": ("g", "ou"),
    "さ": ("s", "a"), "し": ("x", "i"), "す": ("s", "u"), "せ": ("s", "ei"), "そ": ("s", "ou"),
    "ざ": ("z", "a"), "じ": ("j", "i"), "ず": ("z", "u"), "ぜ": ("z", "ei"), "ぞ": ("z", "ou"),
    "た": ("t", "a"), "ち": ("q", "i"), "つ": ("c", "i"), "て": ("t", "ei"), "と": ("t", "ou"),
    "だ": ("d", "a"), "ぢ": ("j", "i"), "づ": ("z", "i"), "で": ("d", "ei"), "ど": ("d", "ou"),
    "な": ("n", "a"), "に": ("n", "i"), "ぬ": ("n", "u"), "ね": ("n", "ei"), "の": ("n", "ou"),
    "は": ("h", "a"), "ひ": ("x", "i"), "ふ": ("f", "u"), "へ": ("h", "ei"), "ほ": ("h", "ou"),
    "ば": ("b", "a"), "び": ("b", "i"), "ぶ": ("b", "u"), "べ": ("b", "ei"), "ぼ": ("b", "ou"),
    "ぱ": ("p", "a"), "ぴ": ("p", "i"), "ぷ": ("p", "u"), "ぺ": ("p", "ei"), "ぽ": ("p", "ou"),
    "ま": ("m", "a"), "み": ("m", "i"), "む": ("m", "u"), "め": ("m", "ei"), "も": ("m", "ou"),
    "や": ("y", "a"), "ゆ": ("y", "ou"), "よ": ("y", "ou"),
    "ら": ("l", "a"), "り": ("l", "i"), "る": ("l", "u"), "れ": ("l", "ei"), "ろ": ("l", "ou"),
    "わ": ("w", "a"), "を": ("w", "o"), "ん": ("", "en"), "っ": ("", "e"), "ー": ("", "a"),
    "ア": ("", "a"), "イ": ("y", "i"), "ウ": ("w", "u"), "エ": ("", "ei"), "オ": ("", "ou"),
    "カ": ("k", "a"), "キ": ("q", "i"), "ク": ("k", "u"), "ケ": ("k", "ei"), "コ": ("k", "ou"),
    "ガ": ("g", "a"), "ギ": ("j", "i"), "グ": ("g", "u"), "ゲ": ("g", "ei"), "ゴ": ("g", "ou"),
    "サ": ("s", "a"), "シ": ("x", "i"), "ス": ("s", "u"), "セ": ("s", "ei"), "ソ": ("s", "ou"),
    "タ": ("t", "a"), "チ": ("q", "i"), "ツ": ("c", "i"), "テ": ("t", "ei"), "ト": ("t", "ou"),
    "ダ": ("d", "a"), "デ": ("d", "ei"), "ド": ("d", "ou"),
    "ナ": ("n", "a"), "ニ": ("n", "i"), "ヌ": ("n", "u"), "ネ": ("n", "ei"), "ノ": ("n", "ou"),
    "ハ": ("h", "a"), "ヒ": ("x", "i"), "フ": ("f", "u"), "ヘ": ("h", "ei"), "ホ": ("h", "ou"),
    "バ": ("b", "a"), "ビ": ("b", "i"), "ブ": ("b", "u"), "ベ": ("b", "ei"), "ボ": ("b", "ou"),
    "パ": ("p", "a"), "ピ": ("p", "i"), "プ": ("p", "u"), "ペ": ("p", "ei"), "ポ": ("p", "ou"),
    "マ": ("m", "a"), "ミ": ("m", "i"), "ム": ("m", "u"), "メ": ("m", "ei"), "モ": ("m", "ou"),
    "ヤ": ("y", "a"), "ユ": ("y", "ou"), "ヨ": ("y", "ou"),
    "ラ": ("l", "a"), "リ": ("l", "i"), "ル": ("l", "u"), "レ": ("l", "ei"), "ロ": ("l", "ou"),
    "ワ": ("w", "a"), "ヲ": ("w", "o"), "ン": ("", "en"), "ッ": ("", "e"),
}

_PINYIN_FINAL_FIX = {
    "iu": "iou",
    "ui": "uei",
    "un": "uen",
    "er": "er",
    "ue": "ve",
    "ve": "ve",
}

_ZERO_INIT_FINALS = {
    "a": ("", "a"), "o": ("", "o"), "e": ("", "e"), "ai": ("", "ai"), "ei": ("", "ei"),
    "ao": ("", "ao"), "ou": ("", "ou"), "an": ("", "an"), "en": ("", "en"),
    "ang": ("", "ang"), "eng": ("", "eng"), "er": ("", "er"),
    "yi": ("y", "i"), "ya": ("y", "a"), "ye": ("y", "ie"), "yao": ("y", "ao"),
    "you": ("y", "ou"), "yan": ("y", "an"), "yin": ("y", "in"), "yang": ("y", "ang"),
    "ying": ("y", "ing"), "yong": ("y", "ong"), "yu": ("y", "v"), "yue": ("y", "ve"),
    "yuan": ("y", "van"), "yun": ("y", "vn"),
    "wu": ("w", "u"), "wa": ("w", "a"), "wo": ("w", "o"), "wai": ("w", "ai"),
    "wei": ("w", "ei"), "wan": ("w", "an"), "wen": ("w", "en"), "wang": ("w", "ang"),
    "weng": ("w", "eng"),
}


def load_opencpop_bank() -> dict | None:
    global _OPENC_BANK_CACHE
    if _OPENC_BANK_CACHE is not None:
        return _OPENC_BANK_CACHE
    bank_p = Path(os.environ.get("OMNISONIC_OPENCPOP_BANK", "data_cache/opencpop_bank/acesinger1_bank.pt"))
    if not bank_p.exists():
        return None
    try:
        _OPENC_BANK_CACHE = torch.load(str(bank_p), map_location="cpu", weights_only=False)
        return _OPENC_BANK_CACHE
    except Exception:
        return None


def _chinese_char_to_init_rime(ch: str) -> tuple[str, str]:
    if _pypinyin is None:
        return ("l", "a")
    full_py = _pypinyin(ch, style=_PyStyle.NORMAL)[0][0].lower()
    if full_py in _ZERO_INIT_FINALS:
        return _ZERO_INIT_FINALS[full_py]
    init = _pypinyin(ch, style=_PyStyle.INITIALS, strict=False)[0][0].lower()
    if init in ("", "y", "w"):
        if full_py.startswith("y"):
            rest = full_py[1:]
            if rest in ("u", "un", "uan", "ue"):
                rest = {"u": "v", "un": "vn", "uan": "van", "ue": "ve"}[rest]
            return ("y", rest or "i")
        if full_py.startswith("w"):
            return ("w", full_py[1:] or "u")
    fin = full_py[len(init) :] if full_py.startswith(init) else full_py
    fin = _PINYIN_FINAL_FIX.get(fin, fin)
    if init in ("j", "q", "x") and fin.startswith("u"):
        fin = "v" + fin[1:]
    elif init in ("zh", "ch", "sh", "r", "z", "c", "s") and fin == "i":
        fin = "i"
    return (init, fin or "a")


def _line_to_init_rime_list(line: str) -> list[tuple[str, str]]:
    clean = re.sub(r"\[[^\]]+\]|<[^>]+>|\([^\)]+\)", " ", line or "").strip()
    out: list[tuple[str, str]] = []
    i = 0
    while i < len(clean):
        ch = clean[i]
        if "\u4e00" <= ch <= "\u9fff":
            out.append(_chinese_char_to_init_rime(ch))
            i += 1
        elif ch in _KANA_TO_PINYIN:
            out.append(_KANA_TO_PINYIN[ch])
            i += 1
        elif ch.isascii() and ch.isalpha():
            j = i
            while j < len(clean) and clean[j].isascii() and clean[j].isalpha():
                j += 1
            word = clean[i:j].lower()
            v_groups = re.findall(r"[bcdfghjklmnpqrstvwxyz]*[aeiou]+", word)
            if not v_groups:
                out.append(("l", "a"))
            else:
                vmap = {"a": "a", "e": "ei", "i": "i", "o": "ou", "u": "u"}
                for g in v_groups:
                    c_part = re.sub(r"[aeiou]+$", "", g)
                    v_part = g[len(c_part) :]
                    init = c_part[-1] if c_part and c_part[-1] in "bpmfdtnlgkhjqxzcsryw" else ""
                    rime = vmap.get(v_part[0], "a") if v_part else "a"
                    out.append((init, rime))
            i = j
        else:
            i += 1
    return out


def lyrics_to_opencpop_keys(
    lyrics: str,
    vocal_events: list[NoteEvent],
    bank: dict,
) -> list[tuple[str, str, str]]:
    """Maps 1 lyric syllable per NoteEvent per song section without cramming multiple words on one note."""
    sec_syls: dict[str, list[tuple[str, str]]] = {}
    cur = "Verse"
    for raw in (lyrics or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^\[(Intro|Verse\s*\d*|Pre-?Chorus|Chorus|Bridge|Outro|Solo)\](.*)$", line, re.IGNORECASE)
        if m:
            t = m.group(1).lower().replace("-", "").replace(" ", "")
            cur = "PreChorus" if "pre" in t else ("Chorus" if "chorus" in t else ("Intro" if "intro" in t else ("Outro" if "outro" in t else "Verse")))
            rem = m.group(2).strip()
            if rem:
                sec_syls.setdefault(cur, []).extend(_line_to_init_rime_list(rem))
        else:
            sec_syls.setdefault(cur, []).extend(_line_to_init_rime_list(line))

    if len(sec_syls) <= 1 and "[" in (lyrics or ""):
        sec_syls.clear()
        parts = re.split(r"(\[(?:Intro|Verse\s*\d*|Pre-?Chorus|Chorus|Bridge|Outro|Solo)\])", lyrics, flags=re.IGNORECASE)
        cur = "Verse"
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if p.startswith("[") and p.endswith("]"):
                t = p[1:-1].lower().replace("-", "").replace(" ", "")
                cur = "PreChorus" if "pre" in t else ("Chorus" if "chorus" in t else ("Intro" if "intro" in t else ("Outro" if "outro" in t else "Verse")))
            else:
                sec_syls.setdefault(cur, []).extend(_line_to_init_rime_list(p))

    fallback = [pair for lst in sec_syls.values() for pair in lst] or [("", "a"), ("l", "a"), ("n", "i"), ("h", "ao")]
    rimes_dict = bank["rimes"]
    syls_dict = bank["syllables"]

    def _resolve(init: str, rime: str) -> tuple[str, str, str]:
        candidates = [f"{init}_{rime}" if init else rime, rime]
        if rime == "v":
            candidates.extend([f"{init}_u" if init else "u", "y_v"])
        for ck in candidates:
            if ck in syls_dict:
                return ck, init, rime
        r_cand = rime if rime in rimes_dict else ("a" if "a" in rimes_dict else next(iter(rimes_dict.keys())))
        return f"{init}_{r_cand}" if init else r_cand, init, r_cand

    sec_cursors: dict[str, int] = {}
    out: list[tuple[str, str, str]] = []
    for ev in vocal_events:
        pool = sec_syls.get(ev.section) or fallback
        c = sec_cursors.get(ev.section, 0)
        init, rime = pool[c % len(pool)]
        sec_cursors[ev.section] = c + 1
        out.append(_resolve(init, rime))
    return out


def _wsola_time_stretch(wav: torch.Tensor, target_len: int, win_len: int = 1234, search_tol: int = 150) -> torch.Tensor:
    """Pure waveform-domain Similarity Overlap-Add (WSOLA): zero vocoder buzz, 100% real vocal cords."""
    src_len = wav.shape[-1]
    if target_len <= 16:
        return wav[: max(1, target_len)]
    if src_len <= 64:
        return F.interpolate(wav.view(1, 1, -1), size=target_len, mode="linear", align_corners=False).view(-1)
    if abs(target_len - src_len) <= 64:
        if target_len <= src_len:
            return wav[:target_len]
        return F.pad(wav, (0, target_len - src_len))

    # When stretching > 1.5x, extract central steady-state [18%..84%] so fade-out tail isn't looped
    if target_len > int(src_len * 1.45) and src_len >= int(win_len * 1.5):
        s_a = int(src_len * 0.14)
        s_b = int(src_len * 0.88)
        if s_b - s_a >= win_len:
            wav = wav[s_a:s_b]
            src_len = wav.shape[-1]

    if src_len <= win_len + 16:
        return F.interpolate(wav.view(1, 1, -1), size=target_len, mode="linear", align_corners=False).view(-1)

    hs = win_len // 2  # 50% Hann COLA overlap
    win = torch.hann_window(win_len, periodic=True, dtype=torch.float32)
    n_hops = max(2, int(math.ceil(max(1, target_len - win_len) / float(hs))) + 1)
    out_len = (n_hops - 1) * hs + win_len
    out = torch.zeros(out_len, dtype=torch.float32)
    norm = torch.zeros(out_len, dtype=torch.float32)

    out[:win_len] = wav[:win_len] * win
    norm[:win_len] = win

    max_src_start = src_len - win_len
    prev_src = 0
    for k in range(1, n_hops):
        out_pos = k * hs
        nom = int(round((out_pos / float(max(1, target_len - win_len))) * max_src_start))
        nom = max(0, min(max_src_start, nom))
        # Target overlap region at the left half [0..hs] of the new frame must match out[out_pos : out_pos + hs]
        ref = out[out_pos : out_pos + hs]
        ref_n = ref.norm()

        lo = max(0, nom - search_tol)
        hi = min(max_src_start, nom + search_tol)
        best_src = nom
        if ref_n > 1e-5 and hi > lo:
            # Vectorized similarity scan using unfold over search window [lo : hi + hs]
            cand_slice = wav[lo : hi + hs]
            cand_wins = cand_slice.unfold(0, hs, 1)  # [N_cand, hs]
            dots = torch.matmul(cand_wins, ref)
            norms = cand_wins.norm(dim=1).clamp(min=1e-6)
            scores = dots / (norms * ref_n)
            # Small tie-breaker discouraging staying stuck on identical frame
            if prev_src == lo and scores.shape[0] > 4:
                scores[0] -= 0.05
            best_src = lo + int(torch.argmax(scores).item())

        prev_src = best_src
        seg = wav[best_src : best_src + win_len]
        out[out_pos : out_pos + win_len] += seg * win
        norm[out_pos : out_pos + win_len] += win

    out = out / norm.clamp(min=1e-4)
    return out[:target_len]


def _pitch_shift_formant_locked(wav: torch.Tensor, semi_shift: float, sr: int = 44100) -> torch.Tensor:
    """Shifts vocal pitch accurately while locking formant resonances when |shift| > 2 semitones."""
    if abs(semi_shift) < 0.08 or wav.numel() < 128:
        return wav
    ratio = 2.0 ** (semi_shift / 12.0)
    orig_freq = max(400, int(round(2000.0 * ratio)))
    shifted = torchaudio.functional.resample(wav.unsqueeze(0), orig_freq, 2000)[0]

    # Gentle macro spectral envelope formant restoration when shift is large
    if abs(semi_shift) > 2.0 and shifted.numel() >= 1024:
        n_fft = 2048 if shifted.numel() >= 2048 else 1024
        hop = n_fft // 4
        win = torch.hann_window(n_fft, dtype=torch.float32)
        orig_len = shifted.numel()
        spec = torch.stft(shifted, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
        mag = spec.abs()
        phase = torch.angle(spec)
        log_m = torch.log(mag.clamp(min=1e-5))  # [F, T]
        env = F.avg_pool1d(log_m.transpose(0, 1).unsqueeze(1), kernel_size=41, stride=1, padding=20).squeeze(1).transpose(0, 1)

        f_bins = env.shape[0]
        idx_f = torch.arange(f_bins, dtype=torch.float32)
        warp_scale = ratio ** 0.55
        idx_src = (idx_f / warp_scale).clamp(0.0, float(f_bins - 1))
        lo = torch.floor(idx_src).long()
        hi = (lo + 1).clamp(max=f_bins - 1)
        frac = (idx_src - lo.float()).unsqueeze(1)
        target_env = (1.0 - frac) * env[lo] + frac * env[hi]

        corr = torch.exp((target_env - env).clamp(-0.65, 0.65))
        shifted = torch.istft(torch.polar(mag * corr, phase), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, length=orig_len)
    return shifted


def _apply_natural_vibrato(wav: torch.Tensor, sr: int = 44100, rate_hz: float = 5.4, depth_semi: float = 0.16) -> torch.Tensor:
    """Applies subtle time-domain modulated fractional delay vibrato after 180ms onset."""
    n = wav.numel()
    if n < int(0.45 * sr):
        return wav
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    ramp = ((t - 0.18) / 0.14).clamp(0.0, 1.0)
    # Vibrato displacement in samples (~ +-12 samples max)
    max_shift_samp = (depth_semi / 12.0) * 80.0 * sr / (2.0 * math.pi * rate_hz) * 0.15
    disp = ramp * max_shift_samp * torch.sin(2.0 * math.pi * rate_hz * t)
    idx = (torch.arange(n, dtype=torch.float32) - disp).clamp(0.0, float(n - 1))
    lo = torch.floor(idx).long()
    hi = (lo + 1).clamp(max=n - 1)
    frac = idx - lo.float()
    return (1.0 - frac) * wav[lo] + frac * wav[hi]


def _pick_clip(bank: dict, key: str, init: str, rime: str, target_midi: float, alt_offset: int = 0) -> tuple[torch.Tensor, float, int]:
    syls = bank["syllables"]
    if key in syls and syls[key]:
        pool = sorted(syls[key], key=lambda c: abs(c["midi"] - target_midi))
        c = pool[alt_offset % len(pool)]
        return c["pcm"].float() / 32767.0, float(c["midi"]), int(c["cons_samples"])

    # Fallback: splice clean consonant initial + closest-pitch sustained rime body
    r_pool = bank["rimes"].get(rime) or next(iter(bank["rimes"].values()))
    r_sorted = sorted(r_pool, key=lambda c: abs(c["midi"] - target_midi))
    rc = r_sorted[alt_offset % len(r_sorted)]
    r_wav = rc["pcm"].float() / 32767.0
    if init and init in bank["initials"] and bank["initials"][init]:
        i_pool = bank["initials"][init]
        i_wav = i_pool[alt_offset % len(i_pool)].float() / 32767.0
        cf = min(int(0.012 * 44100), len(i_wav) // 2, len(r_wav) // 2)
        if cf > 16:
            fade_out = torch.cos(torch.linspace(0.0, math.pi / 2.0, cf)) ** 2
            fade_in = 1.0 - fade_out
            head = i_wav[:-cf]
            mid = i_wav[-cf:] * fade_out + r_wav[:cf] * fade_in
            tail = r_wav[cf:]
            joined = torch.cat([head, mid, tail], dim=0)
            return joined, float(rc["midi"]), max(0, len(i_wav) - cf // 2)
        joined = torch.cat([i_wav, r_wav], dim=0)
        return joined, float(rc["midi"]), len(i_wav)
    return r_wav, float(rc["midi"]), 0


def _diatonic_third_midi(midi_pitch: int, root_pc: int, scale: str) -> int:
    scale_iv = SCALES.get(scale, SCALES["minor"])
    deg_notes = [12 * octv + root_pc + iv for octv in range(2, 9) for iv in scale_iv]
    best_idx = min(range(len(deg_notes)), key=lambda i: abs(deg_notes[i] - midi_pitch))
    return deg_notes[min(len(deg_notes) - 1, best_idx + 2)]


def render_opencpop_human_vocals(
    vocal_events: list[NoteEvent],
    spec: ParsedSongSpec,
    total_samples: int,
    sr: int = 44100,
    root_pc: int = 0,
    scale: str = "minor",
) -> torch.Tensor | None:
    """Renders natural studio human singing via Opencpop acesinger_1 unit concatenation + WSOLA."""
    bank = load_opencpop_bank()
    if bank is None or not vocal_events or spec.language == "instrumental":
        return None

    is_male = spec.vocal_style.startswith("male")
    sec_per_beat = 60.0 / max(40.0, spec.bpm)
    keys = lyrics_to_opencpop_keys(spec.lyrics, vocal_events, bank)
    breaths = bank.get("breaths") or []

    lead_mono = torch.zeros(total_samples, dtype=torch.float32)
    harm_mono = torch.zeros(total_samples, dtype=torch.float32)

    fade_cf = int(0.022 * sr)  # 22ms raised-cosine legato overlap

    def _render_single_note_audio(clip_wav: torch.Tensor, src_midi: float, cons_samples: int, tgt_midi: float, target_samp: int, vel: int) -> torch.Tensor:
        semi_shift = max(-10.0, min(10.0, tgt_midi - src_midi))
        ratio = 2.0 ** (semi_shift / 12.0)
        shifted = _pitch_shift_formant_locked(clip_wav, semi_shift, sr=sr)
        cons_shifted = max(0, min(shifted.numel() // 2, int(round(cons_samples / max(0.5, ratio)))))

        if target_samp <= cons_shifted + 64:
            note_wav = _wsola_time_stretch(shifted, target_samp)
        else:
            c_part = shifted[:cons_shifted]
            v_part = shifted[cons_shifted:]
            v_target = max(64, target_samp - cons_shifted)
            v_stretched = _wsola_time_stretch(v_part, v_target)
            if cons_shifted > 32 and v_stretched.numel() > 32:
                k_cf = min(int(0.008 * sr), cons_shifted // 2, v_stretched.numel() // 2)
                fo = torch.linspace(1.0, 0.0, k_cf)
                fi = 1.0 - fo
                mid = c_part[-k_cf:] * fo + v_stretched[:k_cf] * fi
                note_wav = torch.cat([c_part[:-k_cf], mid, v_stretched[k_cf:]], dim=0)
            else:
                note_wav = torch.cat([c_part, v_stretched], dim=0)

        note_wav = _apply_natural_vibrato(note_wav, sr=sr)
        n_w = min(target_samp, note_wav.numel())
        note_wav = note_wav[:n_w].clone()
        att = min(int(0.012 * sr), n_w // 4)
        rel = min(int(0.028 * sr), n_w // 3)
        if att > 0:
            note_wav[:att] *= torch.linspace(0.0, 1.0, att)
        if rel > 0:
            note_wav[-rel:] *= torch.linspace(1.0, 0.0, rel)
        dyn = 0.78 + 0.22 * (vel / 127.0)
        return note_wav * dyn

    prev_s1 = -999999
    prev_sec = None
    has_chorus = False

    for idx, ev in enumerate(vocal_events):
        t0_sec = ev.start_beat * sec_per_beat
        next_t0_sec = (vocal_events[idx + 1].start_beat * sec_per_beat) if (idx + 1 < len(vocal_events)) else 1e9
        gap_to_next = next_t0_sec - t0_sec

        # Extend sustain cleanly toward next onset + 24ms legato overlap within phrases
        raw_dur = (ev.duration_beats + 0.55) * sec_per_beat
        if gap_to_next < raw_dur + 0.10:
            dur_sec = max(0.16, min(raw_dur + 0.024, gap_to_next + 0.022))
        else:
            dur_sec = max(0.18, raw_dur)

        s0 = max(0, int(round(t0_sec * sr)))
        target_samp = min(total_samples - s0, int(round(dur_sec * sr)))
        if target_samp <= 256 or s0 >= total_samples:
            continue

        # Subtle real 'AP' studio breath ~180ms before major phrase openings
        is_phrase_open = (ev.section != prev_sec) or ((s0 - prev_s1) > int(0.45 * sr))
        if is_phrase_open and breaths and s0 > int(0.22 * sr):
            b_clip = breaths[idx % len(breaths)].float() / 32767.0
            b_len = min(int(0.16 * sr), b_clip.numel(), s0)
            if b_len > 64:
                b_seg = b_clip[:b_len] * torch.sin(torch.linspace(0.0, math.pi, b_len)) * 0.22
                b_pos = s0 - b_len - int(0.02 * sr)
                if b_pos >= 0:
                    lead_mono[b_pos : b_pos + b_len] += b_seg

        key, init, rime = keys[idx]
        tgt_midi = float(ev.midi_pitch) - (5.0 if is_male else 0.0)
        clip_wav, src_midi, cons_samples = _pick_clip(bank, key, init, rime, tgt_midi, alt_offset=0)
        note_wav = _render_single_note_audio(clip_wav, src_midi, cons_samples, tgt_midi, target_samp, ev.velocity)

        # Raised-cosine overlap-add with previous note if phrase-connected
        n_w = note_wav.numel()
        s1 = min(total_samples, s0 + n_w)
        n_place = s1 - s0
        if s0 < prev_s1 and (prev_s1 - s0) < n_place // 2:
            ov = min(fade_cf, prev_s1 - s0, n_place // 2)
            if ov > 16:
                ramp_in = torch.sin(torch.linspace(0.0, math.pi / 2.0, ov)) ** 2
                ramp_out = 1.0 - ramp_in
                lead_mono[s0 : s0 + ov] = lead_mono[s0 : s0 + ov] * ramp_out + note_wav[:ov] * ramp_in
                lead_mono[s0 + ov : s1] += note_wav[ov:n_place]
            else:
                lead_mono[s0:s1] += note_wav[:n_place]
        else:
            lead_mono[s0:s1] += note_wav[:n_place]

        if ev.section == "Chorus":
            has_chorus = True
            h_midi = float(_diatonic_third_midi(int(round(tgt_midi)), root_pc, scale))
            h_wav, h_src_m, h_cons = _pick_clip(bank, key, init, rime, h_midi, alt_offset=1)
            harm_note = _render_single_note_audio(h_wav, h_src_m, h_cons, h_midi, n_place, max(60, ev.velocity - 15))
            n_h = min(n_place, harm_note.numel(), total_samples - s0)
            if n_h > 0:
                harm_mono[s0 : s0 + n_h] += harm_note[:n_h] * 0.35

        prev_s1 = s1
        prev_sec = ev.section

    # Gentle warm male chest shift if user explicitly selected male voice
    if is_male and lead_mono.abs().max() > 1e-4:
        n_fft = 2048
        hop = 441
        win = torch.hann_window(n_fft)
        spec = torch.stft(lead_mono, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
        mag = spec.abs()
        phase = torch.angle(spec)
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

    # Subtle studio stereo double-track + 1/4-beat echo
    delay_s = int(0.011 * sr)
    r_ch = torch.zeros_like(lead_mono)
    r_ch[delay_s:] = lead_mono[:-delay_s] * 0.92
    stereo = torch.stack(
        [0.92 * lead_mono + 0.12 * r_ch + 0.35 * harm_mono, 0.92 * r_ch + 0.12 * lead_mono + 0.35 * harm_mono],
        dim=0,
    )
    echo_delay = min(total_samples - 1, int(round(sec_per_beat * sr)))
    if echo_delay > 1000:
        echo = torch.zeros_like(stereo)
        echo[0, echo_delay:] = stereo[1, :-echo_delay] * 0.11
        echo[1, echo_delay:] = stereo[0, :-echo_delay] * 0.11
        stereo = stereo + echo

    return stereo
