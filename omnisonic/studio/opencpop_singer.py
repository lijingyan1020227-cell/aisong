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
from omnisonic.data.symbolic_corpus import CHORD_TRIADS, SCALES, NoteEvent

_OPENC_BANK_CACHE: tuple[int, dict] | None = None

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

# Match Opencpop's exact Pinyin convention (preserve iu/ui/un; normalize iou/uei/uen/ue/ü)
_PINYIN_FINAL_FIX = {
    "iou": "iu",
    "uei": "ui",
    "uen": "un",
    "er": "er",
    "ue": "ve",
    "ü": "v",
    "üe": "ve",
    "üan": "van",
    "ün": "vn",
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

_VOICELESS_PLOSIVE_INITS = frozenset({"b", "p", "d", "t", "g", "k", "j", "q", "x", "zh", "ch", "sh", "z", "c", "s", "f", "h"})
_VOCALISE_TO_ZH = {"ah": "阿", "eh": "欸", "ee": "衣", "oh": "歐", "oo": "烏", "mm": "姆", "la": "啦"}


def load_opencpop_bank() -> dict | None:
    global _OPENC_BANK_CACHE
    bank_p = Path(os.environ.get("OMNISONIC_OPENCPOP_BANK", "data_cache/opencpop_bank/acesinger1_bank.pt"))
    if not bank_p.exists():
        return None
    mtime = bank_p.stat().st_mtime_ns
    if _OPENC_BANK_CACHE is not None and _OPENC_BANK_CACHE[0] == mtime:
        return _OPENC_BANK_CACHE[1]
    try:
        bank = torch.load(str(bank_p), map_location="cpu", weights_only=False)
        _OPENC_BANK_CACHE = (mtime, bank)
        return bank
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
    expanded = re.sub(
        r"<vocalise:(ah|eh|ee|oh|oo|mm|la)>",
        lambda m: _VOCALISE_TO_ZH.get(m.group(1).lower(), "阿"),
        line or "",
        flags=re.IGNORECASE,
    )
    clean = re.sub(r"\[[^\]]+\]|<[^>]+>|\([^\)]+\)", " ", expanded).strip()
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


def _resolve_phoneme(bank: dict, init: str, rime: str) -> tuple[str, str, str]:
    """Resolves (init, rime) strictly without ever dropping an initial consonant onto a bare vowel."""
    rimes_dict = bank["rimes"]
    syls_dict = bank["syllables"]
    r_cand = rime if rime in rimes_dict else ("a" if "a" in rimes_dict else next(iter(rimes_dict.keys())))

    if init:
        candidates = [f"{init}_{rime}"]
        if rime == "v" and init in ("l", "n", "j", "q", "x", "y"):
            candidates.append(f"{init}_v")
        elif rime == "ve":
            candidates.append(f"{init}_ve")
        for ck in candidates:
            if ck in syls_dict:
                return ck, init, rime
        # Explicitly return diphone sentinel so _pick_clip splices initial consonant + sustained rime
        return f"__diphone__{init}_{r_cand}", init, r_cand

    if rime in syls_dict:
        return rime, "", rime
    if r_cand in syls_dict:
        return r_cand, "", r_cand
    return f"__rime__{r_cand}", "", r_cand


def _parse_section_lyric_lines(lyrics: str) -> dict[str, list[list[tuple[str, str]]]]:
    sec_lines: dict[str, list[list[tuple[str, str]]]] = {}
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
                syls = _line_to_init_rime_list(rem)
                if syls:
                    sec_lines.setdefault(cur, []).append(syls)
        else:
            syls = _line_to_init_rime_list(line)
            if syls:
                sec_lines.setdefault(cur, []).append(syls)

    if len(sec_lines) <= 1 and "[" in (lyrics or ""):
        sec_lines.clear()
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
                for sub_l in p.splitlines():
                    syls = _line_to_init_rime_list(sub_l)
                    if syls:
                        sec_lines.setdefault(cur, []).append(syls)
    return sec_lines


def lyrics_to_opencpop_keys(
    lyrics: str,
    vocal_events: list[NoteEvent],
    bank: dict,
) -> list[tuple[str, str, str]]:
    """Maps 1 lyric syllable per NoteEvent per song section preserving all initial consonants."""
    sec_lines = _parse_section_lyric_lines(lyrics)
    sec_syls = {
        k: [pair for line in lines for pair in line]
        for k, lines in sec_lines.items()
        if k not in ("Intro", "Outro")
    }
    fallback = [pair for lst in sec_syls.values() for pair in lst] or [("", "a"), ("l", "a"), ("g", "e"), ("g", "uang")]

    sec_cursors: dict[str, int] = {}
    out: list[tuple[str, str, str]] = []
    for ev in vocal_events:
        pool = sec_syls.get(ev.section) or fallback
        c = sec_cursors.get(ev.section, 0)
        init, rime = pool[c % len(pool)]
        sec_cursors[ev.section] = c + 1
        out.append(_resolve_phoneme(bank, init, rime))
    return out


def _snap_pitch_in_scale(p_val: int, scale_notes: list[int]) -> int:
    return min(scale_notes, key=lambda s: abs(s - p_val))


def align_phrase_events_to_lyrics(
    vocal_events: list[NoteEvent],
    lyrics: str,
    section_bars: list[tuple[str, int, int]] | None,
    bpm: float,
    root_pc: int,
    scale: str,
    bank: dict,
) -> tuple[list[NoteEvent], list[tuple[str, str, str]], list[bool]]:
    """Aligns 1 lyric line per 2-bar phrase window with >=280ms notes, smooth contour & natural breath rests."""
    sec_lines = _parse_section_lyric_lines(lyrics)
    sung_lines_all = [
        line for sec_k, lines in sec_lines.items() if sec_k not in ("Intro", "Outro") for line in lines
    ] or [[("", "a"), ("l", "a"), ("x", "ing"), ("g", "uang")]]

    if not section_bars:
        grouped: list[tuple[str, int, int]] = []
        cur_s, b_lo, b_hi = None, 0, 0
        for ev in vocal_events:
            eb0 = int(math.floor(ev.start_beat / 4.0))
            eb1 = eb0 + 1
            if ev.section != cur_s:
                if cur_s is not None:
                    grouped.append((cur_s, b_lo, b_hi))
                cur_s, b_lo, b_hi = ev.section, eb0, eb1
            else:
                b_hi = max(b_hi, eb1)
        if cur_s is not None:
            grouped.append((cur_s, b_lo, b_hi))
        section_bars = grouped

    sec_per_beat = 60.0 / max(40.0, bpm)
    min_dur_beats = max(0.50, 0.25 / sec_per_beat)
    scale_iv = SCALES.get(scale, SCALES["minor"])

    # Split overly long custom lines into BALANCED halves so 9..13-char lines never leave a 1-char orphan!
    def _split_one(ln: list[tuple[str, str]], max_k: int) -> list[list[tuple[str, str]]]:
        if len(ln) <= max_k:
            return [ln]
        mid = (len(ln) + 1) // 2
        return _split_one(ln[:mid], max_k) + _split_one(ln[mid:], max_k)

    def _split_lines(lines: list[list[tuple[str, str]]], max_k: int) -> list[list[tuple[str, str]]]:
        chunks: list[list[tuple[str, str]]] = []
        for ln in lines:
            chunks.extend(_split_one(ln, max_k))
        return chunks

    aligned_events: list[NoteEvent] = []
    aligned_keys: list[tuple[str, str, str]] = []
    phrase_opens: list[bool] = []
    sec_cursors: dict[str, int] = {}
    last_global_p: int | None = None
    last_global_p2: int | None = None

    for sec_name, sec_b0, sec_b1 in section_bars:
        if sec_name in ("Intro", "Outro"):
            continue
        raw_pool = sec_lines.get(sec_name) or sung_lines_all
        lo_m, hi_m = (59, 68) if sec_name == "Verse" else ((61, 70) if sec_name == "PreChorus" else (63, 72))
        scale_notes = [m for m in range(lo_m, hi_m + 1) if ((m - root_pc) % 12) in scale_iv] or list(range(lo_m, hi_m + 1))

        b = sec_b0
        while b < sec_b1:
            win_b1 = min(sec_b1, b + 2)
            win_bars = win_b1 - b
            span_beats = 7.1 if win_bars >= 2 else 3.5
            max_k = max(2, min(10 if win_bars >= 2 else 5, int(math.floor((span_beats - 0.20) / min_dur_beats))))
            chunk_pool = _split_lines(raw_pool, max_k)
            c_idx = sec_cursors.get(sec_name, 0)
            line_syls = chunk_pool[c_idx % len(chunk_pool)]
            sec_cursors[sec_name] = c_idx + 1

            k = len(line_syls)
            if k == 0:
                b = win_b1
                continue

            # Extract anchor pitches from ComposerGPT events inside this window
            b_start_beat = b * 4.0
            b_end_beat = win_b1 * 4.0
            win_src = [e for e in vocal_events if b_start_beat - 0.1 <= e.start_beat < b_end_beat]

            # Build rhythmic onset/duration slots inside [0 .. span_beats]
            if k == 1:
                slots = [(0.0, min(span_beats, 1.4))]
            else:
                max_tail = max(min_dur_beats, span_beats - min_dur_beats * (k - 1))
                last_dur = max(min_dur_beats, min(1.30 if win_bars >= 2 else 0.90, max_tail))
                front_span = max(min_dur_beats * (k - 1), span_beats - last_dur)
                weights = [1.06 if (i % 2 == 0) else 0.94 for i in range(k - 1)]
                w_sum = sum(weights)
                durs = [max(min_dur_beats, front_span * w / w_sum) for w in weights]
                tot_f = sum(durs)
                durs = [d * (front_span / tot_f) for d in durs]
                slots = []
                cur_t = 0.0
                for d in durs:
                    slots.append((cur_t, d))
                    cur_t += d
                slots.append((cur_t, last_dur))

            # Assign smooth singable pitches anchored on ComposerGPT events + <=5 semitone leap guard
            pitches: list[int] = []
            prev_p: int | None = last_global_p
            prev_p2: int | None = last_global_p2
            vel = 108 if sec_name == "Chorus" else (96 if sec_name == "PreChorus" else 88)
            for idx_n, (rel_st, rel_dur) in enumerate(slots):
                abs_st = b_start_beat + rel_st
                if win_src:
                    nearest_ev = min(win_src, key=lambda e: abs(e.start_beat - abs_st))
                    raw_p = nearest_ev.midi_pitch
                else:
                    raw_p = scale_notes[(idx_n + c_idx) % len(scale_notes)]
                cand_p = _snap_pitch_in_scale(raw_p, scale_notes)

                # Smooth contour: cap jumps <= 5 semitones and prevent >= 3 consecutive identical pitches across windows
                if prev_p is not None:
                    if abs(cand_p - prev_p) > 5:
                        near_cands = [s for s in scale_notes if abs(s - prev_p) <= 5]
                        if near_cands:
                            cand_p = min(near_cands, key=lambda s: abs(s - cand_p))
                    if prev_p2 is not None and cand_p == prev_p == prev_p2:
                        idx_s = scale_notes.index(cand_p)
                        step_dir = 1 if idx_s + 1 < len(scale_notes) else -1
                        cand_p = scale_notes[max(0, min(len(scale_notes) - 1, idx_s + step_dir))]
                pitches.append(cand_p)
                prev_p2 = prev_p
                prev_p = cand_p

            # Resolve phrase tail on tonic or 5th scale degree for satisfying cadence
            tonic_fifth = [m for m in scale_notes if ((m - root_pc) % 12) in (0, 7)]
            if tonic_fifth and len(pitches) >= 2 and (c_idx % 2 == 1):
                near_cad = [m for m in tonic_fifth if abs(m - pitches[-2]) <= 5]
                if len(pitches) >= 3 and pitches[-2] == pitches[-3]:
                    near_cad = [m for m in near_cad if m != pitches[-2]] or near_cad
                if near_cad:
                    pitches[-1] = near_cad[0]

            last_global_p = pitches[-1]
            last_global_p2 = pitches[-2] if len(pitches) >= 2 else prev_p2

            for idx_n, ((rel_st, rel_dur), (init, rime), pitch) in enumerate(zip(slots, line_syls, pitches)):
                aligned_events.append(
                    NoteEvent(
                        track="vocal",
                        start_beat=b_start_beat + rel_st,
                        duration_beats=rel_dur,
                        midi_pitch=pitch,
                        velocity=vel,
                        section=sec_name,
                    )
                )
                aligned_keys.append(_resolve_phoneme(bank, init, rime))
                phrase_opens.append(idx_n == 0)

            b = win_b1

    return aligned_events, aligned_keys, phrase_opens


def _wsola_time_stretch(wav: torch.Tensor, target_len: int, win_len: int = 1764, search_tol: int = 340) -> torch.Tensor:
    """Phase-coherent Waveform Similarity Overlap-Add (40ms Hann window, full pitch-period search)."""
    src_len = wav.shape[-1]
    if target_len <= 16:
        return wav[: max(1, target_len)]
    if src_len <= 64:
        return F.interpolate(wav.view(1, 1, -1), size=target_len, mode="linear", align_corners=False).view(-1)
    if abs(target_len - src_len) <= 64:
        if target_len <= src_len:
            return wav[:target_len]
        return F.pad(wav, (0, target_len - src_len))

    if src_len <= win_len + 16:
        return F.interpolate(wav.view(1, 1, -1), size=target_len, mode="linear", align_corners=False).view(-1)

    hs = win_len // 2  # 50% Hann COLA overlap
    win = torch.hann_window(win_len, periodic=True, dtype=torch.float32)
    n_hops = max(2, int(math.ceil(max(1, target_len - win_len) / float(hs))) + 1)
    out_len = (n_hops - 1) * hs + win_len
    out = torch.zeros(out_len, dtype=torch.float32)
    norm = torch.zeros(out_len, dtype=torch.float32)

    # Preserve exact uncorrupted onset frame at out[0:win_len]
    out[:win_len] = wav[:win_len] * win
    norm[:win_len] = win

    max_src_start = src_len - win_len
    stretch_ratio = target_len / float(max(1, src_len))
    core_lo = int(src_len * 0.12) if (stretch_ratio > 1.35 and max_src_start > int(src_len * 0.25)) else 0
    core_hi = max(core_lo, int(src_len * 0.84) - win_len) if stretch_ratio > 1.35 else max_src_start
    core_hi = min(max_src_start, core_hi)

    prev_src = 0
    step_s = 4
    for k in range(1, n_hops):
        out_pos = k * hs
        if k == 1 and core_lo > hs:
            nom = min(max_src_start, hs)
        else:
            frac = k / float(max(1, n_hops - 1))
            nom = int(round(core_lo + frac * (core_hi - core_lo)))
        nom = max(0, min(max_src_start, nom))
        ref = out[out_pos : out_pos + hs]
        ref_n = ref.norm()

        lo = max(0, nom - search_tol)
        hi = min(max_src_start, nom + search_tol)
        best_src = nom
        if ref_n > 1e-5 and hi > lo + step_s:
            cand_slice = wav[lo : hi + hs]
            cand_wins = cand_slice.unfold(0, hs, step_s)  # [N_cand, hs]
            dots = torch.matmul(cand_wins, ref)
            norms = cand_wins.norm(dim=1).clamp(min=1e-6)
            scores = dots / (norms * ref_n)
            if prev_src == lo and scores.shape[0] > 4:
                scores[0] -= 0.05
            best_src = lo + step_s * int(torch.argmax(scores).item())

        prev_src = best_src
        seg = wav[best_src : best_src + win_len]
        out[out_pos : out_pos + win_len] += seg * win
        norm[out_pos : out_pos + win_len] += win

    out = out / norm.clamp(min=1e-4)
    return out[:target_len]


def _pitch_shift_formant_locked(wav: torch.Tensor, semi_shift: float, sr: int = 44100) -> torch.Tensor:
    """Shifts vocal pitch accurately using fast gcd-aligned Kaiser resampling + formant lock for >3.2 semitones."""
    if abs(semi_shift) < 0.06 or wav.numel() < 128:
        return wav
    ratio = 2.0 ** (semi_shift / 12.0)
    # Snap orig_freq to multiple of 20 around 4000 so gcd >= 20 (20x faster filterbank, <=8 cents quantization)
    orig_freq = max(400, int(round((4000.0 * ratio) / 20.0)) * 20)
    if orig_freq == 4000:
        shifted = wav
    else:
        shifted = torchaudio.functional.resample(wav.unsqueeze(0), orig_freq, 4000, lowpass_filter_width=16)[0]

    # Gentle macro spectral envelope formant restoration only when pitch shift is >3.2 semitones
    if abs(semi_shift) > 3.2 and shifted.numel() >= 1024:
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


def _apply_natural_vibrato(wav: torch.Tensor, sr: int = 44100, rate_hz: float = 5.4, depth_semi: float = 0.10) -> torch.Tensor:
    """Applies subtle time-domain modulated fractional delay vibrato on sustained notes >= 520ms after 220ms onset."""
    n = wav.numel()
    if n < int(0.52 * sr):
        return wav
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    ramp = ((t - 0.22) / 0.14).clamp(0.0, 1.0)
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
        pool = sorted(syls[key], key=lambda c: (abs(c.get("true_midi", c["midi"]) - target_midi), c.get("f0_iqr", 0.3)))
        c = pool[alt_offset % len(pool)]
        return c["pcm"].float() / 32767.0, float(c.get("true_midi", c["midi"])), int(c["cons_samples"])

    # Diphone splice: clean consonant initial + closest-pitch sustained rime body
    r_pool = bank["rimes"].get(rime) or next(iter(bank["rimes"].values()))
    r_sorted = sorted(r_pool, key=lambda c: (abs(c.get("true_midi", c["midi"]) - target_midi), c.get("f0_iqr", 0.3)))
    rc = r_sorted[alt_offset % len(r_sorted)]
    r_wav = rc["pcm"].float() / 32767.0
    r_midi = float(rc.get("true_midi", rc["midi"]))
    if init and init in bank["initials"] and bank["initials"][init]:
        i_pool = bank["initials"][init]
        i_wav = i_pool[alt_offset % len(i_pool)].float() / 32767.0
        cf = min(int(0.014 * 44100), len(i_wav) // 2, len(r_wav) // 2)
        if cf > 16:
            fade_out = torch.cos(torch.linspace(0.0, math.pi / 2.0, cf)) ** 2
            fade_in = 1.0 - fade_out
            head = i_wav[:-cf]
            mid = i_wav[-cf:] * fade_out + r_wav[:cf] * fade_in
            tail = r_wav[cf:]
            joined = torch.cat([head, mid, tail], dim=0)
            return joined, r_midi, max(0, len(i_wav) - cf // 2)
        joined = torch.cat([i_wav, r_wav], dim=0)
        return joined, r_midi, len(i_wav)
    return r_wav, r_midi, 0


def _diatonic_third_midi(midi_pitch: int, root_pc: int, scale: str) -> int:
    scale_iv = SCALES.get(scale, SCALES["minor"])
    deg_notes = [12 * octv + root_pc + iv for octv in range(2, 9) for iv in scale_iv]
    best_idx = min(range(len(deg_notes)), key=lambda i: abs(deg_notes[i] - midi_pitch))
    return deg_notes[min(len(deg_notes) - 1, best_idx + 2)]


def _lowpass_fft(wav: torch.Tensor, sr: int = 44100, lp_hz: float = 4600.0) -> torch.Tensor:
    n = wav.numel()
    if n < 32:
        return wav
    spec = torch.fft.rfft(wav)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sr))
    gain = 1.0 / torch.sqrt(1.0 + (freqs / lp_hz) ** 8)
    return torch.fft.irfft(spec * gain, n=n)


def render_opencpop_human_vocals(
    vocal_events: list[NoteEvent],
    spec: ParsedSongSpec,
    total_samples: int,
    sr: int = 44100,
    root_pc: int = 0,
    scale: str = "minor",
    section_bars: list[tuple[str, int, int]] | None = None,
) -> torch.Tensor | None:
    """Renders natural studio human singing via phrase-locked Opencpop unit concatenation + WSOLA."""
    bank = load_opencpop_bank()
    if bank is None or not vocal_events or spec.language == "instrumental":
        return None

    is_male = spec.vocal_style.startswith("male")
    sec_per_beat = 60.0 / max(40.0, spec.bpm)
    aligned_evs, keys, phrase_opens = align_phrase_events_to_lyrics(
        vocal_events, spec.lyrics, section_bars, spec.bpm, root_pc, scale, bank
    )
    if not aligned_evs:
        return None

    breaths = bank.get("breaths") or []
    lead_mono = torch.zeros(total_samples, dtype=torch.float32)
    harm_l = torch.zeros(total_samples, dtype=torch.float32)
    harm_r = torch.zeros(total_samples, dtype=torch.float32)

    fade_cf = int(0.018 * sr)  # 18ms raised-cosine legato overlap on continuants/vowels

    def _render_single_note_audio(
        clip_wav: torch.Tensor,
        src_midi: float,
        cons_samples: int,
        tgt_midi: float,
        target_samp: int,
        vel: int,
        is_phrase_end: bool = True,
    ) -> torch.Tensor:
        semi_shift = max(-12.0, min(12.0, tgt_midi - src_midi))
        ratio = 2.0 ** (semi_shift / 12.0)
        shifted = _pitch_shift_formant_locked(clip_wav, semi_shift, sr=sr)
        cons_shifted = max(0, min(shifted.numel() // 2, int(round(cons_samples / max(0.5, ratio)))))

        # Cap pre-burst consonant lead-in so 180ms consonants never starve vowels
        max_cons = min(int(0.072 * sr), int(0.28 * target_samp))
        if cons_shifted > max_cons:
            trim_c = cons_shifted - max_cons
            shifted = shifted[trim_c:].clone()
            f_in = min(int(0.006 * sr), shifted.numel() // 4)
            if f_in > 4:
                shifted[:f_in] *= torch.linspace(0.0, 1.0, f_in)
            cons_shifted = max_cons

        # Keep consonant + 40ms consonant-to-vowel coarticulation transition 100% unstretched!
        trans_samp = min(
            int(0.040 * sr),
            max(0, (shifted.numel() - cons_shifted) // 3),
            max(0, target_samp - cons_shifted - 256),
        )
        head_end = cons_shifted + trans_samp

        if target_samp <= head_end + 128 or (shifted.numel() - head_end) <= 128:
            note_wav = _wsola_time_stretch(shifted, target_samp)
        else:
            head_unit = shifted[:head_end]
            tail_src = shifted[head_end:]
            ov_join = min(int(0.014 * sr), head_unit.numel() // 3, tail_src.numel() // 4)
            v_target = max(64, target_samp - head_end + ov_join)
            tail_stretched = _wsola_time_stretch(tail_src, v_target)
            if ov_join > 16 and head_unit.numel() > ov_join and tail_stretched.numel() > ov_join:
                fo = torch.cos(torch.linspace(0.0, math.pi / 2.0, ov_join)) ** 2
                fi = 1.0 - fo
                mid = head_unit[-ov_join:] * fo + tail_stretched[:ov_join] * fi
                note_wav = torch.cat([head_unit[:-ov_join], mid, tail_stretched[ov_join:]], dim=0)
            else:
                note_wav = torch.cat([head_unit, tail_stretched], dim=0)

        note_wav = _apply_natural_vibrato(note_wav, sr=sr)
        n_w = min(target_samp, note_wav.numel())
        note_wav = note_wav[:n_w].clone()
        att = min(int(0.009 * sr), n_w // 5)
        rel = min(int(0.028 * sr), n_w // 3)
        if att > 0:
            note_wav[:att] *= torch.linspace(0.0, 1.0, att)
        if is_phrase_end and rel > 0:
            note_wav[-rel:] *= torch.linspace(1.0, 0.0, rel)
        dyn = 0.80 + 0.20 * (vel / 127.0)
        return note_wav * dyn

    prev_s1 = -999999
    has_chorus = False

    for idx, ev in enumerate(aligned_evs):
        t0_sec = ev.start_beat * sec_per_beat
        s0 = max(0, int(round(t0_sec * sr)))
        if s0 >= total_samples:
            continue

        _, init, rime = keys[idx]
        is_open = phrase_opens[idx]

        # Smooth gap-free boundary overlap within phrases (10ms before plosives, 18ms on continuants)
        is_phrase_end = not (idx + 1 < len(aligned_evs) and not phrase_opens[idx + 1])
        if not is_phrase_end:
            next_s0 = int(round(aligned_evs[idx + 1].start_beat * sec_per_beat * sr))
            next_init = keys[idx + 1][1]
            cf_len = int(0.010 * sr) if next_init in _VOICELESS_PLOSIVE_INITS else fade_cf
            target_samp = max(256, min(total_samples - s0, next_s0 - s0 + cf_len))
        else:
            raw_dur = ev.duration_beats * sec_per_beat
            target_samp = min(total_samples - s0, int(round(max(0.28, raw_dur) * sr)))

        if target_samp <= 256:
            continue

        # Subtle real 'AP' studio breath ONLY on true phrase openings with >= 200ms rest
        if is_open and breaths and (s0 - prev_s1) >= int(0.20 * sr) and s0 > int(0.18 * sr):
            b_clip = breaths[idx % len(breaths)].float() / 32767.0
            b_len = min(int(0.13 * sr), b_clip.numel(), s0 - int(0.02 * sr))
            if b_len > 64:
                b_seg = b_clip[:b_len] * torch.sin(torch.linspace(0.0, math.pi, b_len)) * 0.065
                b_pos = s0 - b_len - int(0.018 * sr)
                if b_pos >= 0:
                    lead_mono[b_pos : b_pos + b_len] += b_seg

        key = keys[idx][0]
        tgt_midi = float(ev.midi_pitch) - (5.0 if is_male else 0.0)
        clip_wav, src_midi, cons_samples = _pick_clip(bank, key, init, rime, tgt_midi, alt_offset=0)
        note_wav = _render_single_note_audio(clip_wav, src_midi, cons_samples, tgt_midi, target_samp, ev.velocity, is_phrase_end=is_phrase_end)

        n_w = note_wav.numel()
        s1 = min(total_samples, s0 + n_w)
        n_place = s1 - s0
        if s0 < prev_s1 and (prev_s1 - s0) < n_place // 2 and not is_open:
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
            for h_off, h_buf in ((1, harm_l), (2, harm_r)):
                h_wav, h_src_m, h_cons = _pick_clip(bank, key, init, rime, h_midi, alt_offset=h_off)
                harm_note = _render_single_note_audio(h_wav, h_src_m, h_cons, h_midi, n_place, max(60, ev.velocity - 18))
                n_h = min(n_place, harm_note.numel(), total_samples - s0)
                if n_h > 32:
                    hn = harm_note[:n_h].clone()
                    att_h = min(int(0.038 * sr), n_h // 3)
                    hn[:att_h] *= torch.linspace(0.0, 1.0, att_h)
                    h_buf[s0 : s0 + n_h] += hn

        prev_s1 = s1

    # Gentle warm male chest shift if user explicitly selected male voice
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
        harm_l = _lowpass_fft(harm_l, sr=sr, lp_hz=4600.0)
        harm_r = _lowpass_fft(harm_r, sr=sr, lp_hz=4600.0)

    # Phase-pure dead-center lead vocal (zero 11ms Haas comb-filtering, zero slapback echo) + wide Chorus backing
    stereo = torch.stack(
        [lead_mono + 0.13 * harm_l + 0.04 * harm_r, lead_mono + 0.13 * harm_r + 0.04 * harm_l],
        dim=0,
    )
    return stereo
