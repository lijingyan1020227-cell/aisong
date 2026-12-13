"""Build a millisecond-exact real studio human singing voicebank from espnet/ace-opencpop-segments (singer == 1)."""

from __future__ import annotations

import io
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf
import torch
import torchaudio
from datasets import Audio, load_dataset


def _pick_reg(midi: float) -> int:
    if midi < 60.0:
        return 0
    if midi < 63.0:
        return 1
    if midi < 66.0:
        return 2
    if midi < 69.0:
        return 3
    return 4


def _match_hf_brightness(seg_norm: torch.Tensor, sr: int = 44100, target_ratio: float = 0.22) -> torch.Tensor:
    """Nudges HF (>2.8kHz) shelf by <= +-1.8dB so all singer clips share cohesive studio timbre."""
    n = seg_norm.numel()
    if n < 256:
        return seg_norm
    spec = torch.fft.rfft(seg_norm)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sr))
    lf_e = spec[(freqs >= 120.0) & (freqs < 2800.0)].abs().pow(2).sum().item()
    hf_e = spec[freqs >= 2800.0].abs().pow(2).sum().item()
    if lf_e < 1e-8 or hf_e < 1e-10:
        return seg_norm
    ratio = math.sqrt(hf_e / lf_e)
    gain_hf = max(0.81, min(1.23, math.sqrt(target_ratio / max(0.02, ratio))))
    shelf = 1.0 + (gain_hf - 1.0) * torch.sigmoid((freqs - 2800.0) / 350.0)
    out = torch.fft.irfft(spec * shelf, n=n)
    return out.clamp(-0.92, 0.92)


def build_opencpop_bank(
    max_singer1_clips: int = 3350,
    max_clean_wavs: int = 240,
    bank_out: Path = Path("data_cache/opencpop_bank/acesinger1_bank.pt"),
) -> dict[str, int]:
    sr = 44100
    clean_dir = Path("data_cache/raw/normalized/opencpop_clean")
    vocals_dir = Path("data_cache/raw/normalized/vocals")
    clean_dir.mkdir(parents=True, exist_ok=True)
    vocals_dir.mkdir(parents=True, exist_ok=True)

    # Remove noisy/synthetic legacy clips that polluted earlier training
    for old_dir in (Path("data_cache/raw/normalized/real_vocals"), vocals_dir):
        if old_dir.exists():
            for pat in ("real_vocal_*", "synth_vocal_*"):
                for fp in old_dir.glob(pat):
                    fp.unlink(missing_ok=True)

    ds = load_dataset("espnet/ace-opencpop-segments", split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    syllables: dict[str, list[dict]] = {}
    rimes: dict[str, list[dict]] = {}
    initials: dict[str, list[dict]] = {}
    breaths: list[torch.Tensor] = []

    saved_clean = 0
    scanned = 0
    singer1_seen = 0
    non_singer1_streak = 0

    for item in ds:
        scanned += 1
        if item.get("singer") != 1:
            non_singer1_streak += 1
            if singer1_seen >= 2500 and non_singer1_streak >= 300:
                break
            continue
        non_singer1_streak = 0
        singer1_seen += 1
        if singer1_seen > max_singer1_clips:
            break

        aud = item.get("audio")
        if not isinstance(aud, dict):
            continue
        try:
            if aud.get("bytes"):
                arr, w_sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
            elif aud.get("path") and Path(aud["path"]).exists():
                arr, w_sr = sf.read(aud["path"], dtype="float32")
            else:
                continue
        except Exception:
            continue

        if arr.ndim == 2:
            arr = arr.mean(axis=-1)
        if len(arr) < 256:
            continue
        wav = torch.from_numpy(arr.astype(np.float32))
        if int(w_sr) != sr:
            wav = torchaudio.functional.resample(wav.unsqueeze(0), int(w_sr), sr)[0]

        if wav.numel() < 256:
            continue
        peak = float(wav.abs().max().item())
        if peak < 1e-3:
            continue

        # Save clean phrase WAV for OmniSingTimbreNet & OmniVocalDDSP training
        if saved_clean < max_clean_wavs and len(wav) >= int(1.5 * sr):
            norm_wav = wav / peak * 0.88
            out_wav = clean_dir / f"acesinger1_{saved_clean:04d}.wav"
            sf.write(str(out_wav), norm_wav.numpy(), sr, subtype="PCM_16")
            meta_json = json.dumps(
                {
                    "domain": "vocals",
                    "language": "zh",
                    "vocal_style": "female_pop",
                    "lyrics": str(item.get("transcription") or ""),
                    "source": "espnet/ace-opencpop-segments",
                },
                ensure_ascii=False,
            )
            out_wav.with_suffix(".json").write_text(meta_json, encoding="utf-8")

            # Also mirror into vocals/ for mixer/shards
            v_wav = vocals_dir / out_wav.name
            shutil.copy2(out_wav, v_wav)
            v_wav.with_suffix(".json").write_text(meta_json, encoding="utf-8")
            saved_clean += 1

        # Slice note-aligned syllables, rimes, initials, and 'AP' breath intakes
        note_phns = item.get("note_phns") or []
        note_midi = item.get("note_midi") or []
        note_t0 = item.get("note_start_times") or []
        note_t1 = item.get("note_end_times") or []
        phns = item.get("phn") or []
        phn_t0 = item.get("phn_start_time") or []
        phn_t1 = item.get("phn_end_time") or []

        n_notes = min(len(note_phns), len(note_midi), len(note_t0), len(note_t1))
        for k in range(n_notes):
            lbl = str(note_phns[k]).strip()
            midi = float(note_midi[k])
            t0 = float(note_t0[k])
            t1 = float(note_t1[k])
            dur = t1 - t0
            s0 = max(0, int(round(t0 * sr)))
            s1 = min(len(wav), int(round(t1 * sr)))
            if s1 - s0 < int(0.14 * sr):
                continue

            if lbl == "AP":
                if len(breaths) < 8 and 0.14 <= dur <= 0.36:
                    b_seg = wav[s0:s1]
                    b_rms = float(b_seg.pow(2).mean().sqrt().item())
                    if b_rms > 0.002:
                        breaths.append((b_seg / max(b_rms, 1e-4) * 0.08).clamp(-0.95, 0.95))
                continue

            if lbl in ("SP", "") or not (52.0 <= midi <= 79.0) or not (0.16 <= dur <= 1.35):
                continue

            trim_tail = min(int(0.032 * sr), int((s1 - s0) * 0.08))
            s1_clean = max(s0 + int(0.14 * sr), s1 - trim_tail)
            seg = wav[s0:s1_clean]
            rms = float(seg.pow(2).mean().sqrt().item())
            if rms < 0.025:
                continue

            # Determine initial consonant boundary inside [t0, t1] using exact phoneme timestamps
            parts = lbl.split("_")
            init_part = parts[0] if len(parts) > 1 else ""
            rime_part = parts[-1]
            cons_samples = 0
            if init_part:
                for pi in range(min(len(phns), len(phn_t0), len(phn_t1))):
                    pt0 = float(phn_t0[pi])
                    pt1 = float(phn_t1[pi])
                    if str(phns[pi]) == init_part and (t0 - 0.025) <= pt0 <= (t0 + 0.15):
                        cons_samples = max(0, min(len(seg) // 2, int(round((pt1 - t0) * sr))))
                        break

            # Measure cent-accurate F0 stability on voiced vowel region using WORLD DIO+StoneMask
            vowel_raw = seg[cons_samples:]
            if len(vowel_raw) < int(0.11 * sr):
                continue
            v_rms = float(vowel_raw.pow(2).mean().sqrt().item())
            if v_rms < 0.02:
                continue

            v_np = np.ascontiguousarray(vowel_raw.numpy(), dtype=np.float64)
            f0_raw, t_ax = pw.dio(v_np, sr, frame_period=5.0, f0_floor=110.0, f0_ceil=780.0)
            f0_ref = pw.stonemask(v_np, f0_raw, t_ax, sr)
            f0_v = f0_ref[f0_ref > 105.0]
            if len(f0_v) < 10 or (len(f0_v) / float(max(1, len(f0_ref)))) < 0.60:
                continue
            if len(f0_v) >= 8:
                cut = max(1, int(round(len(f0_v) * 0.15)))
                core_f0 = f0_v[cut : len(f0_v) - cut] if len(f0_v) - 2 * cut >= 4 else f0_v
            else:
                core_f0 = f0_v
            med_f0 = float(np.median(core_f0))
            true_midi = float(69.0 + 12.0 * math.log2(max(80.0, med_f0) / 440.0))
            q75, q25 = np.percentile(core_f0, [75.0, 25.0])
            f0_iqr = float(12.0 * math.log2(max(float(q75), 1.0) / max(float(q25), 1.0)))
            if f0_iqr > 0.60 or abs(true_midi - midi) > 1.8:
                continue

            # Vowel-nucleus RMS normalization + cohesive HF studio brightness matching
            seg_norm = (seg / v_rms * 0.15).clamp(-0.92, 0.92)
            seg_norm = _match_hf_brightness(seg_norm, sr=sr)
            pcm_i16 = (seg_norm * 32767.0).to(torch.int16)

            reg = _pick_reg(true_midi)
            new_entry = {
                "pcm": pcm_i16,
                "midi": midi,
                "true_midi": round(true_midi, 3),
                "f0_iqr": round(f0_iqr, 3),
                "cons_samples": cons_samples,
                "rime": rime_part,
            }
            syl_pool = syllables.setdefault(lbl, [])
            same_reg_idx = next((idx for idx, e in enumerate(syl_pool) if _pick_reg(e.get("true_midi", e["midi"])) == reg), None)
            if same_reg_idx is not None:
                if f0_iqr < float(syl_pool[same_reg_idx].get("f0_iqr", 9.9)):
                    syl_pool[same_reg_idx] = new_entry
            elif len(syl_pool) < 8:
                syl_pool.append(new_entry)

            # Collect sustained vowel/rime body
            vowel_seg = seg_norm[cons_samples:]
            if len(vowel_seg) >= int(0.14 * sr):
                r_pool = rimes.setdefault(rime_part, [])
                r_entry = {
                    "pcm": (vowel_seg * 32767.0).to(torch.int16),
                    "midi": midi,
                    "true_midi": round(true_midi, 3),
                    "f0_iqr": round(f0_iqr, 3),
                }
                r_same_idx = next((idx for idx, e in enumerate(r_pool) if _pick_reg(e.get("true_midi", e["midi"])) == reg), None)
                if r_same_idx is not None:
                    if f0_iqr < float(r_pool[r_same_idx].get("f0_iqr", 9.9)):
                        r_pool[r_same_idx] = r_entry
                elif len(r_pool) < 8:
                    r_pool.append(r_entry)

            # Collect clean consonant onset burst + brief coarticulation tail
            if init_part and cons_samples >= int(0.012 * sr):
                c_end = min(len(seg_norm), cons_samples + int(0.018 * sr))
                i_pool = initials.setdefault(init_part, [])
                if len(i_pool) < 4:
                    i_pool.append((seg_norm[:c_end] * 32767.0).to(torch.int16))

        if singer1_seen % 50 == 0:
            print(
                f"[opencpop] clips={singer1_seen}/{max_singer1_clips} clean_wavs={saved_clean} "
                f"syllables={len(syllables)} rimes={len(rimes)} initials={len(initials)} breaths={len(breaths)}",
                flush=True,
            )

    bank_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sr": sr,
        "syllables": syllables,
        "rimes": rimes,
        "initials": initials,
        "breaths": [(b * 32767.0).to(torch.int16) for b in breaths],
    }
    tmp = bank_out.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(bank_out)

    stats = {
        "singer1_clips": singer1_seen,
        "clean_wavs": saved_clean,
        "unique_syllables": len(syllables),
        "unique_rimes": len(rimes),
        "unique_initials": len(initials),
        "breaths": len(breaths),
    }
    print(f"[opencpop] Saved studio bank -> {bank_out} | {json.dumps(stats)}", flush=True)
    return stats


if __name__ == "__main__":
    st = build_opencpop_bank()
    assert st["unique_rimes"] >= 34, f"Insufficient rimes: {st}"
    assert st["unique_syllables"] >= 370, f"Insufficient syllables: {st}"
    assert st["unique_initials"] >= 22, f"Insufficient initials: {st}"
