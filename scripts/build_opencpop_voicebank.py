"""Build a millisecond-exact real studio human singing voicebank from espnet/ace-opencpop-segments (singer == 1)."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from datasets import Audio, load_dataset


def _pick_reg(midi: float) -> int:
    if midi < 63.0:
        return 0
    if midi <= 68.0:
        return 1
    return 2


def build_opencpop_bank(
    max_singer1_clips: int = 550,
    max_clean_wavs: int = 120,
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

    for item in ds:
        scanned += 1
        if item.get("singer") != 1:
            if scanned >= 1200 and singer1_seen >= max_singer1_clips:
                break
            continue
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
        wav = torch.from_numpy(arr.astype(np.float32))
        if int(w_sr) != sr:
            wav = torchaudio.functional.resample(wav.unsqueeze(0), int(w_sr), sr)[0]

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

            if lbl in ("SP", "") or not (54.0 <= midi <= 79.0) or not (0.16 <= dur <= 1.25):
                continue

            seg = wav[s0:s1]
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

            # Single-clip RMS normalization preserving internal consonant/vowel dynamics
            seg_norm = (seg / rms * 0.14).clamp(-0.95, 0.95)
            pcm_i16 = (seg_norm * 32767.0).to(torch.int16)

            reg = _pick_reg(midi)
            syl_pool = syllables.setdefault(lbl, [])
            existing_regs = {_pick_reg(e["midi"]) for e in syl_pool}
            if len(syl_pool) < 4 and (reg not in existing_regs or len(syl_pool) < 3):
                syl_pool.append(
                    {
                        "pcm": pcm_i16,
                        "midi": midi,
                        "cons_samples": cons_samples,
                        "rime": rime_part,
                    }
                )

            # Collect sustained vowel/rime body
            vowel_seg = seg_norm[cons_samples:]
            if len(vowel_seg) >= int(0.14 * sr):
                v_rms = float(vowel_seg.pow(2).mean().sqrt().item())
                if v_rms >= 0.02:
                    r_pool = rimes.setdefault(rime_part, [])
                    r_regs = {_pick_reg(e["midi"]) for e in r_pool}
                    if len(r_pool) < 4 and (reg not in r_regs or len(r_pool) < 3):
                        r_pool.append(
                            {
                                "pcm": (vowel_seg * 32767.0).to(torch.int16),
                                "midi": midi,
                            }
                        )

            # Collect clean consonant onset burst + brief coarticulation tail
            if init_part and cons_samples >= int(0.012 * sr):
                c_end = min(len(seg_norm), cons_samples + int(0.016 * sr))
                i_pool = initials.setdefault(init_part, [])
                if len(i_pool) < 2:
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
    assert st["unique_rimes"] >= 30, f"Insufficient rimes: {st}"
    assert st["unique_syllables"] >= 240, f"Insufficient syllables: {st}"
