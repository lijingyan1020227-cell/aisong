"""Build a real human singing WORLD (sp, ap) vocal-tract template bank from open HF Parquet singing datasets."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf
import torch
import torchaudio

VOWEL_CENTERS = {
    "a": (730.0, 1090.0),
    "e": (530.0, 1840.0),
    "i": (290.0, 2290.0),
    "o": (500.0, 880.0),
    "u": (320.0, 870.0),
}


def _classify_vowel(sp_mean: np.ndarray, sr: int = 44100) -> str:
    n_bins = len(sp_mean)
    freqs = np.linspace(0.0, sr / 2.0, n_bins)
    # Compensate -6 dB/oct glottal spectral tilt so F1/F2 vowel peaks classify accurately
    comp = sp_mean * (1.0 + freqs / 350.0)
    f1_mask = (freqs >= 240.0) & (freqs <= 900.0)
    f2_mask = (freqs >= 750.0) & (freqs <= 2700.0)
    f1 = float(freqs[f1_mask][np.argmax(comp[f1_mask])]) if f1_mask.any() else 500.0
    f2 = float(freqs[f2_mask][np.argmax(comp[f2_mask])]) if f2_mask.any() else 1200.0

    best_v = "a"
    best_d = 1e12
    for v, (t1, t2) in VOWEL_CENTERS.items():
        d = ((f1 - t1) / 250.0) ** 2 + ((f2 - t2) / 550.0) ** 2
        if d < best_d:
            best_d = d
            best_v = v
    return best_v


def _extract_segments_from_waveform(
    wav: np.ndarray,
    sr: int,
    out_dir: Path,
    counter: int,
    max_per_clip: int = 4,
) -> int:
    if wav.ndim == 2:
        wav = wav.mean(axis=-1)
    wav = wav.astype(np.float32)
    if sr != 44100:
        t = torchaudio.functional.resample(torch.from_numpy(wav).unsqueeze(0), sr, 44100)
        wav = t[0].numpy()
        sr = 44100

    # Peak normalize
    peak = float(np.abs(wav).max())
    if peak < 1e-3:
        return 0
    wav = wav / peak * 0.9

    # Slice into 0.55s candidate singing phrases and analyze voiced frames with WORLD
    seg_len = int(0.55 * sr)
    hop_seg = int(0.70 * sr)
    added = 0
    for s0 in range(0, max(1, len(wav) - seg_len), hop_seg):
        if added >= max_per_clip:
            break
        seg = wav[s0 : s0 + seg_len].astype(np.float64)
        if float(np.sqrt(np.mean(seg ** 2))) < 0.04:
            continue
        f0, timeaxis = pw.dio(seg, sr, frame_period=5.0, f0_floor=95.0, f0_ceil=820.0)
        f0 = pw.stonemask(seg, f0, timeaxis, sr)
        voiced = f0 > 80.0
        if voiced.mean() < 0.55:
            continue

        sp = pw.cheaptrick(seg, f0, timeaxis, sr)
        ap = pw.d4c(seg, f0, timeaxis, sr)
        # Keep strictly voiced frames for clean sustain & formant purity
        sp_v = sp[voiced].astype(np.float32)
        ap_v = ap[voiced].astype(np.float32)
        f0_v = f0[voiced].astype(np.float32)
        if len(sp_v) < 25:
            continue

        vowel = _classify_vowel(sp_v.mean(axis=0), sr=sr)
        out_p = out_dir / f"human_{vowel}_{counter + added:04d}.npz"
        np.savez_compressed(
            out_p,
            sp=sp_v,
            ap=ap_v,
            base_f0=np.array(float(np.median(f0_v)), dtype=np.float32),
            vowel=np.array(vowel),
        )
        added += 1
    return added


def build_voicebank(out_dir: Path = Path("data_cache/voicebank"), target_count: int = 48) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob("human_*.npz"))
    if len(existing) >= 24:
        print(f"[voicebank] Reusing {len(existing)} existing real-human WORLD templates in {out_dir}", flush=True)
        return len(existing)

    from datasets import Audio, load_dataset

    repos = [
        ("ccmusic-database/acapella", "train"),
        ("espnet/ace-opencpop-segments", "train"),
        ("GTSinger/GTSinger", "train"),
        ("NCSOFT/Designed-Vocalizations-Dataset", "train"),
        ("lmms-lab-audio/vocalsound", "test"),
    ]

    total = len(existing)
    for repo, split in repos:
        if total >= target_count:
            break
        print(f"[voicebank] Streaming real human vocals from {repo} ({split})...", flush=True)
        try:
            ds = load_dataset(repo, split=split, streaming=True)
            if "audio" in ds.column_names:
                ds = ds.cast_column("audio", Audio(decode=False))
            else:
                continue
            seen = 0
            for item in ds:
                if total >= target_count or seen >= 35:
                    break
                seen += 1
                aud = item.get("audio")
                if not isinstance(aud, dict):
                    continue
                try:
                    if aud.get("bytes"):
                        arr, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
                    elif aud.get("path") and Path(aud["path"]).exists():
                        arr, sr = sf.read(aud["path"], dtype="float32")
                    else:
                        continue
                except Exception:
                    continue
                added = _extract_segments_from_waveform(arr, int(sr), out_dir, total, max_per_clip=4)
                total += added
            print(f"[voicebank] After {repo}: {total} human templates saved", flush=True)
        except Exception as exc:
            print(f"[voicebank][warn] Skipped {repo}: {exc}", flush=True)

    final_n = len(list(out_dir.glob("human_*.npz")))
    print(f"[voicebank] Total real-human WORLD vocal templates: {final_n}", flush=True)
    return final_n


if __name__ == "__main__":
    n = build_voicebank()
    if n < 20:
        raise SystemExit(f"Insufficient human vocal templates extracted: {n}")
