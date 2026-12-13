"""Offline ETL preprocessor -> 44.1kHz stereo WebDataset .tar shards with optional Demucs/Whisper."""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

# Krumhansl-Schmuckler key profiles (C=0 .. B=11)
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _load_stereo_44k(path: Path, target_sr: int = 44100) -> np.ndarray:
    try:
        arr, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(arr.T)
    except Exception:
        wav, sr = torchaudio.load(str(path))
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    # Peak + RMS normalize safely
    peak = wav.abs().max().item()
    if peak > 1e-5:
        wav = wav * min(0.95 / peak, 2.5)
    return wav.numpy().astype(np.float32)  # [2, L]


def _estimate_bpm_and_key(wav_stereo: np.ndarray, sr: int = 44100) -> tuple[float, int, str]:
    try:
        import librosa
        mono = 0.5 * (wav_stereo[0] + wav_stereo[1])
        tempo, _ = librosa.beat.beat_track(y=mono[: sr * 30], sr=sr)
        bpm = float(np.atleast_1d(tempo)[0]) if np.isfinite(tempo).all() else 120.0
        chroma = librosa.feature.chroma_stft(y=mono[: sr * 30], sr=sr).mean(axis=1)
        best_corr = -1e9
        best_key = 0
        best_name = "C:maj"
        for k in range(12):
            c_shift = np.roll(chroma, -k)
            corr_maj = float(np.corrcoef(c_shift, _MAJOR_PROFILE)[0, 1])
            corr_min = float(np.corrcoef(c_shift, _MINOR_PROFILE)[0, 1])
            if corr_maj > best_corr:
                best_corr, best_key, best_name = corr_maj, k, f"{_PITCH_CLASSES[k]}:maj"
            if corr_min > best_corr:
                best_corr, best_key, best_name = corr_min, k, f"{_PITCH_CLASSES[k]}:min"
        return max(50.0, min(200.0, bpm)), best_key, best_name
    except Exception:
        return 120.0, 0, "C:maj"


def _maybe_run_demucs_and_whisper(
    audio_path: Path,
    use_demucs: bool,
    use_whisper: bool,
) -> tuple[dict[str, np.ndarray] | None, str, str]:
    stems_out: dict[str, np.ndarray] | None = None
    lyrics_out = ""
    lang_out = ""

    if use_demucs:
        try:
            # Strictly offline ETL helper only (User Decision A2)
            from demucs.apply import apply_model
            from demucs.pretrained import get_model

            model = get_model("htdemucs").eval()
            wav, sr = torchaudio.load(str(audio_path))
            if sr != 44100:
                wav = torchaudio.functional.resample(wav, sr, 44100)
            if wav.shape[0] == 1:
                wav = wav.repeat(2, 1)
            with torch.no_grad():
                sources = apply_model(model, wav.unsqueeze(0), shifts=0)[0]  # [4, 2, L]
            stems_out = {name: sources[i].cpu().numpy() for i, name in enumerate(model.sources)}
        except Exception as exc:
            print(f"[preprocess][warn] Demucs skipped on {audio_path.name}: {exc}")

    if use_whisper:
        try:
            # Strictly offline ETL helper only (User Decision A2)
            from faster_whisper import WhisperModel

            w_model = WhisperModel("large-v3-turbo", device="cuda" if torch.cuda.is_available() else "cpu")
            segs, info = w_model.transcribe(str(audio_path))
            lyrics_out = " ".join(s.text.strip() for s in segs if s.text.strip())
            if info.language in ("zh", "en", "ja"):
                lang_out = info.language
        except Exception as exc:
            print(f"[preprocess][warn] Whisper skipped on {audio_path.name}: {exc}")

    return stems_out, lyrics_out, lang_out


def _write_sample_to_tar(tar: tarfile.TarFile, key: str, wav_stereo: np.ndarray, meta: dict) -> None:
    wav_buf = io.BytesIO()
    sf.write(wav_buf, wav_stereo.T, 44100, format="WAV", subtype="PCM_16")
    wav_bytes = wav_buf.getvalue()
    w_info = tarfile.TarInfo(name=f"{key}.wav")
    w_info.size = len(wav_bytes)
    tar.addfile(w_info, io.BytesIO(wav_bytes))

    meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    m_info = tarfile.TarInfo(name=f"{key}.json")
    m_info.size = len(meta_bytes)
    tar.addfile(m_info, io.BytesIO(meta_bytes))


def preprocess_to_shards(
    input_dir: Path,
    output_dir: Path,
    samples_per_shard: int = 256,
    use_demucs: bool = False,
    use_whisper: bool = False,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_files = sorted(
        p for p in input_dir.rglob("*") if p.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg"}
    )
    if not audio_files:
        print(f"[preprocess] No audio files found under {input_dir}")
        return []

    shards: list[Path] = []
    shard_idx = 0
    in_shard = 0
    tar: tarfile.TarFile | None = None

    def _open_next_tar() -> tarfile.TarFile:
        nonlocal shard_idx, in_shard
        p = output_dir / f"shard_{shard_idx:06d}.tar"
        shards.append(p)
        shard_idx += 1
        in_shard = 0
        return tarfile.open(p, "w")

    tar = _open_next_tar()
    for idx, audio_path in enumerate(audio_files):
        try:
            wav = _load_stereo_44k(audio_path)
        except Exception as exc:
            print(f"[preprocess][warn] Skipping unreadable {audio_path}: {exc}")
            continue

        meta_path = audio_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        meta.setdefault("domain", "songs")
        if meta.get("domain") == "sfx":
            bpm, key_semitone, key_name = 120.0, 0, "C:maj"
        else:
            bpm, key_semitone, key_name = _estimate_bpm_and_key(wav)
        meta["bpm"] = round(bpm, 2)
        meta["key_semitone"] = key_semitone
        meta["key_name"] = key_name
        meta["duration_sec"] = round(wav.shape[-1] / 44100.0, 3)

        stems, w_lyrics, w_lang = _maybe_run_demucs_and_whisper(
            audio_path,
            use_demucs=use_demucs and meta["domain"] == "songs",
            use_whisper=use_whisper and meta["domain"] in ("vocals", "songs"),
        )
        if w_lyrics and not meta.get("lyrics"):
            meta["lyrics"] = w_lyrics
        if w_lang and not meta.get("language"):
            meta["language"] = w_lang

        _write_sample_to_tar(tar, f"{idx:08d}", wav, meta)
        in_shard += 1

        if stems:
            for s_name, s_wav in stems.items():
                if in_shard >= samples_per_shard:
                    tar.close()
                    tar = _open_next_tar()
                s_meta = dict(meta)
                s_meta["domain"] = "vocals" if s_name == "vocals" else "stems"
                s_meta["stem_role"] = s_name
                _write_sample_to_tar(tar, f"{idx:08d}_{s_name}", s_wav, s_meta)
                in_shard += 1

        if in_shard >= samples_per_shard:
            tar.close()
            tar = _open_next_tar()

    if tar is not None:
        tar.close()
    print(f"[preprocess] Wrote {len(shards)} WebDataset shards into {output_dir}")
    return shards


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess audio pools into 44.1kHz stereo WebDataset tar shards")
    parser.add_argument("--input-dir", type=Path, default=Path("data_cache/raw/normalized"))
    parser.add_argument("--output-dir", type=Path, default=Path("data_cache/shards"))
    parser.add_argument("--samples-per-shard", type=int, default=256)
    parser.add_argument("--use-demucs", action="store_true")
    parser.add_argument("--use-whisper", action="store_true")
    parser.add_argument("--gcs-bucket", type=str, default=os.environ.get("OMNISONIC_BUCKET", ""))
    args = parser.parse_args()

    preprocess_to_shards(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        samples_per_shard=args.samples_per_shard,
        use_demucs=args.use_demucs,
        use_whisper=args.use_whisper,
    )
    if args.gcs_bucket:
        subprocess.run(["gsutil", "-m", "rsync", "-r", str(args.output_dir), f"gs://{args.gcs_bucket}/shards"], check=False)


if __name__ == "__main__":
    main()
