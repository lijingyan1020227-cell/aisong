"""Expand real singing & multi-genre music corpus and rebuild WebDataset training shards."""

from __future__ import annotations

import io
import json
import random
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from omnisonic.conditioners_utils.prompt_parser import parse_one_line_prompt
from omnisonic.data.preprocess import preprocess_to_shards
from omnisonic.data.symbolic_corpus import (
    CHORD_TRIADS,
    GENRES,
    SCALES,
    NoteEvent,
    _snap_to_scale,
)
from omnisonic.studio.sf2_renderer import find_fluidsynth_and_soundfont, render_instrument_stem
from scripts.setup_human_voicebank import _extract_segments_from_waveform


def _save_stereo_44k(wav_arr: np.ndarray, src_sr: int, dst_wav: Path, meta: dict) -> bool:
    try:
        if wav_arr.ndim == 1:
            t = torch.from_numpy(wav_arr.astype(np.float32)).unsqueeze(0).repeat(2, 1)
        else:
            arr = wav_arr.astype(np.float32)
            if arr.shape[0] <= 2 and arr.shape[1] > 4:
                t = torch.from_numpy(arr)
            else:
                t = torch.from_numpy(arr.T)
            if t.shape[0] == 1:
                t = t.repeat(2, 1)
            elif t.shape[0] > 2:
                t = t[:2]
        if src_sr != 44100:
            t = torchaudio.functional.resample(t, int(src_sr), 44100)
        peak = float(t.abs().max().item())
        if peak < 1e-3 or t.shape[-1] < 22050:
            return False
        t = t / peak * 0.90
        dst_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst_wav), t.numpy().T, 44100, subtype="PCM_16")
        dst_wav.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return True
    except Exception:
        return False


def sync_existing_real_vocals(norm_root: Path, vb_dir: Path) -> int:
    real_dir = norm_root / "real_vocals"
    voc_dir = norm_root / "vocals"
    voc_dir.mkdir(parents=True, exist_ok=True)
    vb_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    vb_total = len(list(vb_dir.glob("human_*.npz")))
    if real_dir.exists():
        for wav_p in sorted(real_dir.glob("*.wav")):
            dst = voc_dir / wav_p.name
            if not dst.exists():
                shutil.copy2(wav_p, dst)
            meta_p = dst.with_suffix(".json")
            if not meta_p.exists():
                meta_p.write_text(
                    json.dumps(
                        {
                            "domain": "vocals",
                            "language": "zh",
                            "vocal_style": "female_pop",
                            "source": "real_vocals",
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            count += 1
            if vb_total < 96:
                try:
                    arr, sr = sf.read(str(wav_p), dtype="float32")
                    added = _extract_segments_from_waveform(arr, int(sr), vb_dir, vb_total, max_per_clip=2)
                    vb_total += added
                except Exception:
                    pass
    print(f"[expand] Synced {count} real_vocals into vocals/ (voicebank={vb_total})", flush=True)
    return vb_total


def stream_hf_vocals_and_music(norm_root: Path, vb_total: int) -> tuple[int, int]:
    voc_dir = norm_root / "vocals"
    songs_dir = norm_root / "songs"
    voc_dir.mkdir(parents=True, exist_ok=True)
    songs_dir.mkdir(parents=True, exist_ok=True)
    vb_dir = Path("data_cache/voicebank")

    try:
        from datasets import Audio, load_dataset
    except Exception as exc:
        print(f"[expand][warn] datasets import failed: {exc}", flush=True)
        return 0, 0

    voc_added = 0
    for repo, lang, style, limit in [
        ("espnet/ace-opencpop-segments", "zh", "female_pop", 35),
        ("ccmusic-database/acapella", "en", "female_pop", 25),
        ("NCSOFT/Designed-Vocalizations-Dataset", "vocalise", "vocalise_angelic_ah", 25),
    ]:
        try:
            ds = load_dataset(repo, split="train", streaming=True)
            if "audio" not in ds.column_names:
                continue
            ds = ds.cast_column("audio", Audio(decode=False))
            n = 0
            for idx, item in enumerate(ds):
                if n >= limit:
                    break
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
                dst = voc_dir / f"hf_{repo.split('/')[-1]}_{idx:04d}.wav"
                ok = True
                if not dst.exists():
                    ok = _save_stereo_44k(
                        arr,
                        int(sr),
                        dst,
                        {
                            "domain": "vocals",
                            "language": lang,
                            "vocal_style": style,
                            "lyrics": str(item.get("text") or "<vocalise:ah>"),
                            "source": repo,
                        },
                    )
                if ok:
                    n += 1
                    voc_added += 1
                    if vb_total < 96:
                        vb_total += _extract_segments_from_waveform(arr, int(sr), vb_dir, vb_total, max_per_clip=2)
            print(f"[expand] Streamed {n} vocal clips from {repo} (vb={vb_total})", flush=True)
        except Exception as exc:
            print(f"[expand][warn] Skipped vocal repo {repo}: {exc}", flush=True)

    song_added = 0
    for repo, split, limit in [
        ("marsyas/gtzan", "train", 30),
        ("lewtun/music_genres", "train", 30),
        ("ccmusic-database/music_genre", "train", 30),
    ]:
        try:
            ds = load_dataset(repo, split=split, streaming=True)
            if "audio" not in ds.column_names:
                continue
            ds = ds.cast_column("audio", Audio(decode=False))
            n = 0
            for idx, item in enumerate(ds):
                if n >= limit:
                    break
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
                dst = songs_dir / f"hf_{repo.split('/')[-1]}_{idx:04d}.wav"
                if dst.exists() or _save_stereo_44k(
                    arr,
                    int(sr),
                    dst,
                    {
                        "domain": "songs",
                        "language": "instrumental",
                        "vocal_style": "none",
                        "instruments": ["electric_guitar", "piano", "bass_guitar", "rock_drums"],
                        "source": repo,
                    },
                ):
                    n += 1
                    song_added += 1
            print(f"[expand] Streamed {n} songs from {repo}", flush=True)
        except Exception as exc:
            print(f"[expand][warn] Skipped song repo {repo}: {exc}", flush=True)

    return voc_added, song_added


def ensure_multigenre_songs(norm_root: Path, target_min: int = 42) -> int:
    """Renders rich lossless FluidR3_GM multi-instrument arrangements if HF song repos yield fewer than target_min."""
    songs_dir = norm_root / "songs"
    songs_dir.mkdir(parents=True, exist_ok=True)
    existing = list(songs_dir.glob("*.wav"))
    if len(existing) >= target_min:
        return len(existing)

    genre_presets = [
        ("rock", "minor", 138.0, ["electric_guitar", "piano", "bass_guitar", "rock_drums"]),
        ("anime_rock", "minor", 150.0, ["electric_guitar", "violin", "piano", "rock_drums"]),
        ("ancient_cn", "pentatonic_minor", 112.0, ["guzheng", "erhu", "dizi", "taiko"]),
        ("pop", "major", 118.0, ["piano", "clean_electric_guitar", "cello", "acoustic_drums"]),
        ("ballad", "major", 78.0, ["grand_piano", "solo_cello", "acoustic_guitar", "acoustic_drums"]),
        ("orchestral", "harmonic_minor", 124.0, ["string_ensemble", "brass_section", "timpani", "choir_pad"]),
        ("edm", "dorian", 128.0, ["synth_lead", "synth_pad", "synth_bass_808", "edm_four_on_floor"]),
    ]

    sr = 44100
    dur_sec = 16.0
    total_samples = int(dur_sec * sr)
    needed = target_min - len(existing)
    rng = random.Random(2026)

    for idx in range(needed):
        g, sc_name, bpm, insts = genre_presets[idx % len(genre_presets)]
        root_pc = rng.choice([0, 2, 4, 5, 7, 9, 11])
        scale_iv = SCALES[sc_name]
        bars = max(4, int(round(dur_sec * bpm / 60.0 / 4.0)))
        sec_per_beat = 60.0 / bpm
        lead_evs, chord_evs, bass_evs, drum_evs = [], [], [], []
        chord_cycle = [["i", "VI", "III", "VII"], ["I", "V", "vi", "IV"]][idx % 2]
        for b in range(bars):
            triad = CHORD_TRIADS[chord_cycle[b % 4]]
            for p in [0, 2, 4, 6, 8, 10, 12, 14] if idx % 2 == 0 else [0, 3, 6, 8, 12]:
                note = _snap_to_scale(64 + root_pc + triad[(p // 2 + b) % 3] + (p % 4), root_pc, scale_iv)
                lead_evs.append(NoteEvent("lead1", b * 4.0 + p * 0.25, 0.5, note, 96, "Chorus"))
            for iv in triad:
                chord_evs.append(NoteEvent("chords", b * 4.0, 4.0, 48 + root_pc + iv, 82, "Chorus"))
            bass_root = 36 + ((root_pc + triad[0]) % 12)
            for p in [0, 4, 8, 12]:
                bass_evs.append(NoteEvent("bass", b * 4.0 + p * 0.25, 0.75, bass_root, 100, "Chorus"))
            for p in [0, 8]:
                drum_evs.append(NoteEvent("drums", b * 4.0 + p * 0.25, 0.5, 36, 110, "Chorus"))
            for p in [4, 12]:
                drum_evs.append(NoteEvent("drums", b * 4.0 + p * 0.25, 0.5, 38, 105, "Chorus"))
            for p in range(0, 16, 2):
                drum_evs.append(NoteEvent("drums", b * 4.0 + p * 0.25, 0.25, 42, 75, "Chorus"))

        mix = (
            render_instrument_stem(lead_evs, insts[0], bpm, total_samples, sr, pan=44) * 0.45
            + render_instrument_stem(chord_evs, insts[1], bpm, total_samples, sr, pan=84) * 0.40
            + render_instrument_stem(bass_evs, "bass_guitar", bpm, total_samples, sr, pan=64) * 0.45
            + render_instrument_stem(drum_evs, "rock_drums", bpm, total_samples, sr, is_drums=True, pan=64) * 0.50
        )
        peak = float(mix.abs().max().item())
        if peak > 1e-5:
            mix = mix / peak * 0.88
        out_p = songs_dir / f"sf2_studio_{idx:04d}_{g}.wav"
        sf.write(str(out_p), mix.numpy().T, sr, subtype="PCM_16")
        out_p.with_suffix(".json").write_text(
            json.dumps(
                {
                    "domain": "songs",
                    "language": "instrumental",
                    "vocal_style": "none",
                    "instruments": insts,
                    "bpm": bpm,
                    "source": "fluidr3_studio_gen",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    final_n = len(list(songs_dir.glob("*.wav")))
    print(f"[expand] songs/ pool ready: {final_n} stereo tracks", flush=True)
    return final_n


def main() -> None:
    norm_root = Path("data_cache/raw/normalized")
    vb_dir = Path("data_cache/voicebank")
    vb_total = sync_existing_real_vocals(norm_root, vb_dir)
    stream_hf_vocals_and_music(norm_root, vb_total)
    ensure_multigenre_songs(norm_root, target_min=42)

    # Rebuild shards cleanly in staging then swap into data_cache/shards
    staging = Path("data_cache/shards_rebuilt")
    if staging.exists():
        shutil.rmtree(staging)
    shards = preprocess_to_shards(norm_root, staging, samples_per_shard=256)
    shards_dir = Path("data_cache/shards")
    shards_dir.mkdir(parents=True, exist_ok=True)
    for old_t in shards_dir.glob("*.tar"):
        old_t.unlink()
    for p in shards:
        shutil.move(str(p), str(shards_dir / p.name))
    shutil.rmtree(staging, ignore_errors=True)
    print(f"[expand] Final WebDataset shards in {shards_dir}: {len(list(shards_dir.glob('*.tar')))}", flush=True)


if __name__ == "__main__":
    main()
