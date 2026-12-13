"""Automated open-dataset harvester for vocals (zh/en/ja/vocalise), stems, SFX, and songs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from omnisonic.conditioners_utils.taxonomy import ESC50_TO_SFX

# Direct open-license archive endpoints
OPEN_ARCHIVES = {
    "esc50": "https://github.com/karolpiczak/ESC-50/archive/master.zip",
    "vocalset": "https://zenodo.org/records/1193957/files/VocalSet.zip?download=1",
    "fma_small": "https://os.unil.cloud.switch.ch/fma/fma_small.zip",
}

# HuggingFace open streaming repositories (gracefully skipped if mirror unavailable)
HF_VOCAL_REPOS = [
    ("zh", "amphion/Opencpop", "female_mandarin_ballad"),
    ("zh", "amphion/M4Singer", "female_mandarin_ballad"),
    ("ja", "jsut/jsut_song", "female_pop"),
    ("en", "ccmusic-database/singing_voice", "female_pop"),
]


def _download_file(url: str, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        print(f"[harvest] Reusing cached archive: {dst}")
        return True
    print(f"[harvest] Downloading {url} -> {dst}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "OmniSonicHarvester/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as f:
            shutil.copyfileobj(resp, f, length=1024 * 1024)
        return True
    except Exception as exc:
        print(f"[harvest][warn] Failed downloading {url}: {exc}")
        return False


def harvest_esc50(raw_root: Path) -> int:
    zip_path = raw_root / "archives" / "esc50.zip"
    if not _download_file(OPEN_ARCHIVES["esc50"], zip_path):
        return 0
    extract_dir = raw_root / "sfx_esc50"
    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    meta_csv = next(extract_dir.rglob("meta/esc50.csv"), None)
    audio_dir = next(extract_dir.rglob("audio"), None)
    if not meta_csv or not audio_dir:
        return 0

    out_dir = raw_root / "normalized" / "sfx"
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(meta_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cat = row.get("category", "")
            sfx_label = ESC50_TO_SFX.get(cat)
            if not sfx_label:
                continue
            src = audio_dir / row["filename"]
            if not src.exists():
                continue
            dst_wav = out_dir / f"esc50_{count:05d}_{sfx_label}.wav"
            dst_json = dst_wav.with_suffix(".json")
            if not dst_wav.exists():
                shutil.copy2(src, dst_wav)
            dst_json.write_text(
                json.dumps({"domain": "sfx", "sfx_label": sfx_label, "source": "esc50"}, ensure_ascii=False),
                encoding="utf-8",
            )
            count += 1
    print(f"[harvest] Harvested {count} mapped SFX clips from ESC-50")
    return count


def harvest_vocalset(raw_root: Path) -> int:
    zip_path = raw_root / "archives" / "VocalSet.zip"
    if not _download_file(OPEN_ARCHIVES["vocalset"], zip_path):
        return 0
    extract_dir = raw_root / "vocals_vocalset"
    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    out_dir = raw_root / "normalized" / "vocals"
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for wav in extract_dir.rglob("*.wav"):
        name_low = wav.name.lower()
        vowel = "ah"
        for v in ("a", "e", "i", "o", "u"):
            if f"_{v}_" in name_low or name_low.endswith(f"_{v}.wav"):
                vowel = {"a": "ah", "e": "ee", "i": "ee", "o": "oh", "u": "oo"}[v]
                break
        style = "vocalise_angelic_ah" if "vibrato" in name_low or "straight" in name_low else "female_soprano_opera"
        dst_wav = out_dir / f"vocalset_{count:06d}.wav"
        if not dst_wav.exists():
            shutil.copy2(wav, dst_wav)
        dst_wav.with_suffix(".json").write_text(
            json.dumps(
                {
                    "domain": "vocals",
                    "language": "vocalise",
                    "vocal_style": style,
                    "lyrics": f"<vocalise:{vowel}> <vibrato>",
                    "source": "vocalset",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        count += 1
    print(f"[harvest] Harvested {count} vocalise clips from VocalSet")
    return count


def harvest_hf_vocals(raw_root: Path, max_per_repo: int = 2000) -> int:
    try:
        import soundfile as sf
        from datasets import load_dataset
    except Exception as exc:
        print(f"[harvest][warn] datasets/soundfile missing ({exc}), skipping HF vocal stream")
        return 0

    out_dir = raw_root / "normalized" / "vocals"
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for lang, repo, style in HF_VOCAL_REPOS:
        try:
            ds = load_dataset(repo, split="train", streaming=True)
            repo_count = 0
            for sample in ds:
                if repo_count >= max_per_repo:
                    break
                audio = sample.get("audio")
                if not isinstance(audio, dict) or "array" not in audio:
                    continue
                wav_path = out_dir / f"hf_{lang}_{total:06d}.wav"
                sf.write(wav_path, audio["array"], int(audio.get("sampling_rate", 44100)))
                lyrics = sample.get("text") or sample.get("lyrics") or sample.get("transcription") or ""
                wav_path.with_suffix(".json").write_text(
                    json.dumps(
                        {
                            "domain": "vocals",
                            "language": lang,
                            "vocal_style": style,
                            "lyrics": lyrics,
                            "source": repo,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                repo_count += 1
                total += 1
            print(f"[harvest] Streamed {repo_count} {lang} vocal items from {repo}")
        except Exception as exc:
            print(f"[harvest][warn] Skipping HF repo {repo}: {exc}")
    return total


def harvest_fma_songs(raw_root: Path, max_files: int = 8000) -> int:
    zip_path = raw_root / "archives" / "fma_small.zip"
    if not _download_file(OPEN_ARCHIVES["fma_small"], zip_path):
        return 0
    extract_dir = raw_root / "songs_fma"
    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    out_dir = raw_root / "normalized" / "songs"
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for mp3 in extract_dir.rglob("*.mp3"):
        if count >= max_files:
            break
        dst = out_dir / f"fma_{count:06d}.mp3"
        if not dst.exists():
            shutil.copy2(mp3, dst)
        dst.with_suffix(".json").write_text(
            json.dumps(
                {
                    "domain": "songs",
                    "language": "instrumental",
                    "vocal_style": "none",
                    "instruments": ["electric_guitar", "acoustic_drums", "bass_guitar", "piano"],
                    "source": "fma_small",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        count += 1
    print(f"[harvest] Harvested {count} full song clips from FMA-small")
    return count


def harvest_quick_bootstrap(raw_root: Path) -> dict[str, int]:
    """Fast 1-2 minute bootstrap: ESC-50 SFX + HF streaming audio, with procedural audio backup if offline."""
    import numpy as np
    import soundfile as sf

    counts: dict[str, int] = {"sfx_esc50": 0, "hf_stream": 0, "harmonic_backup": 0}
    counts["sfx_esc50"] = harvest_esc50(raw_root)

    # Try fast HF streaming across music & singing repositories
    try:
        from datasets import load_dataset

        for repo, domain, lang, style, insts, limit in [
            ("ashraq/esc50", "sfx", "instrumental", "none", [], 60),
            ("marsyas/gtzan", "songs", "instrumental", "none", ["electric_guitar", "acoustic_drums", "bass_guitar", "piano"], 40),
            ("amphion/Opencpop", "vocals", "zh", "female_mandarin_ballad", [], 40),
        ]:
            out_dir = raw_root / "normalized" / domain
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                ds = load_dataset(repo, split="train", streaming=True)
                n = 0
                for item in ds:
                    if n >= limit:
                        break
                    audio = item.get("audio")
                    if not isinstance(audio, dict) or "array" not in audio:
                        continue
                    wav_p = out_dir / f"quick_{repo.replace('/', '_')}_{n:04d}.wav"
                    sf.write(wav_p, audio["array"], int(audio.get("sampling_rate", 44100)))
                    meta: dict = {"domain": domain, "source": repo}
                    if domain == "sfx":
                        cat = str(item.get("category", "rain"))
                        meta["sfx_label"] = ESC50_TO_SFX.get(cat, "rain")
                    elif domain == "vocals":
                        meta.update({"language": lang, "vocal_style": style, "lyrics": item.get("text") or "<vocalise:ah>"})
                    else:
                        meta.update({"language": lang, "vocal_style": style, "instruments": insts})
                    wav_p.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                    n += 1
                    counts["hf_stream"] += 1
                print(f"[harvest] Quick-streamed {n} clips from {repo}")
            except Exception as exc:
                print(f"[harvest][warn] Quick stream skipped {repo}: {exc}")
    except Exception as exc:
        print(f"[harvest][warn] HF streaming unavailable: {exc}")

    # Guarantee non-empty vocal & stem pools for procedural mixer even if external mirrors fail
    sr = 44100
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    voc_dir = raw_root / "normalized" / "vocals"
    stem_dir = raw_root / "normalized" / "stems"
    voc_dir.mkdir(parents=True, exist_ok=True)
    stem_dir.mkdir(parents=True, exist_ok=True)
    if not any(voc_dir.glob("*.wav")):
        for idx, (lang, style, f0, lyr) in enumerate([
            ("zh", "female_pop", 329.63, "[Verse] 風雨夜歸人 [Chorus] 心中火光不滅"),
            ("ja", "female_anime_rock", 392.00, "[Verse] 夜明けの空へ [Chorus] 燃え上がれ"),
            ("en", "male_rock_raspy", 220.00, "[Verse] Thunder in the night [Chorus] Rise again"),
            ("vocalise", "vocalise_angelic_ah", 440.00, "[Verse] <vocalise:ah> <vibrato> [Chorus] <vocalise:oh>"),
        ]):
            # Harmonic formant vowel synthesis
            sig = (0.35 * np.sin(2 * np.pi * f0 * t) + 0.2 * np.sin(4 * np.pi * f0 * t) + 0.1 * np.sin(6 * np.pi * f0 * t)) * np.sin(np.pi * t / 4.0)
            p = voc_dir / f"synth_vocal_{idx:02d}.wav"
            sf.write(p, np.stack([sig, sig], axis=-1), sr)
            p.with_suffix(".json").write_text(json.dumps({"domain": "vocals", "language": lang, "vocal_style": style, "lyrics": lyr}, ensure_ascii=False), encoding="utf-8")
            counts["harmonic_backup"] += 1
    if not any(stem_dir.glob("*.wav")):
        for idx, (inst, f0) in enumerate([
            ("electric_guitar", 164.81),
            ("guzheng", 293.66),
            ("cello", 130.81),
            ("piano", 261.63),
            ("taiko", 73.42),
        ]):
            env = np.exp(-3.0 * (t % 0.5))
            sig = (0.4 * np.sin(2 * np.pi * f0 * t) + 0.18 * np.sin(4 * np.pi * f0 * t)) * env
            p = stem_dir / f"synth_stem_{idx:02d}_{inst}.wav"
            sf.write(p, np.stack([sig, sig * 0.9], axis=-1), sr)
            p.with_suffix(".json").write_text(json.dumps({"domain": "stems", "instruments": [inst], "key_semitone": 0}, ensure_ascii=False), encoding="utf-8")
            counts["harmonic_backup"] += 1
    return counts


def sync_to_gcs(local_dir: Path, gcs_bucket: str, prefix: str = "raw") -> None:
    uri = f"gs://{gcs_bucket}/{prefix}"
    print(f"[harvest] Syncing {local_dir} -> {uri}")
    subprocess.run(["gsutil", "-m", "rsync", "-r", str(local_dir), uri], check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest open music, multilingual vocal, stem, and SFX datasets")
    parser.add_argument("--output-dir", type=Path, default=Path("data_cache/raw"))
    parser.add_argument("--domains", type=str, default="sfx,vocals,songs")
    parser.add_argument("--gcs-bucket", type=str, default=os.environ.get("OMNISONIC_BUCKET", ""))
    parser.add_argument("--hf-max-per-repo", type=int, default=2000)
    parser.add_argument("--quick-bootstrap", action="store_true")
    args = parser.parse_args()

    domains = {d.strip().lower() for d in args.domains.split(",") if d.strip()}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.quick_bootstrap:
        counts = harvest_quick_bootstrap(args.output_dir)
    else:
        counts = {}
        if "sfx" in domains:
            counts["esc50"] = harvest_esc50(args.output_dir)
        if "vocals" in domains:
            counts["vocalset"] = harvest_vocalset(args.output_dir)
            counts["hf_vocals"] = harvest_hf_vocals(args.output_dir, max_per_repo=args.hf_max_per_repo)
        if "songs" in domains:
            counts["fma_small"] = harvest_fma_songs(args.output_dir)

    print(f"[harvest] Summary: {json.dumps(counts)}")
    if args.gcs_bucket:
        sync_to_gcs(args.output_dir / "normalized", args.gcs_bucket, prefix="raw_normalized")


if __name__ == "__main__":
    main()
