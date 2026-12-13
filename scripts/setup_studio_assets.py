"""Download standalone Windows FluidSynth, open studio SoundFont (.sf2), and real singing formants."""

from __future__ import annotations

import io
import json
import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path

FLUIDSYNTH_FALLBACK_URLS = [
    "https://github.com/FluidSynth/fluidsynth/releases/download/v2.6.3/fluidsynth-v2.6.3-win10-x64-cpp11.zip",
    "https://github.com/FluidSynth/fluidsynth/releases/download/v2.4.3/fluidsynth-2.4.3-win10-x64.zip",
]

SOUNDFONT_MIRRORS = [
    ("FluidR3_GM.sf2", "https://github.com/urish/cinto/raw/master/media/FluidR3%20GM.sf2", 20 * 1024 * 1024),
    ("MuseScore_General.sf2", "https://osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2", 20 * 1024 * 1024),
]


def _download(url: str, dst: Path, timeout: int = 300) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[assets] Downloading {url} -> {dst}", flush=True)
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
        req = urllib.request.Request(url, headers={"User-Agent": "OmniSonicStudio/2.0"})
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f, length=1024 * 1024)
        tmp.replace(dst)
        return True
    except Exception as exc:
        print(f"[assets][warn] Download failed ({url}): {exc}", flush=True)
        if tmp.exists():
            tmp.unlink()
        return False


def setup_fluidsynth(bin_dir: Path) -> Path | None:
    fs_root = bin_dir / "fluidsynth"
    existing = next(fs_root.rglob("fluidsynth.exe"), None) if fs_root.exists() else None
    if existing:
        print(f"[assets] Found FluidSynth: {existing}", flush=True)
        return existing

    urls: list[str] = []
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/FluidSynth/fluidsynth/releases/latest",
            headers={"User-Agent": "OmniSonicStudio/2.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
        for asset in rel.get("assets", []):
            name = asset.get("name", "").lower()
            if "win10-x64" in name or ("win" in name and "x64" in name and name.endswith(".zip")):
                urls.append(asset["browser_download_url"])
    except Exception as exc:
        print(f"[assets][warn] GitHub API check failed: {exc}", flush=True)

    urls.extend(FLUIDSYNTH_FALLBACK_URLS)
    zip_dst = bin_dir / "fluidsynth.zip"
    for url in urls:
        if _download(url, zip_dst, timeout=60) and zipfile.is_zipfile(zip_dst):
            fs_root.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_dst, "r") as zf:
                zf.extractall(fs_root)
            zip_dst.unlink(missing_ok=True)
            exe = next(fs_root.rglob("fluidsynth.exe"), None)
            if exe:
                print(f"[assets] Installed FluidSynth -> {exe}", flush=True)
                return exe
    return None


def setup_soundfont(sf_dir: Path) -> Path | None:
    for ext in (".sf2", ".sf3"):
        cand = sf_dir / f"studio{ext}"
        if cand.exists() and cand.stat().st_size > 5 * 1024 * 1024:
            print(f"[assets] Reusing studio SoundFont: {cand} ({cand.stat().st_size // (1024 * 1024)} MB)", flush=True)
            return cand

    sf_dir.mkdir(parents=True, exist_ok=True)
    for name, url, min_bytes in SOUNDFONT_MIRRORS:
        dst = sf_dir / name
        if _download(url, dst, timeout=300):
            target_ext = ".sf3" if name.lower().endswith(".sf3") else ".sf2"
            studio_sf = sf_dir / f"studio{target_ext}"
            if dst.stat().st_size >= min_bytes:
                dst.replace(studio_sf)
                print(f"[assets] Saved SoundFont -> {studio_sf} ({studio_sf.stat().st_size // (1024 * 1024)} MB)", flush=True)
                return studio_sf
            dst.unlink(missing_ok=True)
    return None


def clean_corrupt_archives_and_stream_vocals() -> int:
    bad_vs = Path("data_cache/raw/archives/VocalSet.zip")
    if bad_vs.exists() and not zipfile.is_zipfile(bad_vs):
        print(f"[assets] Removing corrupt partial archive: {bad_vs}", flush=True)
        bad_vs.unlink()

    out_dir = Path("data_cache/raw/normalized/real_vocals")
    if len(list(out_dir.glob("*.wav"))) >= 24:
        return len(list(out_dir.glob("*.wav")))
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    try:
        import soundfile as sf
        from datasets import Audio, load_dataset

        for repo in [
            "ccmusic-database/singing_voice",
            "lewtun/music_genres",
            "hf-internal-testing/librispeech_asr_dummy",
        ]:
            try:
                ds = load_dataset(repo, split="train", streaming=True)
                if "audio" in ds.column_names:
                    ds = ds.cast_column("audio", Audio(decode=False))
                for item in ds:
                    if saved >= 40:
                        break
                    aud = item.get("audio")
                    if not isinstance(aud, dict) or not aud.get("bytes"):
                        continue
                    arr, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
                    out_wav = out_dir / f"real_vocal_{saved:04d}.wav"
                    sf.write(out_wav, arr, int(sr))
                    saved += 1
                if saved >= 24:
                    break
            except Exception as exc:
                print(f"[assets][warn] Vocal stream skipped {repo}: {exc}", flush=True)
    except Exception as exc:
        print(f"[assets][warn] datasets/soundfile stream skipped: {exc}", flush=True)
    print(f"[assets] Real vocal reference clips available: {saved}", flush=True)
    return saved


def main() -> None:
    exe = setup_fluidsynth(Path("bin"))
    sf2 = setup_soundfont(Path("data_cache/soundfonts"))
    n_voc = clean_corrupt_archives_and_stream_vocals()
    print(json.dumps({"fluidsynth": str(exe), "soundfont": str(sf2), "vocal_clips": n_voc}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
