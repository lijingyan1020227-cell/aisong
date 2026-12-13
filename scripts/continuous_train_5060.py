"""Continuous background RTX 5060 trainer: expands datasets in background + alternates VAE/FlowDiT blocks."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


def _latest_step(stage_dir: Path) -> int:
    latest = stage_dir / "latest.json"
    if not latest.exists():
        return 0
    try:
        return int(json.loads(latest.read_text(encoding="utf-8")).get("step", 0))
    except Exception:
        return 0


def _maybe_expand_corpus() -> None:
    raw_norm = Path("data_cache/raw/normalized")
    voc_dir = raw_norm / "vocals"
    songs_dir = raw_norm / "songs"
    if len(list(voc_dir.glob("vocalset_*.wav"))) > 0 and len(list(songs_dir.glob("fma_*.mp3"))) > 0:
        return

    print("[continuous-5060] Background thread expanding open corpus (VocalSet + FMA-small)...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "omnisonic.data.harvest",
            "--output-dir",
            "data_cache/raw",
            "--domains",
            "sfx,vocals,songs",
        ],
        check=False,
    )
    staging_dir = Path("data_cache/shards_staging")
    staging_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "omnisonic.data.preprocess",
            "--input-dir",
            "data_cache/raw/normalized",
            "--output-dir",
            str(staging_dir),
        ],
        check=False,
    )
    shards_dir = Path("data_cache/shards")
    shards_dir.mkdir(parents=True, exist_ok=True)
    for idx, tar_file in enumerate(sorted(staging_dir.glob("*.tar"))):
        dst = shards_dir / f"exp_shard_{idx:06d}.tar"
        if not dst.exists():
            shutil.move(str(tar_file), str(dst))
    print("[continuous-5060] Background corpus expansion shards ready!", flush=True)


def main() -> None:
    cfg_path = "configs/rtx5060_180m.yaml"
    shards = "data_cache/shards"
    ckpt_dir = Path("checkpoints")
    target_vae = 25000
    target_dit = 80000

    threading.Thread(target=_maybe_expand_corpus, daemon=True).start()

    while True:
        vae_step = _latest_step(ckpt_dir / "vae")
        dit_step = _latest_step(ckpt_dir / "flow_dit")
        if vae_step >= target_vae and dit_step >= target_dit:
            print("[continuous-5060] Target steps reached (VAE=25k, DiT=80k). Training complete!", flush=True)
            break

        if vae_step < target_vae:
            next_vae = min(target_vae, vae_step + 1000)
            print(f"[continuous-5060] Stage 1 VAE: {vae_step} -> {next_vae}", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "omnisonic.train.train_vae",
                    "--config",
                    cfg_path,
                    "--shards",
                    shards,
                    "--ckpt-dir",
                    str(ckpt_dir),
                    "--max-steps",
                    str(next_vae),
                    "--vram-fraction",
                    "0.72",
                    "--promote",
                ],
                check=False,
            )

        if dit_step < target_dit:
            next_dit = min(target_dit, dit_step + 2000)
            print(f"[continuous-5060] Stage 2 FlowDiT: {dit_step} -> {next_dit}", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "omnisonic.train.train_flow_dit",
                    "--config",
                    cfg_path,
                    "--shards",
                    shards,
                    "--ckpt-dir",
                    str(ckpt_dir),
                    "--max-steps",
                    str(next_dit),
                    "--vram-fraction",
                    "0.72",
                    "--promote",
                ],
                check=False,
            )

        time.sleep(2)


if __name__ == "__main__":
    main()
