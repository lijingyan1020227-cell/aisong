"""Unified Vertex AI / GCP orchestrator: harvest -> preprocess -> train_vae -> train_dit -> promote."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import torch


def _run(cmd: list[str]) -> None:
    print(f"[gcp-orchestrator] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniSonic GCP End-to-End Pipeline Orchestrator")
    parser.add_argument(
        "--stage",
        choices=["all", "harvest", "train_vae", "train_dit", "promote"],
        default="all",
    )
    parser.add_argument("--config", default="configs/flagship_1_2b.yaml")
    parser.add_argument("--gcs-bucket", default=os.environ.get("OMNISONIC_BUCKET", ""))
    parser.add_argument("--work-dir", default="/tmp/omnisonic_work")
    parser.add_argument("--vae-steps", type=int, default=120000)
    parser.add_argument("--dit-steps", type=int, default=300000)
    parser.add_argument("--use-demucs", action="store_true")
    parser.add_argument("--use-whisper", action="store_true")
    parser.add_argument("--synthetic-debug", action="store_true")
    args = parser.parse_args()

    n_gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    raw_dir = f"{args.work_dir}/raw"
    shard_dir = f"{args.work_dir}/shards"
    ckpt_dir = f"{args.work_dir}/checkpoints"

    if args.stage in ("all", "harvest"):
        _run(
            [
                sys.executable,
                "-m",
                "omnisonic.data.harvest",
                "--output-dir",
                raw_dir,
                "--domains",
                "sfx,vocals,songs",
                "--gcs-bucket",
                args.gcs_bucket,
            ]
        )
        prep_cmd = [
            sys.executable,
            "-m",
            "omnisonic.data.preprocess",
            "--input-dir",
            f"{raw_dir}/normalized",
            "--output-dir",
            shard_dir,
            "--gcs-bucket",
            args.gcs_bucket,
        ]
        if args.use_demucs:
            prep_cmd.append("--use-demucs")
        if args.use_whisper:
            prep_cmd.append("--use-whisper")
        _run(prep_cmd)

    if args.stage in ("all", "train_vae"):
        vae_cmd = [
            "torchrun",
            "--standalone",
            f"--nproc_per_node={n_gpus}",
            "-m",
            "omnisonic.train.train_vae",
            "--config",
            args.config,
            "--shards",
            shard_dir,
            "--ckpt-dir",
            ckpt_dir,
            "--gcs-bucket",
            args.gcs_bucket,
            "--max-steps",
            str(args.vae_steps),
            "--promote",
        ]
        if args.synthetic_debug:
            vae_cmd.append("--synthetic-debug")
        _run(vae_cmd)

    if args.stage in ("all", "train_dit"):
        dit_cmd = [
            "torchrun",
            "--standalone",
            f"--nproc_per_node={n_gpus}",
            "-m",
            "omnisonic.train.train_flow_dit",
            "--config",
            args.config,
            "--shards",
            shard_dir,
            "--ckpt-dir",
            ckpt_dir,
            "--gcs-bucket",
            args.gcs_bucket,
            "--max-steps",
            str(args.dit_steps),
            "--promote",
        ]
        if args.synthetic_debug:
            dit_cmd.append("--synthetic-debug")
        _run(dit_cmd)

    if args.stage == "promote":
        from pathlib import Path
        from omnisonic.train.dist_utils import CheckpointManager

        CheckpointManager(Path(ckpt_dir), "vae", args.gcs_bucket).promote_latest("vae.safetensors")
        CheckpointManager(Path(ckpt_dir), "flow_dit", args.gcs_bucket).promote_latest("flow_dit_ema.safetensors")


if __name__ == "__main__":
    main()
