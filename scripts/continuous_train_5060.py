"""Continuous background RTX 5060 trainer: expands datasets in background + alternates VAE/FlowDiT + writes live telemetry."""

from __future__ import annotations

import json
import re
import subprocess
import sys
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


def _read_status(status_path: Path) -> dict:
    if status_path.exists():
        try:
            return json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def write_training_status(ckpt_dir: Path, active_stage: str, metrics_patch: dict | None = None) -> None:
    status_p = ckpt_dir / "training_status.json"
    cur = _read_status(status_p)
    vae_step = _latest_step(ckpt_dir / "vae")
    dit_step = _latest_step(ckpt_dir / "flow_dit")
    prod = ckpt_dir / "production"

    def _ckpt_info(name: str) -> dict:
        p = prod / name
        if not p.exists():
            return {"present": False, "mb": 0.0, "updated_at": 0}
        st = p.stat()
        return {"present": True, "mb": round(st.st_size / (1024 * 1024), 2), "updated_at": int(st.st_mtime)}

    models = cur.get("models", {})
    if metrics_patch:
        for k, v in metrics_patch.items():
            models.setdefault(k, {}).update(v)

    models.setdefault("composer_gpt", {}).update({
        "name": "ComposerGPT (26M Symbolic Transformer)",
        "paradigm": "SFT + Real-Melody Motif Distillation + GRPO RL",
        "checkpoint": _ckpt_info("composer_gpt.safetensors"),
    })
    models.setdefault("sing_timbre_net", {}).update({
        "name": "OmniSingTimbreNet (3.5M Spectral U-Net)",
        "paradigm": "Paired STFT Reconstruction + PatchGAN Adversarial",
        "checkpoint": _ckpt_info("sing_timbre_net.safetensors"),
    })
    models.setdefault("vocal_ddsp", {}).update({
        "name": "OmniVocalDDSP (Harmonic + Breath Synth)",
        "paradigm": "Differentiable Real-Waveform Multi-Res STFT + KL",
        "checkpoint": _ckpt_info("vocal_ddsp.safetensors"),
    })
    models.setdefault("snake_vae", {}).update({
        "name": "SnakeAudioVAE (MPD + MRD Hi-Fi Codec)",
        "paradigm": "44.1kHz Stereo Reconstruction + Adversarial GAN",
        "step": vae_step,
        "target_steps": 25000,
        "checkpoint": _ckpt_info("vae.safetensors"),
    })
    models.setdefault("flow_dit", {}).update({
        "name": "OmniSonicFlowDiT (196M Raw Waveform DiT)",
        "paradigm": "1-Rectified Flow Matching (Logit-Normal + CFG)",
        "step": dit_step,
        "target_steps": 80000,
        "checkpoint": _ckpt_info("flow_dit_ema.safetensors"),
    })

    payload = {
        "active_daemon": True,
        "active_stage": active_stage,
        "updated_at": int(time.time()),
        "models": models,
    }
    status_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(status_p)


def _run_and_parse_last_metric(cmd: list[str], pattern: str) -> str | None:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    matches = re.findall(pattern, out)
    return matches[-1] if matches else None


def main() -> None:
    cfg_path = "configs/rtx5060_180m.yaml"
    shards = "data_cache/shards"
    ckpt_dir = Path("checkpoints")
    target_vae = 25000
    target_dit = 80000

    while True:
        vae_step = _latest_step(ckpt_dir / "vae")
        dit_step = _latest_step(ckpt_dir / "flow_dit")
        if vae_step >= target_vae and dit_step >= target_dit:
            write_training_status(ckpt_dir, "completed (VAE=25k, DiT=80k)")
            print("[continuous-5060] Target steps reached (VAE=25k, DiT=80k). Training complete!", flush=True)
            break

        if vae_step < target_vae:
            next_vae = min(target_vae, vae_step + 400)
            write_training_status(ckpt_dir, f"Stage 1 SnakeAudioVAE GAN ({vae_step} -> {next_vae})")
            print(f"[continuous-5060] Stage 1 VAE: {vae_step} -> {next_vae}", flush=True)
            m = _run_and_parse_last_metric(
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
                    "0.65",
                    "--promote",
                ],
                r"rec=[0-9.]+ d=[0-9.]+",
            )
            write_training_status(ckpt_dir, "vae_done", {"snake_vae": {"last_metric": m or f"step {next_vae}"}})

        if dit_step < target_dit:
            next_dit = min(target_dit, dit_step + 400)
            write_training_status(ckpt_dir, f"Stage 2 OmniSonicFlowDiT 196M ({dit_step} -> {next_dit})")
            print(f"[continuous-5060] Stage 2 FlowDiT: {dit_step} -> {next_dit}", flush=True)
            m = _run_and_parse_last_metric(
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
                    "0.65",
                    "--promote",
                ],
                r"rf_mse=[0-9.]+",
            )
            write_training_status(ckpt_dir, "dit_done", {"flow_dit": {"last_metric": m or f"step {next_dit}"}})

        time.sleep(3)


if __name__ == "__main__":
    main()
