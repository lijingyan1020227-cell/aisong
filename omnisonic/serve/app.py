"""Public HTTPS FastAPI server for OmniSonic-1.2B (100% zero-pretrained inference)."""

from __future__ import annotations

import io
import os
import random
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from safetensors.torch import load_file as safetensors_load

from omnisonic.conditioners_utils.g2p_multilingual import MultilingualLyricTokenizer
from omnisonic.conditioners_utils.prompt_parser import parse_one_line_prompt
from omnisonic.conditioners_utils.taxonomy import (
    ID_TO_INSTRUMENT,
    ID_TO_SFX,
    ID_TO_VOCAL_STYLE,
    LANG_TO_ID,
)
from omnisonic.config import OmniSonicConfig
from omnisonic.models.conditioners import OmniSonicConditioner
from omnisonic.models.flow_dit import OmniSonicFlowDiT
from omnisonic.models.sampler import sample_rectified_flow, spec_to_condition_tensors
from omnisonic.models.vae import SnakeAudioVAE


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    lyrics: str | None = None
    language: str | None = None
    vocal_style: str | None = None
    instruments: list[str] | None = None
    sfx: list[str] | None = None
    duration: float = Field(default=45.0, ge=4.0, le=180.0)
    bpm: float | None = Field(default=None, ge=45.0, le=210.0)
    steps: int = Field(default=24, ge=2, le=64)
    cfg_scale: float = Field(default=5.0, ge=1.0, le=12.0)
    seed: int | None = None


def _stereo_tensor_to_wav_bytes(wav: torch.Tensor, sample_rate: int) -> bytes:
    """Writes [2, N] float tensor in [-1, 1] to 16-bit PCM stereo RIFF WAV using stdlib wave."""
    arr = wav.detach().cpu().float().clamp(-1.0, 1.0).numpy()  # [2, N]
    pcm = (arr.T * 32767.0).astype("<i2")  # [N, 2] little-endian int16
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class _ModelEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        default_cfg = "configs/rtx5060_180m.yaml" if Path("configs/rtx5060_180m.yaml").exists() else "configs/flagship_1_2b.yaml"
        default_ckpt = "/mnt/gcs/production" if Path("/mnt/gcs/production").exists() else "checkpoints/production"
        self.cfg_path = Path(os.environ.get("OMNISONIC_CONFIG", default_cfg))
        self.ckpt_dir = Path(os.environ.get("OMNISONIC_CKPT_DIR", default_ckpt))
        self.bucket_name = os.environ.get("OMNISONIC_BUCKET", "")
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.dtype = (
            torch.bfloat16
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        self.cfg = OmniSonicConfig.from_yaml(self.cfg_path)
        self.tokenizer = MultilingualLyricTokenizer(self.cfg.conditioner.vocab_size)
        self.vae: SnakeAudioVAE | None = None
        self.conditioner: OmniSonicConditioner | None = None
        self.dit: OmniSonicFlowDiT | None = None
        self.weights_loaded = False
        self._vae_mtime = 0
        self._dit_mtime = 0
        self.load_or_init()

    def _maybe_pull_from_gcs(self) -> None:
        if not self.bucket_name:
            return
        vae_local = self.ckpt_dir / "vae.safetensors"
        dit_local = self.ckpt_dir / "flow_dit_ema.safetensors"
        if vae_local.exists() and dit_local.exists():
            return
        try:
            from google.cloud import storage

            client = storage.Client()
            bucket = client.bucket(self.bucket_name)
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            for fname, local_p in (("vae.safetensors", vae_local), ("flow_dit_ema.safetensors", dit_local)):
                blob = bucket.blob(f"production/{fname}")
                if blob.exists():
                    blob.download_to_filename(str(local_p))
        except Exception as exc:
            print(f"[serve][warn] GCS checkpoint check failed: {exc}")

    def load_or_init(self) -> dict[str, Any]:
        with self._lock:
            self._maybe_pull_from_gcs()
            vae = SnakeAudioVAE(self.cfg.vae)
            cond = OmniSonicConditioner(self.cfg.conditioner, self.cfg.dit.hidden_size)
            dit = OmniSonicFlowDiT(self.cfg.dit, latent_dim=self.cfg.vae.latent_dim)

            vae_path = self.ckpt_dir / "vae.safetensors"
            dit_path = self.ckpt_dir / "flow_dit_ema.safetensors"

            loaded = False
            if vae_path.exists() and dit_path.exists():
                vae.load_state_dict(safetensors_load(str(vae_path)), strict=False)
                bundle_sd = safetensors_load(str(dit_path))
                cond_sd = {k[len("conditioner.") :]: v for k, v in bundle_sd.items() if k.startswith("conditioner.")}
                dit_sd = {k[len("dit.") :]: v for k, v in bundle_sd.items() if k.startswith("dit.")}
                if cond_sd and dit_sd:
                    cond.load_state_dict(cond_sd, strict=False)
                    dit.load_state_dict(dit_sd, strict=False)
                    loaded = True

            self.vae = vae.to(self.device).eval()
            self.conditioner = cond.to(device=self.device, dtype=self.dtype).eval()
            self.dit = dit.to(device=self.device, dtype=self.dtype).eval()
            self.weights_loaded = loaded
            self._vae_mtime = vae_path.stat().st_mtime_ns if vae_path.exists() else 0
            self._dit_mtime = dit_path.stat().st_mtime_ns if dit_path.exists() else 0
            return {"weights_loaded": loaded, "device": str(self.device)}

    def maybe_hot_reload(self) -> None:
        vae_path = self.ckpt_dir / "vae.safetensors"
        dit_path = self.ckpt_dir / "flow_dit_ema.safetensors"
        if not (vae_path.exists() and dit_path.exists()):
            return
        vm = vae_path.stat().st_mtime_ns
        dm = dit_path.stat().st_mtime_ns
        if vm != self._vae_mtime or dm != self._dit_mtime:
            self.load_or_init()


_ENGINE: _ModelEngine | None = None
_ENGINE_INIT_LOCK = threading.Lock()


def get_engine() -> _ModelEngine:
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_INIT_LOCK:
            if _ENGINE is None:
                _ENGINE = _ModelEngine()
    return _ENGINE


app = FastAPI(title="OmniSonic-1.2B Public Music API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, Any]:
    eng = get_engine()
    eng.maybe_hot_reload()
    est = eng.cfg.parameter_count_estimate()
    return {
        "status": "ready" if eng.weights_loaded else "waiting_for_trained_weights",
        "model": eng.cfg.model_name,
        "weights_loaded": eng.weights_loaded,
        "device": str(eng.device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "param_count_stage2_est": est["stage2_total_est"],
        "allow_untrained_smoke": os.environ.get("ALLOW_UNTRAINED_SMOKE", "0") == "1",
    }


@app.get("/v1/taxonomy")
def taxonomy() -> dict[str, Any]:
    return {
        "languages": list(LANG_TO_ID.keys()),
        "vocal_styles": [v for k, v in ID_TO_VOCAL_STYLE.items() if k > 0],
        "instruments": [v for k, v in ID_TO_INSTRUMENT.items() if k > 0],
        "sfx": [v for k, v in ID_TO_SFX.items() if k > 0],
    }


@app.post("/v1/reload")
def reload_weights() -> dict[str, Any]:
    eng = get_engine()
    return eng.load_or_init()


@app.post("/v1/generate")
def generate(req: GenerateRequest, smoke: bool = False) -> Response:
    eng = get_engine()
    eng.maybe_hot_reload()
    allow_smoke = smoke or os.environ.get("ALLOW_UNTRAINED_SMOKE", "0") == "1"
    if not eng.weights_loaded and not allow_smoke:
        raise HTTPException(
            status_code=503,
            detail=(
                "Trained weights not found yet in OMNISONIC_CKPT_DIR / GCS production/. "
                "Run GitHub Actions workflow 'train-gcp-fsdp.yml' first, or pass ?smoke=true for random-init test."
            ),
        )

    spec = parse_one_line_prompt(
        prompt=req.prompt,
        duration_sec=req.duration,
        explicit_lyrics=req.lyrics,
        explicit_lang=req.language,
        explicit_inst=req.instruments,
        explicit_sfx=req.sfx,
        explicit_vocal=req.vocal_style,
        explicit_bpm=req.bpm,
    )
    seed = req.seed if req.seed is not None else random.randint(1, 2**31 - 1)
    num_frames = eng.cfg.duration_to_frames(spec.duration_sec)
    cond_inputs = spec_to_condition_tensors(
        spec=spec,
        num_frames=num_frames,
        frame_rate=eng.cfg.frame_rate,
        num_instruments=eng.cfg.conditioner.num_instruments,
        num_sfx=eng.cfg.conditioner.num_sfx,
        tokenizer=eng.tokenizer,
        device=eng.device,
        free_text_max_bytes=eng.cfg.conditioner.free_text_max_bytes,
    )

    with eng._lock:
        assert eng.vae is not None and eng.conditioner is not None and eng.dit is not None
        wav = sample_rectified_flow(
            vae=eng.vae,
            conditioner=eng.conditioner,
            dit=eng.dit,
            cond_inputs=cond_inputs,
            num_frames=num_frames,
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            sway_coef=eng.cfg.dit.default_sway_coef,
            seed=seed,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    wav_bytes = _stereo_tensor_to_wav_bytes(wav[0], eng.cfg.vae.sample_rate)
    headers = {
        "Content-Disposition": 'attachment; filename="omnisonic.wav"',
        "X-OmniSonic-Weights": "trained" if eng.weights_loaded else "untrained-random-init",
        "X-OmniSonic-Parsed-Lang": spec.language,
        "X-OmniSonic-Parsed-Vocal": spec.vocal_style,
        "X-OmniSonic-Parsed-Inst": ",".join(spec.instruments),
        "X-OmniSonic-Parsed-SFX": ",".join(e.sfx_name for e in spec.sfx_events),
        "X-OmniSonic-Seed": str(seed),
        "X-OmniSonic-Duration": f"{spec.duration_sec:.2f}",
    }
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
