"""Public HTTPS FastAPI server for OmniSonic-1.2B (100% zero-pretrained inference)."""

from __future__ import annotations

import io
import json
import os
import random
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from safetensors.torch import load_file as safetensors_load

from omnisonic.conditioners_utils.g2p_multilingual import MultilingualLyricTokenizer
from omnisonic.conditioners_utils.lyric_writer import generate_song_title_and_lyrics
from omnisonic.conditioners_utils.prompt_parser import parse_one_line_prompt
from omnisonic.conditioners_utils.taxonomy import (
    ID_TO_INSTRUMENT,
    ID_TO_SFX,
    ID_TO_VOCAL_STYLE,
    LANG_TO_ID,
)
from omnisonic.config import OmniSonicConfig
from omnisonic.models.composer_gpt import ComposerGPT
from omnisonic.models.conditioners import OmniSonicConditioner
from omnisonic.models.flow_dit import OmniSonicFlowDiT
from omnisonic.models.sampler import sample_rectified_flow, spec_to_condition_tensors
from omnisonic.models.vae import SnakeAudioVAE
from omnisonic.studio.mastering import render_full_studio_song, render_isolated_studio_stem
from omnisonic.studio.sf2_renderer import find_fluidsynth_and_soundfont
from omnisonic.studio.vocal_engine import OmniVocalDDSP


class WriteLyricsRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    language: str | None = None
    instrumental: bool = False


class StudioCreateRequest(BaseModel):
    ui_mode: str = Field(default="simple", pattern="^(simple|custom)$")
    prompt: str = Field(default="", max_length=2000)
    title: str | None = None
    style_tags: str | None = None
    lyrics: str | None = None
    instrumental: bool = False
    language: str | None = None
    vocal_style: str | None = None
    instruments: list[str] | None = None
    sfx: list[str] | None = None
    duration: float = Field(default=36.0, ge=8.0, le=180.0)
    bpm: float | None = Field(default=None, ge=45.0, le=210.0)
    count: int = Field(default=2, ge=1, le=2)
    engine_mode: str = Field(default="studio", pattern="^(studio|raw_dit)$")
    seed: int | None = None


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
    mode: str = Field(default="studio", pattern="^(studio|raw_dit)$")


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
        self.composer: ComposerGPT | None = None
        self.vocal_ddsp: OmniVocalDDSP | None = None
        self.weights_loaded = False
        self.raw_dit_loaded = False
        self.composer_loaded = False
        self.vocal_ddsp_loaded = False
        self.sing_timbre_loaded = False
        self.sf2_loaded = False
        self._vae_mtime = 0
        self._dit_mtime = 0
        self._comp_mtime = 0
        self._voc_mtime = 0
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
            self.raw_dit_loaded = loaded

            composer = ComposerGPT()
            vocal_ddsp = OmniVocalDDSP()
            comp_path = self.ckpt_dir / "composer_gpt.safetensors"
            voc_path = self.ckpt_dir / "vocal_ddsp.safetensors"
            comp_ok = False
            voc_ok = False
            if comp_path.exists():
                composer.load_state_dict(safetensors_load(str(comp_path)), strict=False)
                comp_ok = True
            if voc_path.exists():
                vocal_ddsp.load_state_dict(safetensors_load(str(voc_path)), strict=False)
                voc_ok = True

            # Keep ComposerGPT on CPU (~2s step-by-step KV decode, zero WDDM sync overhead & frees GPU for training)
            self.composer = composer.to("cpu").eval()
            self.vocal_ddsp = vocal_ddsp.to(self.device).eval()
            self.composer_loaded = comp_ok
            self.vocal_ddsp_loaded = voc_ok
            self.sing_timbre_loaded = (self.ckpt_dir / "sing_timbre_net.safetensors").exists()
            fs_exe, sf_path = find_fluidsynth_and_soundfont()
            self.sf2_loaded = (fs_exe is not None) and (sf_path is not None)

            self.weights_loaded = loaded or (comp_ok and voc_ok)
            self._vae_mtime = vae_path.stat().st_mtime_ns if vae_path.exists() else 0
            self._dit_mtime = dit_path.stat().st_mtime_ns if dit_path.exists() else 0
            self._comp_mtime = comp_path.stat().st_mtime_ns if comp_path.exists() else 0
            self._voc_mtime = voc_path.stat().st_mtime_ns if voc_path.exists() else 0
            return {
                "weights_loaded": self.weights_loaded,
                "composer_loaded": comp_ok,
                "vocal_ddsp_loaded": voc_ok,
                "sing_timbre_loaded": self.sing_timbre_loaded,
                "sf2_loaded": self.sf2_loaded,
                "raw_dit_loaded": loaded,
                "device": str(self.device),
            }

    def maybe_hot_reload(self) -> None:
        vae_path = self.ckpt_dir / "vae.safetensors"
        dit_path = self.ckpt_dir / "flow_dit_ema.safetensors"
        comp_path = self.ckpt_dir / "composer_gpt.safetensors"
        voc_path = self.ckpt_dir / "vocal_ddsp.safetensors"
        vm = vae_path.stat().st_mtime_ns if vae_path.exists() else 0
        dm = dit_path.stat().st_mtime_ns if dit_path.exists() else 0
        cm = comp_path.stat().st_mtime_ns if comp_path.exists() else 0
        vom = voc_path.stat().st_mtime_ns if voc_path.exists() else 0
        if vm != self._vae_mtime or dm != self._dit_mtime or cm != self._comp_mtime or vom != self._voc_mtime:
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


app = FastAPI(title="OmniSonic Studio v2 Public Music API", version="0.2.0")

_STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"
_OUTPUTS_DIR = Path("outputs")


@app.get("/", response_class=HTMLResponse)
def web_studio_ui() -> HTMLResponse:
    if not _STATIC_HTML.exists():
        raise HTTPException(status_code=404, detail="Web Studio UI missing")
    return HTMLResponse(content=_STATIC_HTML.read_text(encoding="utf-8"))


@app.get("/v1/history")
def list_history() -> list[dict[str, Any]]:
    if not _OUTPUTS_DIR.exists():
        return []
    items: list[dict[str, Any]] = []
    for jp in sorted(_OUTPUTS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]:
        try:
            meta = json.loads(jp.read_text(encoding="utf-8"))
            if (_OUTPUTS_DIR / meta.get("filename", "")).exists():
                meta.setdefault("title", meta.get("prompt", "OmniSonic Track")[:24])
                meta.setdefault("style_tags", ", ".join(meta.get("instruments", [])))
                meta.setdefault("lyrics", "")
                meta.setdefault("lyric_timeline", [])
                meta.setdefault("liked", False)
                meta.setdefault("cover_hue", (int(meta.get("seed", 100)) % 360))
                items.append(meta)
        except Exception:
            continue
    return items


@app.post("/v1/write_lyrics")
def write_lyrics(req: WriteLyricsRequest) -> dict[str, str]:
    return generate_song_title_and_lyrics(
        prompt=req.prompt,
        language=req.language,
        instrumental=req.instrumental,
    )


@app.post("/v1/songs/{filename}/like")
def toggle_like(filename: str) -> dict[str, Any]:
    if Path(filename).name != filename or not filename.endswith(".wav"):
        raise HTTPException(status_code=400, detail="Invalid filename")
    jp = (_OUTPUTS_DIR / filename).with_suffix(".json")
    if not jp.exists():
        raise HTTPException(status_code=404, detail="Track metadata not found")
    meta = json.loads(jp.read_text(encoding="utf-8"))
    meta["liked"] = not bool(meta.get("liked", False))
    jp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"filename": filename, "liked": meta["liked"]}


@app.delete("/v1/songs/{filename}")
def delete_song(filename: str) -> dict[str, str]:
    if Path(filename).name != filename or not filename.endswith(".wav"):
        raise HTTPException(status_code=400, detail="Invalid filename")
    wav_p = _OUTPUTS_DIR / filename
    json_p = wav_p.with_suffix(".json")
    if wav_p.exists():
        wav_p.unlink()
    if json_p.exists():
        json_p.unlink()
    return {"deleted": filename}


@app.get("/v1/stems/{filename}/{stem_type}")
def download_stem(filename: str, stem_type: str) -> Response:
    if stem_type not in ("vocals", "instrumental", "drums", "sfx"):
        raise HTTPException(status_code=400, detail="Invalid stem type (vocals|instrumental|drums|sfx)")
    if Path(filename).name != filename or not filename.endswith(".wav"):
        raise HTTPException(status_code=400, detail="Invalid filename")
    jp = (_OUTPUTS_DIR / filename).with_suffix(".json")
    if not jp.exists():
        raise HTTPException(status_code=404, detail="Track metadata not found")

    meta = json.loads(jp.read_text(encoding="utf-8"))
    eng = get_engine()
    eng.maybe_hot_reload()
    spec = parse_one_line_prompt(
        prompt=meta.get("combined_prompt") or meta.get("prompt") or "music",
        duration_sec=float(meta.get("duration", 36.0)),
        explicit_lyrics=meta.get("lyrics"),
        explicit_lang=meta.get("language"),
        explicit_inst=meta.get("instruments") or None,
        explicit_sfx=meta.get("sfx") or None,
        explicit_vocal=meta.get("vocal_style"),
        explicit_bpm=meta.get("bpm"),
    )
    with eng._lock:
        assert eng.composer is not None and eng.vocal_ddsp is not None
        wav_stereo = render_isolated_studio_stem(
            spec=spec,
            composer=eng.composer,
            vocal_model=eng.vocal_ddsp,
            stem_type=stem_type,
            sr=eng.cfg.vae.sample_rate,
            seed=int(meta.get("seed", 42)),
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    wav_bytes = _stereo_tensor_to_wav_bytes(wav_stereo, eng.cfg.vae.sample_rate)
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{stem_type}_{filename}"'},
    )


@app.get("/v1/outputs/{filename}")
def download_output(filename: str) -> FileResponse:
    if Path(filename).name != filename or not filename.endswith(".wav"):
        raise HTTPException(status_code=400, detail="Invalid audio filename")
    fpath = _OUTPUTS_DIR / filename
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Track not found")
    return FileResponse(path=fpath, media_type="audio/wav", filename=filename)


@app.get("/health")
def health() -> dict[str, Any]:
    eng = get_engine()
    eng.maybe_hot_reload()
    est = eng.cfg.parameter_count_estimate()
    return {
        "status": "ready" if eng.weights_loaded else "waiting_for_trained_weights",
        "engine": "OmniSonic-Studio-v2 (ComposerGPT + Lossless-SF2 + OmniVocalDDSP)",
        "model": eng.cfg.model_name,
        "weights_loaded": eng.weights_loaded,
        "composer_loaded": eng.composer_loaded,
        "vocal_ddsp_loaded": eng.vocal_ddsp_loaded,
        "sing_timbre_loaded": eng.sing_timbre_loaded,
        "sf2_loaded": eng.sf2_loaded,
        "raw_dit_loaded": eng.raw_dit_loaded,
        "device": str(eng.device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "param_count_stage2_est": est["stage2_total_est"],
        "allow_untrained_smoke": os.environ.get("ALLOW_UNTRAINED_SMOKE", "0") == "1",
    }


@app.get("/v1/training/status")
def training_status() -> dict[str, Any]:
    eng = get_engine()
    status_p = eng.ckpt_dir.parent / "training_status.json"
    if not status_p.exists():
        status_p = Path("checkpoints/training_status.json")
    data: dict[str, Any] = {
        "active_daemon": False,
        "active_stage": "ready",
        "updated_at": int(time.time()),
        "models": {},
    }
    if status_p.exists():
        try:
            data = json.loads(status_p.read_text(encoding="utf-8"))
        except Exception:
            pass

    def _ckpt_meta(fname: str) -> dict[str, Any]:
        p = eng.ckpt_dir / fname
        if not p.exists():
            return {"present": False, "mb": 0.0, "updated_at": 0}
        st = p.stat()
        return {"present": True, "mb": round(st.st_size / (1024 * 1024), 2), "updated_at": int(st.st_mtime)}

    models = data.setdefault("models", {})
    models.setdefault("composer_gpt", {}).update({"name": "ComposerGPT (26M Symbolic Transformer)", "paradigm": "SFT + Real-Melody Distillation + GRPO RL", "checkpoint": _ckpt_meta("composer_gpt.safetensors")})
    models.setdefault("sing_timbre_net", {}).update({"name": "OmniSingTimbreNet (3.5M Spectral GAN)", "paradigm": "Paired STFT + PatchGAN Adversarial", "checkpoint": _ckpt_meta("sing_timbre_net.safetensors")})
    models.setdefault("vocal_ddsp", {}).update({"name": "OmniVocalDDSP (Harmonic + Breath Synth)", "paradigm": "Real-Waveform Multi-Res STFT + KL", "checkpoint": _ckpt_meta("vocal_ddsp.safetensors")})
    models.setdefault("snake_vae", {}).update({"name": "SnakeAudioVAE (MPD + MRD Hi-Fi Codec)", "paradigm": "44.1kHz Stereo + Adversarial GAN", "checkpoint": _ckpt_meta("vae.safetensors")})
    models.setdefault("flow_dit", {}).update({"name": "OmniSonicFlowDiT (196M Raw Waveform DiT)", "paradigm": "1-Rectified Flow Matching (CFG)", "checkpoint": _ckpt_meta("flow_dit_ema.safetensors")})
    data["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return data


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


@app.post("/v1/studio/create")
def studio_create(req: StudioCreateRequest, smoke: bool = False) -> dict[str, Any]:
    eng = get_engine()
    eng.maybe_hot_reload()
    allow_smoke = smoke or os.environ.get("ALLOW_UNTRAINED_SMOKE", "0") == "1"
    if not eng.weights_loaded and not allow_smoke:
        raise HTTPException(status_code=503, detail="Model weights not loaded yet.")

    base_prompt = (req.prompt or "").strip() or (req.style_tags or "").strip() or "日系燃系搖滾女聲"
    auto_meta = generate_song_title_and_lyrics(
        prompt=f"{base_prompt} {req.style_tags or ''}",
        language=req.language,
        instrumental=req.instrumental,
        seed=req.seed,
    )
    title_base = (req.title or "").strip() or auto_meta["title"]
    req_lyrics_clean = (req.lyrics or "").strip()
    is_custom_lyrics = (req.ui_mode == "custom") and bool(req_lyrics_clean) and not req.instrumental
    lyrics = req_lyrics_clean
    if req.ui_mode == "simple" or (not lyrics and not req.instrumental):
        lyrics = auto_meta["lyrics"]
    if req.instrumental:
        lyrics = auto_meta["lyrics"]

    combined_prompt = f"{base_prompt} {req.style_tags or ''}".strip()
    spec = parse_one_line_prompt(
        prompt=combined_prompt,
        duration_sec=req.duration,
        explicit_lyrics=lyrics,
        explicit_lang="instrumental" if req.instrumental else req.language,
        explicit_inst=req.instruments,
        explicit_sfx=req.sfx,
        explicit_vocal=req.vocal_style,
        explicit_bpm=req.bpm,
        explicit_lyrics_is_custom=is_custom_lyrics,
    )

    studio_ready = eng.composer_loaded and eng.vocal_ddsp_loaded
    use_studio = (req.engine_mode == "studio") and (studio_ready or allow_smoke)
    base_seed = req.seed if req.seed is not None else random.randint(1000, 2**31 - 1)

    tracks_out: list[dict[str, Any]] = []
    _OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for take_idx in range(req.count):
        take_seed = base_seed + take_idx * 7919
        take_label = f" (Take {'AB'[take_idx]})" if req.count > 1 else ""
        take_title = f"{title_base}{take_label}"

        if use_studio:
            with eng._lock:
                assert eng.composer is not None and eng.vocal_ddsp is not None
                wav_stereo, studio_meta = render_full_studio_song(
                    spec=spec,
                    composer=eng.composer,
                    vocal_model=eng.vocal_ddsp,
                    sr=eng.cfg.vae.sample_rate,
                    seed=take_seed,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            wav_bytes = _stereo_tensor_to_wav_bytes(wav_stereo, eng.cfg.vae.sample_rate)
            lyric_timeline = studio_meta.get("lyric_timeline", [])
            resolved_lyrics_take = studio_meta.get("resolved_lyrics") or lyrics
            engine_tag = "studio-v2.5"
        else:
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
                    steps=16,
                    cfg_scale=5.0,
                    sway_coef=eng.cfg.dit.default_sway_coef,
                    seed=take_seed,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            wav_bytes = _stereo_tensor_to_wav_bytes(wav[0], eng.cfg.vae.sample_rate)
            lyric_timeline = []
            resolved_lyrics_take = lyrics
            engine_tag = "raw-dit-v3"

        fname = f"suno_{int(time.time())}_{take_idx}_{take_seed % 10000:04d}.wav"
        (_OUTPUTS_DIR / fname).write_bytes(wav_bytes)
        meta_obj = {
            "id": fname,
            "filename": fname,
            "title": take_title,
            "prompt": base_prompt,
            "combined_prompt": combined_prompt,
            "style_tags": (req.style_tags or "").strip() or auto_meta["style_tags"],
            "lyrics": resolved_lyrics_take,
            "lyric_timeline": lyric_timeline,
            "language": spec.language,
            "vocal_style": spec.vocal_style,
            "instruments": spec.instruments,
            "sfx": [e.sfx_name for e in spec.sfx_events],
            "duration": round(spec.duration_sec, 2),
            "bpm": spec.bpm,
            "seed": take_seed,
            "engine": engine_tag,
            "liked": False,
            "cover_hue": take_seed % 360,
            "created_at": time.time() + (0.01 * take_idx),
        }
        (_OUTPUTS_DIR / fname).with_suffix(".json").write_text(
            json.dumps(meta_obj, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tracks_out.append(meta_obj)

    return {"tracks": tracks_out}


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

    seed = req.seed if req.seed is not None else random.randint(1, 2**31 - 1)
    auto_meta = generate_song_title_and_lyrics(
        prompt=req.prompt,
        language=req.language,
        instrumental=(req.language == "instrumental"),
        seed=seed,
    )
    resolved_lyrics = (req.lyrics or "").strip() or auto_meta["lyrics"]
    spec = parse_one_line_prompt(
        prompt=req.prompt,
        duration_sec=req.duration,
        explicit_lyrics=resolved_lyrics,
        explicit_lang=req.language,
        explicit_inst=req.instruments,
        explicit_sfx=req.sfx,
        explicit_vocal=req.vocal_style,
        explicit_bpm=req.bpm,
        explicit_lyrics_is_custom=bool((req.lyrics or "").strip()),
    )
    studio_ready = eng.composer_loaded and eng.vocal_ddsp_loaded
    use_studio = (req.mode == "studio") and (studio_ready or allow_smoke)

    studio_meta_out: dict[str, Any] = {}
    if use_studio:
        with eng._lock:
            assert eng.composer is not None and eng.vocal_ddsp is not None
            wav_stereo, studio_meta_out = render_full_studio_song(
                spec=spec,
                composer=eng.composer,
                vocal_model=eng.vocal_ddsp,
                sr=eng.cfg.vae.sample_rate,
                seed=seed,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        wav_bytes = _stereo_tensor_to_wav_bytes(wav_stereo, eng.cfg.vae.sample_rate)
        weights_tag = "trained-studio-v2" if studio_ready else "untrained-random-init"
        engine_tag = "studio-v2.5"
    else:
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
        weights_tag = "trained" if eng.raw_dit_loaded else "untrained-random-init"
        engine_tag = "raw-dit"

    out_filename = "omnisonic.wav"
    if not allow_smoke:
        _OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        out_filename = f"song_{int(time.time())}_{seed % 10000:04d}.wav"
        (_OUTPUTS_DIR / out_filename).write_bytes(wav_bytes)
        meta_obj = {
            "id": out_filename,
            "filename": out_filename,
            "title": auto_meta["title"],
            "prompt": req.prompt,
            "combined_prompt": req.prompt,
            "style_tags": auto_meta.get("style_tags") or f"{spec.language}, {spec.vocal_style}, {', '.join(spec.instruments)}",
            "lyrics": studio_meta_out.get("resolved_lyrics") or spec.lyrics,
            "lyric_timeline": studio_meta_out.get("lyric_timeline", []),
            "language": spec.language,
            "vocal_style": spec.vocal_style,
            "instruments": spec.instruments,
            "sfx": [e.sfx_name for e in spec.sfx_events],
            "duration": round(spec.duration_sec, 2),
            "bpm": spec.bpm,
            "seed": seed,
            "engine": engine_tag,
            "liked": False,
            "cover_hue": seed % 360,
            "created_at": time.time(),
        }
        (_OUTPUTS_DIR / out_filename).with_suffix(".json").write_text(
            json.dumps(meta_obj, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    headers = {
        "Content-Disposition": f'attachment; filename="{out_filename}"',
        "X-OmniSonic-Filename": out_filename,
        "X-OmniSonic-Engine": engine_tag,
        "X-OmniSonic-Weights": weights_tag,
        "X-OmniSonic-Parsed-Lang": spec.language,
        "X-OmniSonic-Parsed-Vocal": spec.vocal_style,
        "X-OmniSonic-Parsed-Inst": ",".join(spec.instruments),
        "X-OmniSonic-Parsed-SFX": ",".join(e.sfx_name for e in spec.sfx_events),
        "X-OmniSonic-Seed": str(seed),
        "X-OmniSonic-Duration": f"{spec.duration_sec:.2f}",
    }
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
