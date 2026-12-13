"""Rectified Flow ODE sampler with Sway time schedule and Adaptive Projected Guidance (APG)."""

from __future__ import annotations

import torch

from omnisonic.conditioners_utils.g2p_multilingual import MultilingualLyricTokenizer
from omnisonic.conditioners_utils.prompt_parser import ParsedSongSpec
from omnisonic.models.conditioners import OmniSonicConditioner
from omnisonic.models.flow_dit import OmniSonicFlowDiT
from omnisonic.models.vae import SnakeAudioVAE


def apg_guidance(
    v_cond: torch.Tensor,
    v_uncond: torch.Tensor,
    cfg_scale: float,
    eta: float = 0.0,
    norm_threshold: float = 15.0,
) -> torch.Tensor:
    """Adaptive Projected Guidance (prevents high-CFG audio clipping & metallic distortion)."""
    if cfg_scale <= 1.0:
        return v_cond
    diff = v_cond - v_uncond
    if norm_threshold > 0.0:
        diff_norm = torch.norm(diff, dim=(1, 2), keepdim=True).clamp(min=1e-6)
        scale_factor = torch.minimum(torch.ones_like(diff_norm), norm_threshold / diff_norm)
        diff = diff * scale_factor

    v_norm = torch.norm(v_cond, dim=(1, 2), keepdim=True).clamp(min=1e-6)
    v_unit = v_cond / v_norm
    diff_parallel = (diff * v_unit).sum(dim=(1, 2), keepdim=True) * v_unit
    diff_ortho = diff - diff_parallel
    return v_cond + (cfg_scale - 1.0) * (diff_ortho + eta * diff_parallel)


def sway_schedule(steps: int, sway_coef: float = 1.5, device: torch.device | None = None) -> torch.Tensor:
    u = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32)
    if abs(sway_coef - 1.0) < 1e-4:
        return u
    return (sway_coef * u) / (1.0 + (sway_coef - 1.0) * u)


def spec_to_condition_tensors(
    spec: ParsedSongSpec,
    num_frames: int,
    frame_rate: float,
    num_instruments: int,
    num_sfx: int,
    tokenizer: MultilingualLyricTokenizer,
    device: torch.device,
    free_text_max_bytes: int = 128,
) -> dict[str, torch.Tensor]:
    tokens, masks = tokenizer.batch_encode([spec.lyrics], languages=[spec.language])
    token_ids = torch.tensor(tokens, dtype=torch.long, device=device)
    token_mask = torch.tensor(masks, dtype=torch.bool, device=device)
    lang_ids = torch.tensor([spec.language_id], dtype=torch.long, device=device)

    inst_mh = torch.zeros(1, num_frames, num_instruments, dtype=torch.float32, device=device)
    for iid in spec.instrument_ids:
        if 0 < iid < num_instruments:
            inst_mh[0, :, iid] = 1.0

    sfx_env = torch.zeros(1, num_frames, num_sfx, dtype=torch.float32, device=device)
    sfx_pan = torch.zeros(1, num_frames, 2, dtype=torch.float32, device=device)
    for ev in spec.sfx_events:
        if 0 < ev.sfx_id < num_sfx:
            f0 = max(0, min(num_frames - 1, int(ev.start_sec * frame_rate)))
            f1 = max(f0 + 1, min(num_frames, int(ev.end_sec * frame_rate)))
            span = f1 - f0
            # Smooth raised-cosine envelope so SFX enters & exits naturally
            win = torch.hann_window(max(2, span), device=device)[:span] * ev.gain
            if span <= 2:
                win = torch.full((span,), ev.gain, device=device)
            sfx_env[0, f0:f1, ev.sfx_id] = torch.maximum(sfx_env[0, f0:f1, ev.sfx_id], win)
            # Equal-power stereo panning
            angle = (ev.pan + 1.0) * 0.25 * 3.14159265
            l_gain = float(torch.cos(torch.tensor(angle)))
            r_gain = float(torch.sin(torch.tensor(angle)))
            sfx_pan[0, f0:f1, 0] += l_gain * win
            sfx_pan[0, f0:f1, 1] += r_gain * win

    vocal_ids = torch.full((1, num_frames), spec.vocal_style_id, dtype=torch.long, device=device)

    raw_bytes = list(spec.raw_prompt.encode("utf-8")[:free_text_max_bytes])
    b_padded = [b + 1 for b in raw_bytes] + [0] * (free_text_max_bytes - len(raw_bytes))
    prompt_bytes = torch.tensor([b_padded], dtype=torch.long, device=device)

    return {
        "token_ids": token_ids,
        "token_mask": token_mask,
        "lang_ids": lang_ids,
        "instrument_multihot": inst_mh,
        "sfx_envelope": sfx_env,
        "sfx_pan": sfx_pan,
        "vocal_style_ids": vocal_ids,
        "prompt_bytes": prompt_bytes,
        "duration_sec": torch.tensor([spec.duration_sec], dtype=torch.float32, device=device),
        "bpm": torch.tensor([spec.bpm], dtype=torch.float32, device=device),
    }


@torch.no_grad()
def sample_rectified_flow(
    vae: SnakeAudioVAE,
    conditioner: OmniSonicConditioner,
    dit: OmniSonicFlowDiT,
    cond_inputs: dict[str, torch.Tensor],
    num_frames: int,
    steps: int = 24,
    cfg_scale: float = 5.0,
    sway_coef: float = 1.5,
    solver: str = "midpoint",
    seed: int | None = None,
) -> torch.Tensor:
    device = cond_inputs["token_ids"].device
    dtype = next(dit.parameters()).dtype

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(int(seed))

    z = torch.randn(1, dit.latent_dim, num_frames, generator=gen, device=device, dtype=dtype)

    # Compute conditional and unconditional embeddings once
    text_seq, text_mask, frame_cond, global_cond = conditioner(
        token_ids=cond_inputs["token_ids"],
        token_mask=cond_inputs["token_mask"],
        lang_ids=cond_inputs["lang_ids"],
        instrument_multihot=cond_inputs["instrument_multihot"].to(dtype),
        sfx_envelope=cond_inputs["sfx_envelope"].to(dtype),
        sfx_pan=cond_inputs["sfx_pan"].to(dtype),
        vocal_style_ids=cond_inputs["vocal_style_ids"],
        prompt_bytes=cond_inputs["prompt_bytes"],
    )

    use_cfg = cfg_scale > 1.0
    if use_cfg:
        drop_true = torch.ones(1, dtype=torch.bool, device=device)
        u_text_seq, u_text_mask, u_frame_cond, u_global_cond = conditioner(
            token_ids=cond_inputs["token_ids"],
            token_mask=cond_inputs["token_mask"],
            lang_ids=cond_inputs["lang_ids"],
            instrument_multihot=cond_inputs["instrument_multihot"].to(dtype),
            sfx_envelope=cond_inputs["sfx_envelope"].to(dtype),
            sfx_pan=cond_inputs["sfx_pan"].to(dtype),
            vocal_style_ids=cond_inputs["vocal_style_ids"],
            prompt_bytes=cond_inputs["prompt_bytes"],
            drop_lyrics_mask=drop_true,
            drop_timeline_mask=drop_true,
        )
        cat_text_seq = torch.cat([text_seq, u_text_seq], dim=0).to(dtype)
        cat_text_mask = torch.cat([text_mask, u_text_mask], dim=0)
        cat_frame_cond = torch.cat([frame_cond, u_frame_cond], dim=0).to(dtype)
        cat_global_cond = torch.cat([global_cond, u_global_cond], dim=0).to(dtype)
        cat_dur = cond_inputs["duration_sec"].repeat(2).to(dtype)
        cat_bpm = cond_inputs["bpm"].repeat(2).to(dtype)

    def _velocity(z_in: torch.Tensor, t_val: torch.Tensor) -> torch.Tensor:
        if not use_cfg:
            return dit(
                z_in,
                t_val.expand(1).to(dtype),
                cond_inputs["duration_sec"].to(dtype),
                cond_inputs["bpm"].to(dtype),
                text_seq.to(dtype),
                text_mask,
                frame_cond.to(dtype),
                global_cond.to(dtype),
            )
        v_both = dit(
            z_in.repeat(2, 1, 1),
            t_val.expand(2).to(dtype),
            cat_dur,
            cat_bpm,
            cat_text_seq,
            cat_text_mask,
            cat_frame_cond,
            cat_global_cond,
        )
        v_c, v_u = v_both.chunk(2, dim=0)
        return apg_guidance(v_c, v_u, cfg_scale=cfg_scale)

    ts = sway_schedule(steps, sway_coef=sway_coef, device=device)
    for i in range(steps):
        t0 = ts[i]
        t1 = ts[i + 1]
        dt = t1 - t0
        if solver == "midpoint" and i < steps - 1:
            v0 = _velocity(z, t0)
            z_mid = z + 0.5 * dt.to(dtype) * v0
            v_mid = _velocity(z_mid, t0 + 0.5 * dt)
            z = z + dt.to(dtype) * v_mid
        else:
            v0 = _velocity(z, t0)
            z = z + dt.to(dtype) * v0

    # Decode latent -> 44.1kHz stereo waveform
    vae_dtype = next(vae.parameters()).dtype
    z_unscaled = (z / vae.latent_scale).to(vae_dtype)
    target_samples = int(round(float(cond_inputs["duration_sec"].item()) * vae.cfg.sample_rate))
    wav = vae.decode(z_unscaled, target_len=target_samples)
    # Soft-clip safety
    return torch.tanh(wav.float() * 0.95) / 0.95
