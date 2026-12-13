"""Stage 1 from-scratch training for 44.1kHz Stereo SnakeAudioVAE + MPD + MRD."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from omnisonic.config import OmniSonicConfig
from omnisonic.data.mixer_dataset import build_dataloader
from omnisonic.losses.vae_gan import (
    StereoMultiScaleSTFTLoss,
    compute_adaptive_gan_weight,
    feature_matching_loss,
    hinge_d_loss,
    hinge_g_loss,
)
from omnisonic.models.discriminators import MultiPeriodDiscriminator, MultiResolutionSTFTDiscriminator
from omnisonic.models.vae import SnakeAudioVAE
from omnisonic.train.dist_utils import (
    CheckpointManager,
    cleanup_distributed,
    is_preempt_requested,
    register_preemption_handlers,
    setup_distributed,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OmniSonic SnakeAudioVAE from scratch")
    parser.add_argument("--config", type=Path, default=Path("configs/flagship_1_2b.yaml"))
    parser.add_argument("--shards", type=str, default="")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--gcs-bucket", type=str, default=os.environ.get("OMNISONIC_BUCKET", ""))
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--vram-fraction", type=float, default=1.0)
    parser.add_argument("--synthetic-debug", action="store_true")
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()

    register_preemption_handlers()
    rank, world_size, local_rank, device = setup_distributed()
    if args.vram_fraction < 1.0 and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, device=device)
    cfg = OmniSonicConfig.from_yaml(args.config)
    max_steps = args.max_steps or cfg.train.max_vae_steps

    vae = SnakeAudioVAE(cfg.vae).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    mrd = MultiResolutionSTFTDiscriminator().to(device)

    ckpt_mgr = CheckpointManager(args.ckpt_dir, stage="vae", gcs_bucket=args.gcs_bucket)
    start_step, state = ckpt_mgr.load_latest(rank=rank)
    if state is not None:
        vae.load_state_dict(state, strict=False)

    if world_size > 1:
        vae = nn.parallel.DistributedDataParallel(vae, device_ids=[local_rank] if device.type == "cuda" else None)
        mpd = nn.parallel.DistributedDataParallel(mpd, device_ids=[local_rank] if device.type == "cuda" else None)
        mrd = nn.parallel.DistributedDataParallel(mrd, device_ids=[local_rank] if device.type == "cuda" else None)

    opt_g = torch.optim.AdamW(vae.parameters(), lr=cfg.train.lr_vae, betas=(0.5, 0.9), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(mrd.parameters()),
        lr=cfg.train.lr_vae,
        betas=(0.5, 0.9),
        weight_decay=1e-4,
    )
    stft_loss_fn = StereoMultiScaleSTFTLoss().to(device)

    use_bf16 = cfg.train.precision == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    loader = iter(
        build_dataloader(
            cfg,
            shard_dir_or_glob=args.shards or None,
            segment_sec=cfg.train.vae_segment_sec,
            synthetic_debug=args.synthetic_debug,
        )
    )

    vae_mod = vae.module if hasattr(vae, "module") else vae
    last_layer = vae_mod.out_conv.weight

    for step in range(start_step + 1, max_steps + 1):
        batch = next(loader)
        wav = batch["wav"].to(device, non_blocking=True)

        # 1. Generator step
        opt_g.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            recon, posterior = vae(wav, sample_posterior=True)
            l1_wav = F.l1_loss(recon.float(), wav.float())
            stft_loss = stft_loss_fn(recon, wav)
            kl_loss = posterior.kl()
            rec_loss = stft_loss + 2.0 * l1_wav + cfg.vae.kl_weight * kl_loss

            g_total = rec_loss
            if step >= cfg.train.disc_start_step:
                yr_p, yf_p, fr_p, ff_p = mpd(wav, recon)
                yr_s, yf_s, fr_s, ff_s = mrd(wav, recon)
                g_adv = hinge_g_loss(yf_p) + hinge_g_loss(yf_s)
                fm_loss = feature_matching_loss(fr_p, ff_p) + feature_matching_loss(fr_s, ff_s)
                adv_w = compute_adaptive_gan_weight(rec_loss, g_adv, last_layer)
                g_total = rec_loss + adv_w * (g_adv + 2.0 * fm_loss)

        g_total.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), cfg.train.grad_clip)
        opt_g.step()

        # 2. Discriminator step
        d_loss_val = 0.0
        if step >= cfg.train.disc_start_step:
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                recon_det = recon.detach()
                yr_p, yf_p, _, _ = mpd(wav, recon_det)
                yr_s, yf_s, _, _ = mrd(wav, recon_det)
                d_loss = hinge_d_loss(yr_p, yf_p) + hinge_d_loss(yr_s, yf_s)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), cfg.train.grad_clip)
            opt_d.step()
            d_loss_val = float(d_loss.item())

        if rank == 0 and (step % 10 == 0 or step == max_steps):
            print(f"[vae][step {step}/{max_steps}] rec={rec_loss.item():.4f} d={d_loss_val:.4f}", flush=True)

        if (step % cfg.train.save_every_steps == 0) or (step == max_steps) or is_preempt_requested():
            ckpt_mgr.save(
                step,
                vae_mod.state_dict(),
                rank=rank,
                promote_filename="vae.safetensors" if args.promote else None,
            )
            if is_preempt_requested():
                break

    if args.promote and rank == 0:
        ckpt_mgr.promote_latest("vae.safetensors")

    cleanup_distributed()


if __name__ == "__main__":
    main()
