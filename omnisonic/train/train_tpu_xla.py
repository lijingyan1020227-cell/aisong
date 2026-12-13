"""PyTorch/XLA TPU Pod distributed trainer for OmniSonic-1.2B / 3B (Google TRC Free TPU Suite)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load

from omnisonic.config import OmniSonicConfig
from omnisonic.data.mixer_dataset import build_dataloader
from omnisonic.models.flow_dit import OmniSonicDiTBlock
from omnisonic.models.vae import SnakeAudioVAE
from omnisonic.train.dist_utils import CheckpointManager
from omnisonic.train.train_flow_dit import OmniSonicStage2Bundle


def _tpu_worker(index: int, args: argparse.Namespace) -> None:
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.parallel_loader as pl
    from torch_xla.distributed.fsdp import XlaFullyShardedDataParallel as XlaFSDP

    device = xm.xla_device()
    rank = xm.get_ordinal()
    world_size = xm.xrt_world_size()
    cfg = OmniSonicConfig.from_yaml(args.config)
    max_steps = args.max_steps or cfg.train.max_dit_steps

    vae = SnakeAudioVAE(cfg.vae).to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    if args.vae_ckpt and args.vae_ckpt.exists():
        vae.load_state_dict(safetensors_load(str(args.vae_ckpt)), strict=False)

    bundle = OmniSonicStage2Bundle(cfg)
    ckpt_mgr = CheckpointManager(args.ckpt_dir, stage="flow_dit_tpu", gcs_bucket=args.gcs_bucket)
    start_step, dit_state = ckpt_mgr.load_latest(rank=rank)
    if dit_state is not None:
        bundle.load_state_dict(dit_state, strict=False)

    bundle = XlaFSDP(
        bundle,
        auto_wrap_policy=None,
        compute_dtype=torch.bfloat16,
        reshard_after_forward=True,
        flatten_parameters=True,
    )
    optimizer = torch.optim.AdamW(
        bundle.parameters(),
        lr=cfg.train.lr_dit,
        betas=(0.9, 0.95),
        weight_decay=cfg.train.weight_decay,
    )

    loader = build_dataloader(
        cfg,
        shard_dir_or_glob=args.shards or None,
        segment_sec=cfg.train.dit_segment_sec,
        synthetic_debug=args.synthetic_debug,
    )
    para_loader = pl.MpDeviceLoader(loader, device)
    it = iter(para_loader)

    if rank == 0:
        est = cfg.parameter_count_estimate()
        print(f"[tpu_xla] Config={cfg.model_name} params={est['stage2_total_est']:,} world={world_size} blocks={OmniSonicDiTBlock.__name__}", flush=True)

    for step in range(start_step + 1, max_steps + 1):
        batch = next(it)
        wav = batch["wav"]
        with torch.no_grad():
            posterior, _ = vae.encode(wav)
            z_1 = posterior.sample() * cfg.vae.latent_scale

        bsz = z_1.shape[0]
        z_0 = torch.randn_like(z_1)
        t = torch.sigmoid(torch.randn(bsz, device=device, dtype=torch.float32))
        t_view = t.view(bsz, 1, 1).to(z_1.dtype)
        z_t = (1.0 - t_view) * z_0 + t_view * z_1
        v_target = z_1 - z_0

        v_pred = bundle(
            z_t=z_t,
            t=t,
            duration_sec=batch["duration_sec"],
            bpm=batch["bpm"],
            token_ids=batch["token_ids"],
            token_mask=batch["token_mask"],
            lang_ids=batch["lang_id"],
            instrument_multihot=batch["instrument_multihot"],
            sfx_envelope=batch["sfx_envelope"],
            sfx_pan=batch["sfx_pan"],
            vocal_style_ids=batch["vocal_style_ids"],
            prompt_bytes=batch["prompt_bytes"],
        )
        loss = F.mse_loss(v_pred.float(), v_target.float())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        xm.optimizer_step(optimizer)
        xm.mark_step()

        if rank == 0 and (step % 20 == 0 or step == max_steps):
            print(f"[tpu_xla][step {step}/{max_steps}] rf_mse={loss.item():.5f}", flush=True)

        if step % cfg.train.save_every_steps == 0 or step == max_steps:
            xm.rendezvous("save_ckpt")
            if rank == 0:
                raw_sd = {k: v.cpu() for k, v in bundle.state_dict().items()}
                ckpt_mgr.save(step, raw_sd, rank=0, promote_filename="flow_dit_ema.safetensors" if args.promote else None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OmniSonic 1.2B/3B on Google Cloud TPU v4/v5e Pod via PyTorch/XLA")
    parser.add_argument("--config", type=Path, default=Path("configs/ultra_3b_tpu.yaml"))
    parser.add_argument("--shards", type=str, default="")
    parser.add_argument("--vae-ckpt", type=Path, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--gcs-bucket", type=str, default=os.environ.get("OMNISONIC_BUCKET", ""))
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--synthetic-debug", action="store_true")
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()

    import torch_xla.distributed.xla_multiprocessing as xmp

    xmp.spawn(_tpu_worker, args=(args,), nprocs=None)


if __name__ == "__main__":
    main()
