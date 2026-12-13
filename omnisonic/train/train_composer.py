"""From-scratch GPU training script for ComposerGPT (~26M multi-track symbolic composer)."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save

from omnisonic.data.symbolic_corpus import PAD_ID, generate_training_song_tokens
from omnisonic.models.composer_gpt import ComposerGPT


def _sample_batch(batch_size: int, max_len: int = 768) -> tuple[torch.Tensor, torch.Tensor]:
    seqs = [generate_training_song_tokens(random, max_len=max_len) for _ in range(batch_size)]
    peak = max(len(s) for s in seqs)
    padded = [s + [PAD_ID] * (peak - len(s)) for s in seqs]
    t = torch.tensor(padded, dtype=torch.long)
    return t[:, :-1], t[:, 1:]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ComposerGPT from scratch")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/production/composer_gpt.safetensors"))
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    model = ComposerGPT().to(device)
    if args.resume and args.out.exists():
        model.load_state_dict(safetensors_load(str(args.out)), strict=False)
        print(f"[composer_gpt] Resumed weights from {args.out}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[composer_gpt] Training {n_params:,} params on {device} ({args.steps} steps)...", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02)

    for step in range(1, args.steps + 1):
        # Cosine warmup
        if step <= 100:
            lr_mult = step / 100.0
        else:
            prog = (step - 100) / float(max(1, args.steps - 100))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(prog * math.pi))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        inp, tgt = _sample_batch(args.batch_size)
        inp, tgt = inp.to(device), tgt.to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            logits = model(inp)
            loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), tgt.reshape(-1), ignore_index=PAD_ID)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == args.steps:
            print(f"[composer_gpt][step {step}/{args.steps}] ce_loss={loss.item():.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    safetensors_save({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(tmp))
    tmp.replace(args.out)
    print(f"[composer_gpt] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
