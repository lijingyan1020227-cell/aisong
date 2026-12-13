"""Multi-GPU FSDP wrapper, EMA shadow weights, Spot preemption handler, and GCS safetensors checkpointing."""

from __future__ import annotations

import functools
import json
import os
import signal
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save

_PREEMPT_REQUESTED = False


def _handle_preempt(signum, frame) -> None:  # pragma: no cover
    global _PREEMPT_REQUESTED
    _PREEMPT_REQUESTED = True
    print(f"[dist] Received preemption/termination signal ({signum}); will checkpoint at step end.")


def register_preemption_handlers() -> None:
    signal.signal(signal.SIGTERM, _handle_preempt)
    signal.signal(signal.SIGINT, _handle_preempt)


def is_preempt_requested() -> bool:
    return _PREEMPT_REQUESTED


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def wrap_fsdp(
    model: nn.Module,
    block_cls: type[nn.Module],
    precision: str = "bf16",
    sharding: str = "FULL_SHARD",
    activation_checkpointing: bool = True,
    device: torch.device | None = None,
) -> nn.Module:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        if activation_checkpointing:
            if hasattr(model, "use_checkpoint"):
                model.use_checkpoint = True
            if hasattr(model, "dit") and hasattr(model.dit, "use_checkpoint"):
                model.dit.use_checkpoint = True
        return model.to(device) if device is not None else model

    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        apply_activation_checkpointing,
        checkpoint_wrapper,
    )
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    strategy = getattr(ShardingStrategy, sharding, ShardingStrategy.FULL_SHARD)
    if precision == "bf16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        mp = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
        )
    else:
        mp = None

    auto_wrap = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={block_cls})
    fsdp_model = FSDP(
        model,
        sharding_strategy=strategy,
        mixed_precision=mp,
        auto_wrap_policy=auto_wrap,
        device_id=device if device and device.type == "cuda" else None,
        use_orig_params=True,
    )

    if activation_checkpointing:
        non_reentrant = functools.partial(
            checkpoint_wrapper,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
        )
        apply_activation_checkpointing(
            fsdp_model,
            checkpoint_wrapper_fn=non_reentrant,
            check_fn=lambda m: isinstance(m, block_cls),
        )
    return fsdp_model


class EMAModel:
    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        for k, v in self._extract_state(model).items():
            self.shadow[k] = v.detach().float().cpu().clone()

    @staticmethod
    def _extract_state(model: nn.Module) -> dict[str, torch.Tensor]:
        if dist.is_available() and dist.is_initialized() and hasattr(model, "_fsdp_wrapped_module"):
            from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType

            cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
                return model.state_dict()
        return model.state_dict()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        state = self._extract_state(model)
        if not state:
            return
        d = self.decay
        for k, v in state.items():
            v_cpu = v.detach().float().cpu()
            if k not in self.shadow:
                self.shadow[k] = v_cpu.clone()
            else:
                self.shadow[k].mul_(d).add_(v_cpu, alpha=1.0 - d)


class CheckpointManager:
    """Atomic local + GCS safetensors checkpoint manager with auto-resume."""

    def __init__(self, local_dir: Path, stage: str, gcs_bucket: str = "") -> None:
        self.local_dir = Path(local_dir) / stage
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.stage = stage
        self.gcs_bucket = gcs_bucket

    def _gcs_client(self):
        if not self.gcs_bucket:
            return None
        from google.cloud import storage

        return storage.Client()

    def save(
        self,
        step: int,
        weights: dict[str, torch.Tensor],
        rank: int = 0,
        promote_filename: str | None = None,
    ) -> Path | None:
        if rank != 0:
            return None
        clean_weights = {k: v.detach().cpu().contiguous() for k, v in weights.items()}
        ckpt_path = self.local_dir / f"step_{step:07d}.safetensors"
        tmp_path = ckpt_path.with_suffix(".tmp")
        safetensors_save(clean_weights, str(tmp_path))
        tmp_path.replace(ckpt_path)

        latest_meta = {"step": step, "file": ckpt_path.name}
        latest_path = self.local_dir / "latest.json"
        latest_path.write_text(json.dumps(latest_meta), encoding="utf-8")

        if promote_filename:
            prod_dir = self.local_dir.parent / "production"
            prod_dir.mkdir(parents=True, exist_ok=True)
            prod_dst = prod_dir / promote_filename
            prod_tmp = prod_dir / f".{promote_filename}.tmp"
            prod_tmp.write_bytes(ckpt_path.read_bytes())
            for _ in range(3):
                try:
                    prod_tmp.replace(prod_dst)
                    break
                except PermissionError:
                    import time
                    time.sleep(0.2)

        if self.gcs_bucket:
            try:
                client = self._gcs_client()
                bucket = client.bucket(self.gcs_bucket)
                bucket.blob(f"checkpoints/{self.stage}/{ckpt_path.name}").upload_from_filename(str(ckpt_path))
                bucket.blob(f"checkpoints/{self.stage}/latest.json").upload_from_filename(str(latest_path))
                if promote_filename:
                    bucket.blob(f"production/{promote_filename}").upload_from_filename(str(ckpt_path))
            except Exception as exc:
                print(f"[ckpt][warn] Failed uploading to gs://{self.gcs_bucket}: {exc}")
        return ckpt_path

    def load_latest(self, rank: int = 0) -> tuple[int, dict[str, torch.Tensor] | None]:
        latest_path = self.local_dir / "latest.json"
        if not latest_path.exists() and self.gcs_bucket:
            try:
                client = self._gcs_client()
                bucket = client.bucket(self.gcs_bucket)
                blob = bucket.blob(f"checkpoints/{self.stage}/latest.json")
                if blob.exists():
                    blob.download_to_filename(str(latest_path))
                    meta = json.loads(latest_path.read_text(encoding="utf-8"))
                    ckpt_file = self.local_dir / meta["file"]
                    bucket.blob(f"checkpoints/{self.stage}/{meta['file']}").download_to_filename(str(ckpt_file))
            except Exception as exc:
                print(f"[ckpt][warn] GCS resume check failed: {exc}")

        if latest_path.exists():
            meta = json.loads(latest_path.read_text(encoding="utf-8"))
            ckpt_file = self.local_dir / meta["file"]
            if ckpt_file.exists():
                if rank == 0:
                    print(f"[ckpt] Resuming {self.stage} from step {meta['step']} ({ckpt_file})")
                return int(meta["step"]), safetensors_load(str(ckpt_file))
        return 0, None

    def promote_latest(self, target_filename: str) -> None:
        latest_path = self.local_dir / "latest.json"
        if not latest_path.exists():
            raise FileNotFoundError(f"No checkpoint found to promote in {self.local_dir}")
        meta = json.loads(latest_path.read_text(encoding="utf-8"))
        src = self.local_dir / meta["file"]
        prod_local = self.local_dir.parent / "production"
        prod_local.mkdir(parents=True, exist_ok=True)
        dst = prod_local / target_filename
        dst.write_bytes(src.read_bytes())
        if self.gcs_bucket:
            client = self._gcs_client()
            bucket = client.bucket(self.gcs_bucket)
            bucket.blob(f"production/{target_filename}").upload_from_filename(str(dst))
        print(f"[ckpt] Promoted {src.name} -> production/{target_filename}")
