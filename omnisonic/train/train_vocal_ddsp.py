"""From-scratch Multi-Resolution STFT + Harmonic KL training of OmniVocalDDSP on real human singing waveforms."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from safetensors.torch import save_file as safetensors_save

from omnisonic.studio.vocal_engine import (
    VOWEL_IDS,
    OmniVocalDDSP,
    _reclassify_vowel_tilt_corrected,
    compute_target_harmonic_envelope,
)


def _mono_mr_stft_loss(pred: torch.Tensor, target: torch.Tensor, fft_sizes: tuple[int, ...] = (512, 1024, 2048)) -> torch.Tensor:
    total = pred.new_zeros((), dtype=torch.float32)
    with torch.amp.autocast(device_type=pred.device.type, enabled=False):
        pf, tf = pred.float(), target.float()
        for n_fft in fft_sizes:
            hop = n_fft // 4
            win = torch.hann_window(n_fft, device=pred.device)
            sp = torch.stft(pf, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True).abs()
            st = torch.stft(tf, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True).abs()
            sc = torch.norm(st - sp, p="fro") / (torch.norm(st, p="fro") + 1e-6)
            l1 = F.l1_loss(torch.log(sp + 1e-6), torch.log(st + 1e-6))
            total = total + sc + l1
    return total / float(len(fft_sizes))

_V_CHAR_TO_ID = {"a": VOWEL_IDS["ah"], "e": VOWEL_IDS["eh"], "i": VOWEL_IDS["ee"], "o": VOWEL_IDS["oh"], "u": VOWEL_IDS["oo"]}


def _extract_real_vocal_training_items(n_frames: int = 128, hop: int = 441, sr: int = 44100, max_items: int = 160) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    seg_len = n_frames * hop  # 56,448 samples (~1.28s)
    items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    seen: set[str] = set()
    clean_dir = Path("data_cache/raw/normalized/opencpop_clean")
    dirs = (clean_dir,) if (clean_dir.exists() and any(clean_dir.glob("*.wav"))) else (Path("data_cache/raw/normalized/vocals"),)
    for d in dirs:
        if not d.exists():
            continue
        for wav_p in sorted(d.glob("*.wav")):
            if wav_p.name in seen or len(items) >= max_items:
                break
            seen.add(wav_p.name)
            try:
                arr, w_sr = sf.read(str(wav_p), dtype="float32")
                if arr.ndim == 2:
                    arr = arr.mean(axis=-1)
                if int(w_sr) != sr:
                    arr = torchaudio.functional.resample(torch.from_numpy(arr).unsqueeze(0), int(w_sr), sr)[0].numpy()
                peak = float(np.abs(arr).max())
                if peak < 1e-3 or len(arr) < seg_len:
                    continue
                arr = arr / peak * 0.85

                for s0 in range(0, len(arr) - seg_len + 1, seg_len):
                    if len(items) >= max_items:
                        break
                    crop = np.ascontiguousarray(arr[s0 : s0 + seg_len], dtype=np.float64)
                    if float(np.sqrt(np.mean(crop ** 2))) < 0.03:
                        continue
                    f0_raw, t_ax = pw.dio(crop, sr, frame_period=10.0, f0_floor=80.0, f0_ceil=780.0)
                    f0_raw = pw.stonemask(crop, f0_raw, t_ax, sr)
                    voiced = f0_raw > 75.0
                    if voiced.mean() < 0.35:
                        continue

                    # Interpolate F0/sp across 128 DDSP frames
                    sp_raw = pw.cheaptrick(crop, f0_raw, t_ax, sr)
                    idx_128 = np.linspace(0, len(f0_raw) - 1, n_frames)
                    f0_128 = np.interp(idx_128, np.arange(len(f0_raw)), np.where(voiced, f0_raw, 220.0))
                    uv_128 = np.interp(idx_128, np.arange(len(f0_raw)), voiced.astype(np.float32))
                    uv_bin = (uv_128 > 0.5).astype(np.float32)

                    frames = crop[: seg_len].reshape(n_frames, hop)
                    rms_128 = np.sqrt(np.mean(frames ** 2, axis=1)).astype(np.float32)
                    loud_128 = np.clip(rms_128 / max(0.05, float(rms_128.max())), 0.0, 1.0)

                    # Frame vowel IDs via tilt-corrected formant classifier sampled every 16 frames
                    vids = np.full(n_frames, VOWEL_IDS["air"], dtype=np.int64)
                    sp_idx = np.round(idx_128).astype(np.int64).clip(0, len(sp_raw) - 1)
                    for k in range(0, n_frames, 8):
                        sub = sp_raw[sp_idx[k : k + 8]].mean(axis=0)
                        vc = _reclassify_vowel_tilt_corrected(sub, sr=sr)
                        vid = _V_CHAR_TO_ID.get(vc, 0)
                        vids[k : k + 8] = np.where(uv_bin[k : k + 8] > 0.5, vid, VOWEL_IDS["air"])

                    items.append(
                        (
                            torch.from_numpy(f0_128.astype(np.float32)),
                            torch.from_numpy(loud_128),
                            torch.from_numpy(uv_bin),
                            torch.from_numpy(vids),
                            torch.from_numpy(crop.astype(np.float32)),
                        )
                    )
            except Exception:
                continue
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OmniVocalDDSP with real singing waveforms & MR-STFT")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/production/vocal_ddsp.safetensors"))
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    items = _extract_real_vocal_training_items(max_items=160)
    print(f"[vocal_ddsp] Extracted {len(items)} real singing crops (1.28s each) for MR-STFT waveform training", flush=True)

    model = OmniVocalDDSP().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = random.Random(42)

    n_frames = 128
    for step in range(1, args.steps + 1):
        if len(items) >= args.batch_size:
            chosen = [rng.choice(items) for _ in range(args.batch_size)]
            f0 = torch.stack([c[0] for c in chosen]).to(device)
            loud = torch.stack([c[1] for c in chosen]).to(device)
            uv = torch.stack([c[2] for c in chosen]).to(device)
            vowels = torch.stack([c[3] for c in chosen]).to(device)
            real_wav = torch.stack([c[4] for c in chosen]).to(device)
            styles = torch.full((args.batch_size, n_frames), 1, device=device, dtype=torch.long)

            wav_pred = model.synthesize(f0, loud, uv, vowels, styles, use_physical_blend=0.30)
            mr_stft = _mono_mr_stft_loss(wav_pred, real_wav)
            harm_dist, harm_gain, noise_mag = model.predict_controls(f0, loud, uv, vowels, styles)
            target_dist = compute_target_harmonic_envelope(f0, vowels, model.n_harmonics, model.sample_rate)
            loss_kl = F.kl_div(torch.log(harm_dist.clamp(min=1e-7)), target_dist, reduction="batchmean")
            loss_gain = F.mse_loss(harm_gain, uv * (0.7 + 0.3 * loud))
            loss = mr_stft + 0.5 * loss_kl + 0.3 * loss_gain
        else:
            f0 = 110.0 * (2.0 ** (torch.rand(args.batch_size, n_frames, device=device) * 2.8))
            loud = 0.2 + 0.8 * torch.rand(args.batch_size, n_frames, device=device)
            uv = (torch.rand(args.batch_size, n_frames, device=device) > 0.10).float()
            vowels = torch.randint(0, 6, (args.batch_size, n_frames), device=device)
            vowels = torch.where(uv < 0.5, torch.full_like(vowels, 6), vowels)
            styles = torch.randint(1, 24, (args.batch_size, n_frames), device=device)
            harm_dist, harm_gain, noise_mag = model.predict_controls(f0, loud, uv, vowels, styles)
            target_dist = compute_target_harmonic_envelope(f0, vowels, model.n_harmonics, model.sample_rate)
            loss = F.l1_loss(harm_dist, target_dist) + 0.5 * F.kl_div(torch.log(harm_dist.clamp(min=1e-7)), target_dist, reduction="batchmean") + 0.5 * F.mse_loss(harm_gain, uv * (0.7 + 0.3 * loud))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == args.steps:
            print(f"[vocal_ddsp][step {step}/{args.steps}] loss={loss.item():.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    safetensors_save({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(tmp))
    tmp.replace(args.out)
    print(f"[vocal_ddsp] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
