"""From-scratch adversarial GAN + Multi-Res STFT training for OmniSingTimbreNet over real human singing."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from safetensors.torch import save_file as safetensors_save

from omnisonic.models.sing_timbre_net import OmniSingTimbreNet, SpectralTimbreDiscriminator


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


def _load_real_vocal_crops(seg_len: int = 44100, sr: int = 44100) -> list[torch.Tensor]:
    clean_dir = Path("data_cache/raw/normalized/opencpop_clean")
    dirs = [clean_dir] if (clean_dir.exists() and any(clean_dir.glob("*.wav"))) else [Path("data_cache/raw/normalized/vocals")]
    crops: list[torch.Tensor] = []
    seen_names: set[str] = set()
    for d in dirs:
        if not d.exists():
            continue
        for wav_p in sorted(d.glob("*.wav")):
            if wav_p.name in seen_names:
                continue
            seen_names.add(wav_p.name)
            try:
                arr, w_sr = sf.read(str(wav_p), dtype="float32")
                if arr.ndim == 2:
                    arr = arr.mean(axis=-1)
                t = torch.from_numpy(arr)
                if int(w_sr) != sr:
                    t = torchaudio.functional.resample(t.unsqueeze(0), int(w_sr), sr)[0]
                peak = float(t.abs().max().item())
                if peak < 5e-3 or len(t) < sr:
                    continue
                t = t / peak * 0.88
                if len(t) <= seg_len:
                    rep = (seg_len // len(t)) + 1
                    t = t.repeat(rep)[:seg_len]
                    if float(t.pow(2).mean().sqrt()) > 0.025:
                        crops.append(t)
                else:
                    step = max(seg_len // 2, sr)
                    for s0 in range(0, len(t) - seg_len + 1, step):
                        c = t[s0 : s0 + seg_len]
                        if float(c.pow(2).mean().sqrt()) > 0.025:
                            crops.append(c)
                        if len(crops) >= 240:
                            break
            except Exception:
                continue
            if len(crops) >= 240:
                break
    return crops


def _degrade_to_vocoder_like(wav: torch.Tensor, n_fft: int = 2048, hop: int = 441) -> torch.Tensor:
    """Simulates pitch-shift roundtrip resampling + WSOLA window smoothing so OmniSingTimbreNet learns to restore crisp harmonics."""
    bsz, orig_len = wav.shape
    # Realistic pitch-shift roundtrip resampling ripple (up + down slightly)
    deg_wave = torchaudio.functional.resample(
        torchaudio.functional.resample(wav, 4000, 3550),
        3550,
        4000,
    )
    if deg_wave.shape[-1] >= orig_len:
        deg_wave = deg_wave[:, :orig_len]
    else:
        deg_wave = F.pad(deg_wave, (0, orig_len - deg_wave.shape[-1]))

    win = torch.hann_window(n_fft, device=wav.device)
    spec = torch.stft(deg_wave, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
    mag = spec.abs()
    phase = torch.angle(spec)
    log_m = torch.log(mag.clamp(min=1e-5))  # [B, F, T]

    # Gentle WSOLA time-overlap smearing + subtle freq smoothing
    k_t = 3
    log_m = F.avg_pool2d(log_m.unsqueeze(1), kernel_size=(1, k_t), stride=1, padding=(0, k_t // 2)).squeeze(1)
    b, f_bins, t_len = log_m.shape
    k = 11
    sm = F.avg_pool1d(log_m.transpose(1, 2).reshape(b * t_len, 1, f_bins), kernel_size=k, stride=1, padding=k // 2)
    sm = sm.view(b, t_len, f_bins).transpose(1, 2)
    freqs = torch.linspace(0.0, 1.0, f_bins, device=wav.device).view(1, f_bins, 1)
    tilt = -0.22 * (freqs ** 1.5)
    deg_mag = torch.exp((0.55 * log_m + 0.45 * sm + tilt).clamp(min=-12.0, max=6.0))
    return torch.istft(torch.polar(deg_mag, phase), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, length=orig_len)


def _log_mag_2d(wav: torch.Tensor, n_fft: int = 1024, hop: int = 256) -> torch.Tensor:
    with torch.amp.autocast(device_type=wav.device.type, enabled=False):
        win = torch.hann_window(n_fft, device=wav.device)
        spec = torch.stft(wav.float(), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
        return torch.log(spec.abs().clamp(min=1e-5)).unsqueeze(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OmniSingTimbreNet GAN from scratch on real human vocals")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gan-start", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/production/sing_timbre_net.safetensors"))
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    crops = _load_real_vocal_crops()
    if len(crops) < 4:
        raise RuntimeError(f"Need real human vocal crops to train OmniSingTimbreNet (found {len(crops)})")
    rng = random.Random(42)
    rng.shuffle(crops)
    val_crops = torch.stack(crops[: min(4, len(crops))]).to(device)
    train_pool = crops[len(val_crops) :] or crops

    net = OmniSingTimbreNet().to(device)
    disc = SpectralTimbreDiscriminator().to(device)

    n_params = sum(p.numel() for p in net.parameters())
    print(f"[sing_timbre] Training {n_params:,} params on {device} over {len(train_pool)} real vocal crops...", flush=True)

    opt_g = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.8, betas=(0.5, 0.9), weight_decay=1e-4)

    # Validation baseline before training
    with torch.no_grad():
        val_deg = _degrade_to_vocoder_like(val_crops)
        base_lsd = F.l1_loss(_log_mag_2d(val_deg), _log_mag_2d(val_crops)).item()
    print(f"[sing_timbre][val baseline] deg_log_stft_l1={base_lsd:.4f}", flush=True)

    for step in range(1, args.steps + 1):
        batch = torch.stack([rng.choice(train_pool) for _ in range(args.batch_size)]).to(device)
        deg = _degrade_to_vocoder_like(batch)

        opt_g.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            enh = net(deg, wet_blend=0.14)
            rec = _mono_mr_stft_loss(enh, batch)
            lsd = F.l1_loss(_log_mag_2d(enh), _log_mag_2d(batch))
            g_loss = rec + 1.5 * lsd
            gan_w = 0.0
            if step >= args.gan_start:
                lm_r = _log_mag_2d(batch)
                lm_f = _log_mag_2d(enh)
                _, feats_r = disc(lm_r)
                pred_f, feats_f = disc(lm_f)
                adv_g = F.relu(1.0 - pred_f).mean()
                fm = sum(F.l1_loss(ff, fr.detach()) for ff, fr in zip(feats_f, feats_r)) / float(len(feats_r))
                gan_w = 0.15
                g_loss = g_loss + gan_w * (adv_g + 2.0 * fm)
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt_g.step()

        d_val = 0.0
        if step >= args.gan_start:
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                pred_r, _ = disc(_log_mag_2d(batch))
                pred_f_det, _ = disc(_log_mag_2d(enh.detach()))
                d_loss = F.relu(1.0 - pred_r).mean() + F.relu(1.0 + pred_f_det).mean()
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()
            d_val = float(d_loss.item())

        if step == 1 or step % 50 == 0 or step == args.steps:
            net.eval()
            with torch.no_grad():
                val_enh = net(val_deg, wet_blend=0.14)
                val_lsd = F.l1_loss(_log_mag_2d(val_enh), _log_mag_2d(val_crops)).item()
            net.train()
            print(
                f"[sing_timbre][step {step}/{args.steps}] g_loss={g_loss.item():.4f} d_loss={d_val:.4f} val_lsd={val_lsd:.4f} (base={base_lsd:.4f})",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    safetensors_save({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(tmp))
    tmp.replace(args.out)
    print(f"[sing_timbre] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
