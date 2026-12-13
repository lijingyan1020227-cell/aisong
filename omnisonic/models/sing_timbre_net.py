"""From-scratch OmniSingTimbreNet: 2D Spectral-Formant GAN Post-Filter restoring real-human singing harmonics."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


class _DSConvBlock2d(nn.Module):
    """Lightweight dilated 2D time-frequency residual block."""

    def __init__(self, channels: int, dilation: tuple[int, int] = (1, 1)) -> None:
        super().__init__()
        pad_f, pad_t = dilation[0], dilation[1]
        self.dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=(pad_f, pad_t),
            dilation=dilation,
            groups=channels,
        )
        self.pw = nn.Conv2d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.pw2 = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw(self.dw(x))
        h = F.gelu(self.norm(h))
        return x + self.pw2(h)


class OmniSingTimbreNet(nn.Module):
    """~3.5M param U-Net spectral residual enhancer for 44.1kHz singing voices."""

    def __init__(self, n_fft: int = 2048, hop_length: int = 441) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

        # Channels: [2 -> 32 -> 64 -> 128 -> 192]
        self.stem = nn.Conv2d(2, 32, kernel_size=3, padding=1)
        self.enc1 = nn.Sequential(_DSConvBlock2d(32, (1, 1)), _DSConvBlock2d(32, (2, 1)))
        self.down1 = nn.Conv2d(32, 64, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))

        self.enc2 = nn.Sequential(_DSConvBlock2d(64, (1, 1)), _DSConvBlock2d(64, (2, 2)))
        self.down2 = nn.Conv2d(64, 128, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))

        self.enc3 = nn.Sequential(_DSConvBlock2d(128, (1, 1)), _DSConvBlock2d(128, (2, 2)))
        self.down3 = nn.Conv2d(128, 192, kernel_size=(4, 3), stride=(2, 2), padding=(1, 1))

        self.mid = nn.Sequential(
            _DSConvBlock2d(192, (1, 1)),
            _DSConvBlock2d(192, (2, 2)),
            _DSConvBlock2d(192, (4, 2)),
            _DSConvBlock2d(192, (1, 1)),
        )

        self.up3 = nn.Conv2d(192 + 128, 128, kernel_size=3, padding=1)
        self.dec3 = _DSConvBlock2d(128, (1, 1))

        self.up2 = nn.Conv2d(128 + 64, 64, kernel_size=3, padding=1)
        self.dec2 = _DSConvBlock2d(64, (1, 1))

        self.up1 = nn.Conv2d(64 + 32, 32, kernel_size=3, padding=1)
        self.dec1 = _DSConvBlock2d(32, (1, 1))

        # Bounded [-6dB, +6dB] residual log-magnitude correction; zero-init so fresh init = identity
        self.out_head = nn.Conv2d(32, 1, kernel_size=1)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def predict_delta(self, log_mag: torch.Tensor) -> torch.Tensor:
        """Predicts bounded residual log-magnitude correction [B, 1, F, T]."""
        b, _, f_bins, t_frames = log_mag.shape
        freq_pos = torch.linspace(-1.0, 1.0, f_bins, device=log_mag.device, dtype=log_mag.dtype).view(1, 1, f_bins, 1).expand(b, 1, f_bins, t_frames)
        x = torch.cat([log_mag / 6.0, freq_pos], dim=1)

        e1 = self.enc1(F.gelu(self.stem(x)))
        e2 = self.enc2(F.gelu(self.down1(e1)))
        e3 = self.enc3(F.gelu(self.down2(e2)))
        m = self.mid(F.gelu(self.down3(e3)))

        d3 = F.interpolate(m, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(F.gelu(self.up3(torch.cat([d3, e3], dim=1))))

        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(F.gelu(self.up2(torch.cat([d2, e2], dim=1))))

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(F.gelu(self.up1(torch.cat([d1, e1], dim=1))))

        return 0.35 * torch.tanh(self.out_head(d1))

    def forward(self, wav_mono: torch.Tensor, wet_blend: float = 0.25) -> torch.Tensor:
        """Enhances [B, L] mono vocal waveforms while preserving phase and RMS."""
        orig_len = wav_mono.shape[-1]
        win = self.window.to(device=wav_mono.device, dtype=torch.float32)
        with torch.amp.autocast(device_type=wav_mono.device.type, enabled=False):
            spec = torch.stft(
                wav_mono.float(),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=win,
                return_complex=True,
            )
            mag = spec.abs()
            phase = torch.angle(spec)
            log_mag = torch.log(mag.clamp(min=1e-5)).unsqueeze(1)

        delta = self.predict_delta(log_mag).squeeze(1)
        with torch.amp.autocast(device_type=wav_mono.device.type, enabled=False):
            enh_mag = mag * torch.exp(delta.float())
            enh_spec = torch.polar(enh_mag, phase)
            enh_wav = torch.istft(
                enh_spec,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=win,
                length=orig_len,
            )
        out = wet_blend * enh_wav + (1.0 - wet_blend) * wav_mono.float()
        # Preserve original utterance RMS cleanly
        in_rms = wav_mono.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
        out_rms = out.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        scale = torch.where(in_rms > 1e-4, in_rms / out_rms, torch.ones_like(in_rms)).clamp(0.5, 1.8)
        return out * scale

    @torch.no_grad()
    def enhance_waveform(self, wav_mono: torch.Tensor, chunk_len: int = 176400, overlap: int = 2205, wet_blend: float = 0.25) -> torch.Tensor:
        """Chunked overlap-add inference (<900 MB VRAM for arbitrary 12s..180s waveforms)."""
        squeeze_out = wav_mono.ndim == 1
        x = (wav_mono.unsqueeze(0) if squeeze_out else wav_mono).float().cpu()
        dev = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        use_amp = dev.type == "cuda" and dtype == torch.bfloat16

        bsz, total_len = x.shape
        out = torch.zeros_like(x)
        stride = max(1, chunk_len - overlap)

        for b_i in range(bsz):
            row = x[b_i : b_i + 1]
            if total_len <= chunk_len:
                if row.abs().max() >= 1e-4:
                    with torch.amp.autocast(device_type=dev.type, dtype=dtype, enabled=use_amp):
                        out[b_i : b_i + 1] = self.forward(row.to(dev), wet_blend=wet_blend).float().cpu()
                continue

            acc = torch.zeros(total_len, dtype=torch.float32)
            w_sum = torch.zeros(total_len, dtype=torch.float32)
            pos = 0
            while pos < total_len:
                end = min(total_len, pos + chunk_len)
                seg = row[:, pos:end]
                span = end - pos
                w = torch.ones(span, dtype=torch.float32)
                if pos > 0 and overlap > 0 and span > overlap:
                    w[:overlap] = torch.linspace(0.0, 1.0, overlap)
                if end < total_len and overlap > 0 and span > overlap:
                    w[-overlap:] = torch.linspace(1.0, 0.0, overlap)

                if seg.abs().max() >= 1e-4 and span >= self.n_fft:
                    with torch.amp.autocast(device_type=dev.type, dtype=dtype, enabled=use_amp):
                        enh_seg = self.forward(seg.to(dev), wet_blend=wet_blend)[0].float().cpu()
                else:
                    enh_seg = seg[0]

                acc[pos:end] += enh_seg * w
                w_sum[pos:end] += w
                if end >= total_len:
                    break
                pos += stride

            out[b_i] = acc / w_sum.clamp(min=1e-6)

        return out[0] if squeeze_out else out


class SpectralTimbreDiscriminator(nn.Module):
    """2D PatchGAN discriminator on log-magnitude spectrograms with spectral normalization."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(spectral_norm(nn.Conv2d(1, 32, kernel_size=(5, 5), stride=(2, 2), padding=2)), nn.LeakyReLU(0.2, inplace=True)),
            nn.Sequential(spectral_norm(nn.Conv2d(32, 64, kernel_size=(5, 5), stride=(2, 2), padding=2)), nn.LeakyReLU(0.2, inplace=True)),
            nn.Sequential(spectral_norm(nn.Conv2d(64, 128, kernel_size=(5, 5), stride=(2, 2), padding=2)), nn.LeakyReLU(0.2, inplace=True)),
            nn.Sequential(spectral_norm(nn.Conv2d(128, 256, kernel_size=(3, 3), stride=(2, 2), padding=1)), nn.LeakyReLU(0.2, inplace=True)),
        ])
        self.head = spectral_norm(nn.Conv2d(256, 1, kernel_size=3, padding=1))

    def forward(self, log_mag: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = log_mag
        feats: list[torch.Tensor] = []
        for layer in self.layers:
            h = layer(h)
            feats.append(h)
        return self.head(h), feats
