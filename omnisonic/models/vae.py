"""From-scratch 44.1kHz Stereo Continuous Audio VAE with Snake1d and exact hop bijection."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from omnisonic.config import VAEConfig


def _wn_conv1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.Conv1d(*args, **kwargs))


def _wn_conv_transpose1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


class Snake1d(nn.Module):
    """Numerically safe periodic Snake activation: x + (1/a)*sin^2(a*x), a=exp(clamp(log_alpha))."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.log_alpha.clamp(-4.0, 4.0))
        sin_ax = torch.sin(alpha * x)
        return x + (sin_ax * sin_ax) / (alpha + 1e-7)


class ResidualUnit1d(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        padding = 3 * dilation
        self.snake1 = Snake1d(channels)
        self.conv1 = _wn_conv1d(channels, channels, kernel_size=7, dilation=dilation, padding=padding)
        self.snake2 = Snake1d(channels)
        self.conv2 = _wn_conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.snake1(x))
        h = self.conv2(self.snake2(h))
        return x + h


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.res = nn.Sequential(
            ResidualUnit1d(in_channels, dilation=1),
            ResidualUnit1d(in_channels, dilation=3),
            ResidualUnit1d(in_channels, dilation=9),
        )
        self.act = Snake1d(in_channels)
        # Even stride -> kernel=2*stride, padding=stride//2 gives exact L // stride
        self.down = _wn_conv1d(
            in_channels,
            out_channels,
            kernel_size=2 * stride,
            stride=stride,
            padding=stride // 2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.act(self.res(x)))


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.act = Snake1d(in_channels)
        self.up = _wn_conv_transpose1d(
            in_channels,
            out_channels,
            kernel_size=2 * stride,
            stride=stride,
            padding=stride // 2,
        )
        self.res = nn.Sequential(
            ResidualUnit1d(out_channels, dilation=1),
            ResidualUnit1d(out_channels, dilation=3),
            ResidualUnit1d(out_channels, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.up(self.act(x)))


class DiagonalGaussianDistribution:
    def __init__(self, stats: torch.Tensor) -> None:
        self.mean, logvar = torch.chunk(stats, 2, dim=1)
        self.logvar = logvar.clamp(-20.0, 10.0)
        self.std = torch.exp(0.5 * self.logvar)

    def sample(self) -> torch.Tensor:
        noise = torch.randn_like(self.mean)
        return self.mean + self.std * noise

    def mode(self) -> torch.Tensor:
        return self.mean

    def kl(self) -> torch.Tensor:
        return 0.5 * torch.mean(
            self.mean.pow(2) + torch.exp(self.logvar) - 1.0 - self.logvar
        )


class SnakeAudioVAE(nn.Module):
    """From-scratch continuous stereo 44.1kHz audio VAE (exact hop=2048 bijection)."""

    def __init__(self, cfg: VAEConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.hop_length = cfg.hop_length
        self.latent_dim = cfg.latent_dim
        self.latent_scale = cfg.latent_scale

        chs: Sequence[int] = [cfg.base_channels * m for m in cfg.channel_mults]
        self.in_conv = _wn_conv1d(cfg.audio_channels, chs[0], kernel_size=7, padding=3)

        enc_layers: list[nn.Module] = []
        in_c = chs[0]
        for out_c, stride in zip(chs, cfg.strides):
            enc_layers.append(EncoderBlock(in_c, out_c, stride))
            in_c = out_c
        self.encoder = nn.Sequential(*enc_layers)
        self.enc_act = Snake1d(in_c)
        self.to_moments = _wn_conv1d(in_c, cfg.latent_dim * 2, kernel_size=3, padding=1)

        self.from_latent = _wn_conv1d(cfg.latent_dim, in_c, kernel_size=3, padding=1)
        dec_layers: list[nn.Module] = []
        rev_chs = list(reversed(chs))
        rev_strides = list(reversed(cfg.strides))
        curr_c = in_c
        for idx, stride in enumerate(rev_strides):
            next_c = rev_chs[idx + 1] if idx + 1 < len(rev_chs) else cfg.base_channels
            dec_layers.append(DecoderBlock(curr_c, next_c, stride))
            curr_c = next_c
        self.decoder = nn.Sequential(*dec_layers)
        self.out_act = Snake1d(curr_c)
        self.out_conv = _wn_conv1d(curr_c, cfg.audio_channels, kernel_size=7, padding=3)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.init.normal_(m.weight, std=0.02 / math.sqrt(max(1, m.kernel_size[0])))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def pad_to_hop(self, wav: torch.Tensor) -> tuple[torch.Tensor, int]:
        orig_len = wav.shape[-1]
        rem = orig_len % self.hop_length
        if rem == 0:
            return wav, orig_len
        pad_len = self.hop_length - rem
        return F.pad(wav, (0, pad_len)), orig_len

    def encode(self, wav: torch.Tensor) -> tuple[DiagonalGaussianDistribution, int]:
        padded, orig_len = self.pad_to_hop(wav)
        h = self.in_conv(padded)
        h = self.encoder(h)
        stats = self.to_moments(self.enc_act(h))
        return DiagonalGaussianDistribution(stats), orig_len

    def decode(self, z: torch.Tensor, target_len: int | None = None) -> torch.Tensor:
        h = self.from_latent(z)
        h = self.decoder(h)
        wav = torch.tanh(self.out_conv(self.out_act(h)))
        if target_len is not None and wav.shape[-1] > target_len:
            wav = wav[..., :target_len]
        return wav

    def forward(self, wav: torch.Tensor, sample_posterior: bool = True) -> tuple[torch.Tensor, DiagonalGaussianDistribution]:
        posterior, orig_len = self.encode(wav)
        z = posterior.sample() if sample_posterior else posterior.mode()
        recon = self.decode(z, target_len=orig_len)
        return recon, posterior
