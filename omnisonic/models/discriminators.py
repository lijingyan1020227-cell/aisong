"""From-scratch Multi-Period and Multi-Resolution STFT Discriminators for SnakeAudioVAE."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class _PeriodDisc(nn.Module):
    def __init__(self, period: int) -> None:
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(2, 32, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(32, 64, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(64, 128, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(128, 256, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(256, 256, kernel_size=(5, 1), stride=(1, 1), padding=(2, 0))),
            ]
        )
        self.post = weight_norm(nn.Conv2d(256, 1, kernel_size=(3, 1), padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        feats: list[torch.Tensor] = []
        b, c, t = x.shape
        if t % self.period != 0:
            pad_n = self.period - (t % self.period)
            x = F.pad(x, (0, pad_n), mode="reflect")
            t = t + pad_n
        h = x.view(b, c, t // self.period, self.period)
        for layer in self.convs:
            h = F.leaky_relu(layer(h), 0.1)
            feats.append(h)
        h = self.post(h)
        feats.append(h)
        return torch.flatten(h, 1, -1), feats


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11)) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([_PeriodDisc(p) for p in periods])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        y_reals, y_fakes, fmap_reals, fmap_fakes = [], [], [], []
        for d in self.discriminators:
            yr, fr = d(y)
            yf, ff = d(y_hat)
            y_reals.append(yr)
            y_fakes.append(yf)
            fmap_reals.append(fr)
            fmap_fakes.append(ff)
        return y_reals, y_fakes, fmap_reals, fmap_fakes


class _SpecDisc(nn.Module):
    def __init__(self, n_fft: int, hop_length: int, win_length: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        # 2 channels * (real + imag) = 4 input channels
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(4, 32, kernel_size=(3, 9), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 64, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(64, 128, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(128, 256, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(256, 256, kernel_size=(3, 3), padding=(1, 1))),
            ]
        )
        self.post = weight_norm(nn.Conv2d(256, 1, kernel_size=(3, 3), padding=(1, 1)))

    def _stft_features(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        x_flat = x.reshape(b * c, t).float()
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            spec = torch.stft(
                x_flat,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.to(device=x.device, dtype=torch.float32),
                return_complex=True,
                normalized=True,
            )
        # [B*C, F, Frames] -> [B, C*2, Frames, F]
        ri = torch.stack([spec.real, spec.imag], dim=1).reshape(b, c * 2, spec.shape[-2], spec.shape[-1])
        return ri.permute(0, 1, 3, 2).to(dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = self._stft_features(x)
        feats: list[torch.Tensor] = []
        for layer in self.convs:
            h = F.leaky_relu(layer(h), 0.1)
            feats.append(h)
        h = self.post(h)
        feats.append(h)
        return torch.flatten(h, 1, -1), feats


class MultiResolutionSTFTDiscriminator(nn.Module):
    def __init__(
        self,
        resolutions: tuple[tuple[int, int, int], ...] = (
            (512, 128, 512),
            (1024, 256, 1024),
            (2048, 512, 2048),
        ),
    ) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([_SpecDisc(n, h, w) for n, h, w in resolutions])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        y_reals, y_fakes, fmap_reals, fmap_fakes = [], [], [], []
        for d in self.discriminators:
            yr, fr = d(y)
            yf, ff = d(y_hat)
            y_reals.append(yr)
            y_fakes.append(yf)
            fmap_reals.append(fr)
            fmap_fakes.append(ff)
        return y_reals, y_fakes, fmap_reals, fmap_fakes
