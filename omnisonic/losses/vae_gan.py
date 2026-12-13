"""Stereo + Mid/Side Multi-Scale STFT reconstruction loss and GAN hinge losses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StereoMultiScaleSTFTLoss(nn.Module):
    """Computes L1 log-magnitude & spectral convergence on L/R and Mid/Side channels in fp32."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048),
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        for n in fft_sizes:
            self.register_buffer(f"win_{n}", torch.hann_window(n), persistent=False)

    def _single_scale(self, x: torch.Tensor, y: torch.Tensor, n_fft: int) -> torch.Tensor:
        hop = max(1, n_fft // 4)
        win = getattr(self, f"win_{n_fft}").to(device=x.device, dtype=torch.float32)
        b, c, t = x.shape
        if t < n_fft:
            pad_n = n_fft - t
            x = F.pad(x, (0, pad_n))
            y = F.pad(y, (0, pad_n))
            t = n_fft
        xf = x.reshape(b * c, t).float()
        yf = y.reshape(b * c, t).float()
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            sx = torch.stft(xf, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
            sy = torch.stft(yf, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
            mx = torch.abs(sx)
            my = torch.abs(sy)
            sc = torch.norm(my - mx, p="fro") / (torch.norm(my, p="fro") + 1e-6)
            log_mag = F.l1_loss(torch.log(mx + 1e-6), torch.log(my + 1e-6))
        return sc + log_mag

    def forward(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # L/R channels + Mid/Side channels preserve stereo panning of SFX and instruments
        mid_r = 0.5 * (recon[:, 0:1, :] + recon[:, 1:2, :])
        side_r = 0.5 * (recon[:, 0:1, :] - recon[:, 1:2, :])
        mid_t = 0.5 * (target[:, 0:1, :] + target[:, 1:2, :])
        side_t = 0.5 * (target[:, 0:1, :] - target[:, 1:2, :])

        recon_full = torch.cat([recon, mid_r, side_r], dim=1)
        target_full = torch.cat([target, mid_t, side_t], dim=1)

        total = recon.new_zeros((), dtype=torch.float32)
        for n_fft in self.fft_sizes:
            total = total + self._single_scale(recon_full, target_full, n_fft)
        return total / float(len(self.fft_sizes))


def hinge_d_loss(real_logits: list[torch.Tensor], fake_logits: list[torch.Tensor]) -> torch.Tensor:
    loss = real_logits[0].new_zeros((), dtype=torch.float32)
    for dr, df in zip(real_logits, fake_logits):
        loss = loss + torch.mean(F.relu(1.0 - dr.float())) + torch.mean(F.relu(1.0 + df.float()))
    return loss / float(len(real_logits))


def hinge_g_loss(fake_logits: list[torch.Tensor]) -> torch.Tensor:
    loss = fake_logits[0].new_zeros((), dtype=torch.float32)
    for df in fake_logits:
        loss = loss - torch.mean(df.float())
    return loss / float(len(fake_logits))


def feature_matching_loss(
    fmap_reals: list[list[torch.Tensor]],
    fmap_fakes: list[list[torch.Tensor]],
) -> torch.Tensor:
    loss = fmap_reals[0][0].new_zeros((), dtype=torch.float32)
    count = 0
    for fr_list, ff_list in zip(fmap_reals, fmap_fakes):
        for fr, ff in zip(fr_list, ff_list):
            loss = loss + F.l1_loss(ff.float(), fr.detach().float())
            count += 1
    return loss / float(max(1, count))


def compute_adaptive_gan_weight(
    rec_loss: torch.Tensor,
    g_loss: torch.Tensor,
    last_layer_weight: torch.Tensor,
    max_weight: float = 10.0,
) -> torch.Tensor:
    rec_grads = torch.autograd.grad(rec_loss, last_layer_weight, retain_graph=True, allow_unused=True)[0]
    g_grads = torch.autograd.grad(g_loss, last_layer_weight, retain_graph=True, allow_unused=True)[0]
    if rec_grads is None or g_grads is None:
        return rec_loss.new_tensor(1.0)
    weight = torch.norm(rec_grads) / (torch.norm(g_grads) + 1e-6)
    return weight.detach().clamp(0.0, max_weight)
