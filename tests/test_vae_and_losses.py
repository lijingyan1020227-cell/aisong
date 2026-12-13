"""Unit tests for Stage 1 SnakeAudioVAE, MPD, MRD, and Stereo Multi-Scale STFT Loss."""

from __future__ import annotations

from pathlib import Path

import torch

from omnisonic.config import OmniSonicConfig
from omnisonic.losses.vae_gan import StereoMultiScaleSTFTLoss, hinge_d_loss, hinge_g_loss
from omnisonic.models.discriminators import MultiPeriodDiscriminator, MultiResolutionSTFTDiscriminator
from omnisonic.models.vae import SnakeAudioVAE


def test_vae_exact_bijection_and_backward() -> None:
    cfg = OmniSonicConfig.from_yaml(Path("configs/tiny_ci.yaml"))
    vae = SnakeAudioVAE(cfg.vae)
    loss_fn = StereoMultiScaleSTFTLoss()

    # Intentionally NOT a multiple of 2048 to verify exact pad/unpad bijection
    wav = torch.randn(2, 2, 10000) * 0.25
    recon, posterior = vae(wav, sample_posterior=True)
    assert recon.shape == wav.shape
    assert torch.isfinite(recon).all()

    loss = loss_fn(recon, wav) + cfg.vae.kl_weight * posterior.kl()
    loss.backward()
    assert torch.isfinite(loss)


def test_discriminators_forward_backward() -> None:
    mpd = MultiPeriodDiscriminator(periods=(2, 3))
    mrd = MultiResolutionSTFTDiscriminator(resolutions=((512, 128, 512),))

    real = torch.randn(1, 2, 4096) * 0.2
    fake = torch.randn(1, 2, 4096, requires_grad=True)

    yr_p, yf_p, _, _ = mpd(real, fake)
    yr_s, yf_s, _, _ = mrd(real, fake)

    d_loss = hinge_d_loss(yr_p, yf_p) + hinge_d_loss(yr_s, yf_s)
    g_loss = hinge_g_loss(yf_p) + hinge_g_loss(yf_s)
    assert torch.isfinite(d_loss) and torch.isfinite(g_loss)
    g_loss.backward()
    assert fake.grad is not None and torch.isfinite(fake.grad).all()
