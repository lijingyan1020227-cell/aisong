"""VAE & GAN losses."""

from omnisonic.losses.vae_gan import (
    StereoMultiScaleSTFTLoss,
    compute_adaptive_gan_weight,
    feature_matching_loss,
    hinge_d_loss,
    hinge_g_loss,
)

__all__ = [
    "StereoMultiScaleSTFTLoss",
    "hinge_d_loss",
    "hinge_g_loss",
    "feature_matching_loss",
    "compute_adaptive_gan_weight",
]
