"""OmniSonic: 100% from-scratch stereo music, multilingual vocal, and SFX AI."""

from omnisonic.config import (
    ConditionerConfig,
    DataConfig,
    DiTConfig,
    OmniSonicConfig,
    TrainConfig,
    VAEConfig,
)

__version__ = "0.1.0"

__all__ = [
    "VAEConfig",
    "ConditionerConfig",
    "DiTConfig",
    "TrainConfig",
    "DataConfig",
    "OmniSonicConfig",
]
