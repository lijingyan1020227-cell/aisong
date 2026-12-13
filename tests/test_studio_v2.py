"""Unit tests for OmniSonic Studio v2 (ComposerGPT + OmniVocalDDSP + SF2/Fallback + Mastering)."""

from __future__ import annotations

import torch

from omnisonic.conditioners_utils.prompt_parser import parse_one_line_prompt
from omnisonic.models.composer_gpt import ComposerGPT
from omnisonic.studio.mastering import render_full_studio_song
from omnisonic.studio.vocal_engine import OmniVocalDDSP


def test_studio_v2_end_to_end() -> None:
    composer = ComposerGPT(d_model=128, n_layers=2, n_heads=4)
    vocal = OmniVocalDDSP(hidden_dim=64)
    spec = parse_one_line_prompt(
        "中日雙語燃系女聲搖滾，前奏雷雨與武士刀拔刀音效，電吉他配古箏與大提琴，副歌爆發",
        duration_sec=10.0,
    )
    wav, meta = render_full_studio_song(spec, composer, vocal, sr=44100, seed=42)
    assert wav.shape == (2, 441000)
    assert torch.isfinite(wav).all()
    assert wav.abs().max().item() <= 0.99
    assert wav.pow(2).mean().sqrt().item() > 0.05
    assert "sections" in meta and len(meta["sections"]) >= 1
