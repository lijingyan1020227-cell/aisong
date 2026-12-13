"""Unit tests for MultilingualLyricTokenizer, OmniSonicFlowDiT, and Rectified Flow sampler."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from omnisonic.conditioners_utils.g2p_multilingual import MultilingualLyricTokenizer
from omnisonic.conditioners_utils.prompt_parser import parse_one_line_prompt
from omnisonic.config import OmniSonicConfig
from omnisonic.models.conditioners import OmniSonicConditioner
from omnisonic.models.flow_dit import OmniSonicFlowDiT
from omnisonic.models.sampler import sample_rectified_flow, spec_to_condition_tensors
from omnisonic.models.vae import SnakeAudioVAE


def test_multilingual_tokenizer() -> None:
    tok = MultilingualLyricTokenizer(vocab_size=4096)
    seqs, masks = tok.batch_encode(
        [
            "[Verse] 風雨夜歸人 [Chorus] 燃え上がれ <vocalise:ah> fire!",
            "<vocalise:oh> <vibrato>",
        ],
        languages=["mixed", "vocalise"],
    )
    assert len(seqs) == 2
    assert len(seqs[0]) == len(seqs[1])
    assert all(0 <= t < 4096 for row in seqs for t in row)
    assert any(masks[0]) and any(masks[1])


def test_dit_train_and_sample_tiny() -> None:
    cfg = OmniSonicConfig.from_yaml(Path("configs/tiny_ci.yaml"))
    vae = SnakeAudioVAE(cfg.vae).eval()
    cond = OmniSonicConditioner(cfg.conditioner, cfg.dit.hidden_size)
    dit = OmniSonicFlowDiT(cfg.dit, latent_dim=cfg.vae.latent_dim)

    spec = parse_one_line_prompt("日系搖滾女聲，前奏打雷與拔刀音效，電吉他配大提琴", duration_sec=1.5)
    tok = MultilingualLyricTokenizer(cfg.conditioner.vocab_size)
    nf = cfg.duration_to_frames(spec.duration_sec)
    c_in = spec_to_condition_tensors(
        spec, nf, cfg.frame_rate, cfg.conditioner.num_instruments, cfg.conditioner.num_sfx, tok, torch.device("cpu")
    )

    z_1 = torch.randn(1, cfg.vae.latent_dim, nf)
    z_0 = torch.randn_like(z_1)
    t = torch.tensor([0.5])
    z_t = 0.5 * z_0 + 0.5 * z_1

    text_seq, text_mask, frame_cond, global_cond = cond(
        c_in["token_ids"],
        c_in["token_mask"],
        c_in["lang_ids"],
        c_in["instrument_multihot"],
        c_in["sfx_envelope"],
        c_in["sfx_pan"],
        c_in["vocal_style_ids"],
        c_in["prompt_bytes"],
    )
    v_pred = dit(z_t, t, c_in["duration_sec"], c_in["bpm"], text_seq, text_mask, frame_cond, global_cond)
    assert v_pred.shape == z_1.shape
    loss = F.mse_loss(v_pred, z_1 - z_0)
    loss.backward()

    wav = sample_rectified_flow(vae, cond, dit, c_in, num_frames=nf, steps=2, cfg_scale=3.0, seed=7)
    assert wav.ndim == 3 and wav.shape[0] == 1 and wav.shape[1] == 2
    assert torch.isfinite(wav).all()
