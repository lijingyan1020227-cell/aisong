"""From-scratch lyric phoneme/byte encoder and timeline instrument/SFX/vocal conditioner."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from omnisonic.config import ConditionerConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def _apply_rope_1d(q: torch.Tensor, k: torch.Tensor, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, S, D]
    seq_len = q.shape[-2]
    head_dim = q.shape[-1]
    half = head_dim // 2
    device = q.device
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [S, half]
    cos = freqs.cos().unsqueeze(0).unsqueeze(0).to(q.dtype)
    sin = freqs.sin().unsqueeze(0).unsqueeze(0).to(q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half : half * 2]
        out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        if out.shape[-1] < x.shape[-1]:
            out = torch.cat([out, x[..., half * 2 :]], dim=-1)
        return out

    return _rot(q), _rot(k)


class _TextEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        mlp_h = ((int(round(d_model * 2.6667)) + 63) // 64) * 64
        self.norm2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, mlp_h, bias=False)
        self.w2 = nn.Linear(d_model, mlp_h, bias=False)
        self.w3 = nn.Linear(mlp_h, d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, S, Dh]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rope_1d(q, k)

        sdpa_mask = None
        if attn_mask is not None:
            # attn_mask: [B, S] True=valid -> [B, 1, 1, S]
            sdpa_mask = attn_mask[:, None, None, :].expand(b, 1, s, s)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.w3(F.silu(self.w1(h2)) * self.w2(h2))
        return x


class MultilingualPhonemeByteEncoder(nn.Module):
    """From-scratch transformer encoding zh/en/ja/vocalise phoneme-byte tokens."""

    def __init__(self, cfg: ConditionerConfig, dit_hidden_size: int) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.lang_emb = nn.Embedding(cfg.num_languages, cfg.d_model)
        self.layers = nn.ModuleList([_TextEncoderLayer(cfg.d_model, cfg.n_heads) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, dit_hidden_size, bias=False)
        self.null_seq = nn.Parameter(torch.randn(1, 4, dit_hidden_size) * 0.02)

    def forward(
        self,
        token_ids: torch.Tensor,
        token_mask: torch.Tensor,
        lang_ids: torch.Tensor,
        drop_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # token_ids: [B, S], token_mask: [B, S] bool, lang_ids: [B]
        x = self.tok_emb(token_ids) + self.lang_emb(lang_ids).unsqueeze(1)
        for layer in self.layers:
            x = layer(x, attn_mask=token_mask)
        x = self.out_proj(self.norm(x))  # [B, S, D_dit]

        valid_f = token_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)

        if drop_mask is not None and drop_mask.any():
            b, s, d = x.shape
            null_s = self.null_seq[:, :1, :].expand(b, s, d)
            null_p = self.null_seq.mean(dim=1).expand(b, d)
            dm_seq = drop_mask.view(b, 1, 1)
            dm_pool = drop_mask.view(b, 1)
            x = torch.where(dm_seq, null_s.to(x.dtype), x)
            pooled = torch.where(dm_pool, null_p.to(pooled.dtype), pooled)
            # Keep mask valid on dropped items so attention never produces NaN
            token_mask = torch.where(drop_mask.view(b, 1), torch.ones_like(token_mask), token_mask)

        return x, token_mask, pooled


class TimelineEventAndInstrumentEncoder(nn.Module):
    """Encodes per-frame instrument tracks, timed SFX envelopes + stereo pan, vocal timbre, and raw prompt bytes."""

    def __init__(self, cfg: ConditionerConfig, dit_hidden_size: int) -> None:
        super().__init__()
        self.inst_proj = nn.Linear(cfg.num_instruments, dit_hidden_size // 2, bias=False)
        self.sfx_proj = nn.Linear(cfg.num_sfx + 2, dit_hidden_size // 2, bias=False)  # +2 for stereo L/R pan gain
        self.vocal_emb = nn.Embedding(cfg.num_vocal_styles, dit_hidden_size // 2, padding_idx=0)
        self.frame_fuse = nn.Sequential(
            nn.Linear((dit_hidden_size // 2) * 3, dit_hidden_size),
            nn.SiLU(),
            nn.Linear(dit_hidden_size, dit_hidden_size),
        )
        # Raw UTF-8 prompt byte Conv1D encoder (captures novel adjectives outside taxonomy)
        self.byte_emb = nn.Embedding(257, 128, padding_idx=0)  # 0=pad, 1..256 = byte+1
        self.byte_conv = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(256, dit_hidden_size, kernel_size=5, padding=2),
        )
        self.global_fuse = nn.Sequential(
            nn.Linear(dit_hidden_size * 2, dit_hidden_size),
            nn.SiLU(),
            nn.Linear(dit_hidden_size, dit_hidden_size),
        )
        self.null_frame_vec = nn.Parameter(torch.zeros(1, 1, dit_hidden_size))
        self.null_global_vec = nn.Parameter(torch.zeros(1, dit_hidden_size))

    def forward(
        self,
        instrument_multihot: torch.Tensor,  # [B, T, num_instruments]
        sfx_envelope: torch.Tensor,         # [B, T, num_sfx]
        sfx_pan: torch.Tensor,              # [B, T, 2]
        vocal_style_ids: torch.Tensor,      # [B, T]
        prompt_bytes: torch.Tensor,         # [B, L_bytes] int64 in 0..256
        drop_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inst_h = self.inst_proj(instrument_multihot)
        sfx_h = self.sfx_proj(torch.cat([sfx_envelope, sfx_pan], dim=-1))
        voc_h = self.vocal_emb(vocal_style_ids)

        frame_cond = self.frame_fuse(torch.cat([inst_h, sfx_h, voc_h], dim=-1))  # [B, T, D]
        frame_summary = frame_cond.mean(dim=1)  # [B, D]

        b_emb = self.byte_emb(prompt_bytes).transpose(1, 2)  # [B, 128, L]
        b_feat = self.byte_conv(b_emb).mean(dim=-1)  # [B, D]
        global_cond = self.global_fuse(torch.cat([frame_summary, b_feat], dim=-1))

        if drop_mask is not None and drop_mask.any():
            b = frame_cond.shape[0]
            frame_cond = torch.where(drop_mask.view(b, 1, 1), self.null_frame_vec.to(frame_cond.dtype), frame_cond)
            global_cond = torch.where(drop_mask.view(b, 1), self.null_global_vec.to(global_cond.dtype), global_cond)

        return frame_cond, global_cond


class OmniSonicConditioner(nn.Module):
    """Unified zero-pretrained multi-stream conditioner for OmniSonicFlowDiT."""

    def __init__(self, cfg: ConditionerConfig, dit_hidden_size: int) -> None:
        super().__init__()
        self.text_encoder = MultilingualPhonemeByteEncoder(cfg, dit_hidden_size)
        self.timeline_encoder = TimelineEventAndInstrumentEncoder(cfg, dit_hidden_size)

    def forward(
        self,
        token_ids: torch.Tensor,
        token_mask: torch.Tensor,
        lang_ids: torch.Tensor,
        instrument_multihot: torch.Tensor,
        sfx_envelope: torch.Tensor,
        sfx_pan: torch.Tensor,
        vocal_style_ids: torch.Tensor,
        prompt_bytes: torch.Tensor,
        drop_lyrics_mask: torch.Tensor | None = None,
        drop_timeline_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        text_seq, valid_mask, text_pool = self.text_encoder(
            token_ids, token_mask, lang_ids, drop_mask=drop_lyrics_mask
        )
        frame_cond, timeline_pool = self.timeline_encoder(
            instrument_multihot, sfx_envelope, sfx_pan, vocal_style_ids, prompt_bytes, drop_mask=drop_timeline_mask
        )
        return text_seq, valid_mask, frame_cond, text_pool + timeline_pool
