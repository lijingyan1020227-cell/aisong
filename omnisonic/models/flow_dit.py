"""From-scratch OmniSonicFlowDiT (1.2B flagship) with QK-RMSNorm, Proportional 1D RoPE, SwiGLU & AdaLN-Zero."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from omnisonic.config import DiTConfig
from omnisonic.models.conditioners import RMSNorm


class SinusoidalTimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / max(1, half)
        )
        args = x.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.freq_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def _rope_with_positions(
    x: torch.Tensor,
    positions: torch.Tensor,
    base: float = 10000.0,
) -> torch.Tensor:
    # x: [B, H, L, Dh], positions: [L]
    half = x.shape[-1] // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / max(1, half)))
    freqs = torch.outer(positions.float(), inv_freq)  # [L, half]
    cos = freqs.cos().unsqueeze(0).unsqueeze(0).to(x.dtype)
    sin = freqs.sin().unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., :half], x[..., half : half * 2]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if out.shape[-1] < x.shape[-1]:
        out = torch.cat([out, x[..., half * 2 :]], dim=-1)
    return out


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class OmniSonicDiTBlock(nn.Module):
    """Single FSDP-wrappable DiT block: AdaLN-Zero Self-Attn + Proportional-RoPE Cross-Attn + SwiGLU."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_hidden: int,
        ada_bottleneck: int,
        rope_base: float = 10000.0,
        max_align_pos: float = 1024.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.rope_base = rope_base
        self.max_align_pos = max_align_pos

        # Self-Attention
        self.norm1 = RMSNorm(hidden_size)
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.q_norm1 = RMSNorm(self.head_dim)
        self.k_norm1 = RMSNorm(self.head_dim)
        self.proj1 = nn.Linear(hidden_size, hidden_size, bias=False)

        # Cross-Attention (Audio Q <-> Lyric/Text K,V)
        self.norm_cross_q = RMSNorm(hidden_size)
        self.norm_cross_kv = RMSNorm(hidden_size)
        self.cross_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.cross_kv = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.q_norm_c = RMSNorm(self.head_dim)
        self.k_norm_c = RMSNorm(self.head_dim)
        self.cross_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.cross_gate = nn.Parameter(torch.ones(1, 1, hidden_size) * 0.25)

        # MLP
        self.norm2 = RMSNorm(hidden_size)
        self.mlp = SwiGLU(hidden_size, mlp_hidden)

        # Bottlenecked AdaLN-Zero
        self.ada_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, ada_bottleneck),
            nn.SiLU(),
            nn.Linear(ada_bottleneck, 6 * hidden_size),
        )
        self.reset_ada_parameters()

    def reset_ada_parameters(self) -> None:
        nn.init.zeros_(self.ada_mlp[-1].weight)
        nn.init.zeros_(self.ada_mlp[-1].bias)

    def forward(
        self,
        x: torch.Tensor,              # [B, T, D]
        c_global: torch.Tensor,       # [B, D]
        text_seq: torch.Tensor,       # [B, S, D]
        text_mask: torch.Tensor,      # [B, S] bool
    ) -> torch.Tensor:
        b, t, d = x.shape
        s = text_seq.shape[1]

        mods = self.ada_mlp(c_global).unsqueeze(1).chunk(6, dim=-1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods

        # 1. Self-Attention with QK-RMSNorm & 1D RoPE
        h = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        qkv = self.qkv(h).view(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm1(q).transpose(1, 2)
        k = self.k_norm1(k).transpose(1, 2)
        v = v.transpose(1, 2)
        pos_t = torch.arange(t, device=x.device, dtype=torch.float32)
        q = _rope_with_positions(q, pos_t, base=self.rope_base)
        k = _rope_with_positions(k, pos_t, base=self.rope_base)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + gate_msa * self.proj1(attn_out)

        # 2. Cross-Attention with Proportional RoPE alignment
        hq = self.norm_cross_q(x)
        hkv = self.norm_cross_kv(text_seq)
        cq = self.q_norm_c(self.cross_q(hq).view(b, t, self.num_heads, self.head_dim)).transpose(1, 2)
        ckv = self.cross_kv(hkv).view(b, s, 2, self.num_heads, self.head_dim)
        ck, cv = ckv.unbind(dim=2)
        ck = self.k_norm_c(ck).transpose(1, 2)
        cv = cv.transpose(1, 2)

        pos_q = torch.arange(t, device=x.device, dtype=torch.float32) * (self.max_align_pos / max(1, t))
        pos_k = torch.arange(s, device=x.device, dtype=torch.float32) * (self.max_align_pos / max(1, s))
        cq = _rope_with_positions(cq, pos_q, base=self.rope_base)
        ck = _rope_with_positions(ck, pos_k, base=self.rope_base)

        cross_mask = text_mask[:, None, None, :].expand(b, 1, t, s)
        c_out = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=cross_mask, is_causal=False)
        c_out = c_out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.cross_gate * self.cross_proj(c_out)

        # 3. SwiGLU MLP with AdaLN-Zero
        hm = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.mlp(hm)
        return x


class OmniSonicFlowDiT(nn.Module):
    """From-scratch 1-Rectified Flow Diffusion Transformer for 44.1kHz Stereo Music."""

    def __init__(self, cfg: DiTConfig, latent_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.latent_dim = latent_dim
        self.use_checkpoint: bool = False
        d = cfg.hidden_size

        self.in_conv = nn.Conv1d(latent_dim, d, kernel_size=3, padding=1)
        self.time_embed = SinusoidalTimestepEmbedder(d)
        self.dur_embed = SinusoidalTimestepEmbedder(d)
        self.bpm_embed = SinusoidalTimestepEmbedder(d)

        self.blocks = nn.ModuleList(
            [
                OmniSonicDiTBlock(
                    hidden_size=d,
                    num_heads=cfg.num_heads,
                    mlp_hidden=cfg.intermediate_size,
                    ada_bottleneck=cfg.ada_bottleneck,
                    rope_base=cfg.rope_base,
                    max_align_pos=cfg.max_align_pos,
                )
                for _ in range(cfg.depth)
            ]
        )

        self.final_norm = RMSNorm(d)
        self.final_ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d, 2 * d),
        )
        self.out_proj = nn.Linear(d, latent_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        z_t: torch.Tensor,            # [B, C_z, T]
        t: torch.Tensor,              # [B] in [0, 1]
        duration_sec: torch.Tensor,   # [B]
        bpm: torch.Tensor,            # [B]
        text_seq: torch.Tensor,       # [B, S, D]
        text_mask: torch.Tensor,      # [B, S] bool
        frame_cond: torch.Tensor,     # [B, T, D]
        global_cond: torch.Tensor,    # [B, D]
    ) -> torch.Tensor:
        # [B, C_z, T] -> [B, T, D]
        x = self.in_conv(z_t).transpose(1, 2) + frame_cond
        c_global = (
            self.time_embed(t * 1000.0)
            + self.dur_embed(duration_sec)
            + self.bpm_embed(bpm)
            + global_cond
        )

        for block in self.blocks:
            if self.training and self.use_checkpoint:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, c_global, text_seq, text_mask, use_reentrant=False
                )
            else:
                x = block(x, c_global, text_seq, text_mask)

        shift, scale = self.final_ada(c_global).unsqueeze(1).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        v_pred = self.out_proj(x).transpose(1, 2)  # [B, C_z, T]
        return v_pred
