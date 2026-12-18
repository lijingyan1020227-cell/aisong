"""From-scratch causal Transformer (ComposerGPT) with scale-aware decoding -> MultiTrackArrangement."""

from __future__ import annotations

import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from omnisonic.conditioners_utils.prompt_parser import ParsedSongSpec
from omnisonic.data.symbolic_corpus import (
    BAR_ID,
    BOS_ID,
    CHORD_NAMES,
    CHORD_OFFSET,
    CHORD_TRIADS,
    DUR_OFFSET,
    EOS_ID,
    GENRES,
    NOTE_OFFSET,
    POS_OFFSET,
    ROOT_OFFSET,
    SCALE_NAMES,
    SCALES,
    SECTION_OFFSET,
    SECTIONS,
    TRACK_OFFSET,
    TRACKS,
    VEL_OFFSET,
    VOCAB_SIZE,
    MultiTrackArrangement,
    NoteEvent,
    genre_token,
    root_token,
    scale_token,
    tempo_token,
)
from omnisonic.models.conditioners import RMSNorm
from omnisonic.models.flow_dit import SwiGLU, _rope_with_positions


class _CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_rope_len: int = 1024) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        mlp_h = ((int(round(d_model * 2.6667)) + 63) // 64) * 64
        self.mlp = SwiGLU(d_model, mlp_h)

        half = self.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / max(1, half)))
        pos = torch.arange(max_rope_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_table", freqs.cos(), persistent=False)
        self.register_buffer("sin_table", freqs.sin(), persistent=False)

    def _apply_rope(self, x: torch.Tensor, pos_offset: int) -> torch.Tensor:
        s = x.shape[2]
        end_pos = pos_offset + s
        if end_pos <= self.cos_table.shape[0]:
            half = self.head_dim // 2
            cos = self.cos_table[pos_offset:end_pos].unsqueeze(0).unsqueeze(0).to(x.dtype)
            sin = self.sin_table[pos_offset:end_pos].unsqueeze(0).unsqueeze(0).to(x.dtype)
            x1, x2 = x[..., :half], x[..., half : half * 2]
            return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        pos = torch.arange(pos_offset, end_pos, device=x.device, dtype=torch.float32)
        return _rope_with_positions(x, pos)

    def forward_step(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q = self._apply_rope(q, pos_offset)
        k = self._apply_rope(k, pos_offset)
        if kv_cache is not None:
            k_buf, v_buf = kv_cache
            end_pos = pos_offset + s
            if end_pos <= k_buf.shape[2]:
                k_buf[:, :, pos_offset:end_pos] = k
                v_buf[:, :, pos_offset:end_pos] = v
                k = k_buf[:, :, :end_pos]
                v = v_buf[:, :, :end_pos]
                new_cache = (k_buf, v_buf)
            else:
                k = torch.cat([k_buf[:, :, :pos_offset], k], dim=2)
                v = torch.cat([v_buf[:, :, :pos_offset], v], dim=2)
                new_cache = (k, v)
        else:
            new_cache = (k, v)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=(s > 1))
        x = x + self.proj(out.transpose(1, 2).contiguous().view(b, s, d))
        x = x + self.mlp(self.norm2(x))
        return x, new_cache

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_step(x, kv_cache=None, pos_offset=0)
        return out


class ComposerGPT(nn.Module):
    """~26M parameter from-scratch multi-track symbolic song composer."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 512, n_layers: int = 8, n_heads: int = 8) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_CausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.tok_emb(input_ids)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            c = kv_caches[idx] if kv_caches is not None else None
            x, nc = blk.forward_step(x, kv_cache=c, pos_offset=pos_offset)
            new_caches.append(nc)
        return self.head(self.norm(x)), new_caches

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_cache(input_ids, kv_caches=None, pos_offset=0)
        return logits

    @torch.no_grad()
    def generate_tokens(
        self,
        genre: str,
        scale: str,
        root_pc: int,
        bpm: float,
        max_new_tokens: int = 720,
        temperature: float = 0.85,
        top_p: float = 0.92,
        seed: int | None = None,
    ) -> list[int]:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(int(seed))

        prompt = [
            BOS_ID,
            genre_token(genre),
            scale_token(scale),
            root_token(root_pc),
            tempo_token(bpm),
        ]
        seq = list(prompt)
        scale_iv = set(SCALES.get(scale, SCALES["minor"]))
        inst_pitch_mask = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)
        vocal_pitch_mask = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)
        for midi in range(36, 96):
            if ((midi - root_pc) % 12) in scale_iv:
                inst_pitch_mask[NOTE_OFFSET + midi] = True
                if 57 <= midi <= 76:
                    vocal_pitch_mask[NOTE_OFFSET + midi] = True
        has_inst_mask = bool(inst_pitch_mask.any().item())
        has_vocal_mask = bool(vocal_pitch_mask.any().item())
        if not has_vocal_mask:
            vocal_pitch_mask = inst_pitch_mask
            has_vocal_mask = has_inst_mask

        cur_track = "lead1"
        expect_pitch = False

        # Preallocate static KV buffers once to avoid repeated torch.cat reallocations
        max_seq = len(prompt) + max_new_tokens + 2
        kv_caches = [
            (
                torch.empty(1, blk.n_heads, max_seq, blk.head_dim, device=device, dtype=dtype),
                torch.empty(1, blk.n_heads, max_seq, blk.head_dim, device=device, dtype=dtype),
            )
            for blk in self.blocks
        ]

        inp = torch.tensor([prompt], dtype=torch.long, device=device)
        logits_seq, kv_caches = self.forward_with_cache(inp, kv_caches=kv_caches, pos_offset=0)
        logits = logits_seq[0, -1, :].float()
        pos_offset = len(prompt)
        next_inp: torch.Tensor | None = None

        for step in range(max_new_tokens):
            if step > 0 and next_inp is not None:
                logits_seq, kv_caches = self.forward_with_cache(next_inp, kv_caches=kv_caches, pos_offset=pos_offset)
                logits = logits_seq[0, -1, :].float()
                pos_offset += 1

            # Constrain pitched NOTE tokens to scale (and human singing range for vocals)
            if expect_pitch and cur_track != "drums":
                if cur_track == "vocal" and has_vocal_mask:
                    logits = logits.masked_fill(~vocal_pitch_mask, float("-inf"))
                elif cur_track != "vocal" and has_inst_mask:
                    logits = logits.masked_fill(~inst_pitch_mask, float("-inf"))

            logits = logits / max(0.2, temperature)
            probs = F.softmax(logits, dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_p, dim=-1)
            keep = cdf <= top_p
            keep[0] = True
            filtered_p = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
            filtered_p = filtered_p / filtered_p.sum().clamp(min=1e-8)
            choice = torch.multinomial(filtered_p, 1, generator=gen)
            tok_t = sorted_idx[choice]
            next_inp = tok_t.view(1, 1)
            tok = int(tok_t.item())

            seq.append(tok)
            if TRACK_OFFSET <= tok < TRACK_OFFSET + len(TRACKS):
                cur_track = TRACKS[tok - TRACK_OFFSET]
                expect_pitch = False
            elif POS_OFFSET <= tok < POS_OFFSET + 16:
                expect_pitch = True
            else:
                expect_pitch = False

            if tok == EOS_ID:
                break
        return seq

    @torch.no_grad()
    def generate_tokens_batch(
        self,
        prompts: torch.Tensor,  # [B, P]
        max_new_tokens: int = 360,
        temperature: float = 0.90,
        top_p: float = 0.92,
    ) -> torch.Tensor:
        """Pure-GPU batched KV-cache rollout [B, P + max_new_tokens] for fast GRPO RL rollouts."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        prompts = prompts.to(device)
        b, p_len = prompts.shape
        max_seq = p_len + max_new_tokens + 2
        kv_caches = [
            (
                torch.empty(b, blk.n_heads, max_seq, blk.head_dim, device=device, dtype=dtype),
                torch.empty(b, blk.n_heads, max_seq, blk.head_dim, device=device, dtype=dtype),
            )
            for blk in self.blocks
        ]
        out_tokens = torch.empty((b, p_len + max_new_tokens), dtype=torch.long, device=device)
        out_tokens[:, :p_len] = prompts

        logits_seq, kv_caches = self.forward_with_cache(prompts, kv_caches=kv_caches, pos_offset=0)
        logits = logits_seq[:, -1, :].float()
        pos_offset = p_len
        next_inp: torch.Tensor | None = None

        for step in range(max_new_tokens):
            if step > 0 and next_inp is not None:
                logits_seq, kv_caches = self.forward_with_cache(next_inp, kv_caches=kv_caches, pos_offset=pos_offset)
                logits = logits_seq[:, -1, :].float()
                pos_offset += 1
            probs = F.softmax(logits / max(0.2, temperature), dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
            cdf = torch.cumsum(sorted_p, dim=-1)
            keep = cdf <= top_p
            keep[:, 0] = True
            filtered_p = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
            filtered_p = filtered_p / filtered_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            choice = torch.multinomial(filtered_p, 1)
            next_inp = torch.gather(sorted_idx, 1, choice)  # [B, 1]
            out_tokens[:, p_len + step] = next_inp.squeeze(1)

        return out_tokens


def _infer_genre_and_scale(spec: ParsedSongSpec) -> tuple[str, str]:
    p = spec.raw_prompt.lower()
    # Match high-energy modern genres BEFORE fusion instruments (e.g. "燃系搖滾 + 古箏" -> anime_rock)
    if any(k in p for k in ("日系", "動漫", "燃系", "anime")):
        genre, def_scale = "anime_rock", "minor"
    elif any(k in p for k in ("搖滾", "rock", "金屬", "metal", "拔刀")):
        genre, def_scale = "rock", "minor"
    elif any(k in p for k in ("電音", "edm", "cyber", "賽博")):
        genre, def_scale = "edm", "minor"
    elif any(k in p for k in ("古風", "中國風", "武俠", "國風", "古箏", "二胡", "琵琶", "尺八")):
        genre, def_scale = "ancient_cn", "pentatonic_minor"
    elif any(k in p for k in ("交響", "史詩", "orchestra", "epic")):
        genre, def_scale = "orchestral", "harmonic_minor"
    elif any(k in p for k in ("抒情", "ballad", "慢歌", "民謠", "治癒")):
        genre, def_scale = "ballad", "minor"
    else:
        genre, def_scale = "pop", "major"

    scale = spec.target_scale or def_scale
    return genre, scale


_SECTION_EIGHT_BAR_PROGS: dict[str, dict[str, list[str]]] = {
    "anime_rock": {
        "Verse": ["vi", "IV", "I", "V", "vi", "iii", "IV", "V"],
        "PreChorus": ["IV", "V", "iii", "vi", "ii", "V", "IV", "V"],
        "Chorus": ["VI", "VII", "v", "vi", "VI", "VII", "III", "V"],
    },
    "rock": {
        "Verse": ["i", "VII", "VI", "VII", "i", "iv", "VI", "v"],
        "PreChorus": ["iv", "i", "VI", "V", "iv", "VII", "VI", "V"],
        "Chorus": ["i", "VI", "III", "VII", "i", "iv", "VI", "V"],
    },
    "pop": {
        "Verse": ["I", "V", "vi", "iii", "IV", "I", "ii", "V"],
        "PreChorus": ["IV", "V", "iii", "vi", "ii", "IV", "V", "V"],
        "Chorus": ["I", "V", "vi", "IV", "IV", "I", "ii", "V"],
    },
    "ballad": {
        "Verse": ["i", "iv", "VII", "III", "VI", "ii", "V", "i"],
        "PreChorus": ["iv", "VII", "III", "VI", "ii", "iv", "V", "V"],
        "Chorus": ["VI", "VII", "i", "III", "iv", "i", "VI", "V"],
    },
    "ancient_cn": {
        "Verse": ["i", "VI", "III", "VII", "i", "iv", "VI", "v"],
        "PreChorus": ["iv", "i", "VI", "v", "III", "VI", "iv", "v"],
        "Chorus": ["VI", "VII", "i", "III", "iv", "i", "VI", "V"],
    },
    "orchestral": {
        "Verse": ["i", "VI", "iv", "V", "i", "III", "VI", "V"],
        "PreChorus": ["iv", "VI", "ii", "V", "III", "VI", "iv", "V"],
        "Chorus": ["i", "VI", "iv", "V", "III", "VII", "VI", "V"],
    },
    "edm": {
        "Verse": ["i", "VI", "III", "VII", "i", "v", "VI", "VII"],
        "PreChorus": ["iv", "VI", "III", "VII", "iv", "VI", "v", "V"],
        "Chorus": ["VI", "VII", "i", "III", "VI", "VII", "i", "V"],
    },
}


def _build_genre_bar_drums(
    drum_style: str,
    genre: str,
    sec_name: str,
    b_idx: int,
    rep_count: int,
) -> list[NoteEvent]:
    """Synthesizes genre-matched, non-monotonous MIDI drum events."""
    if drum_style == "none":
        return []
    style = drum_style if drum_style != "auto" else (
        "ancient_perc" if genre == "ancient_cn" else (
            "edm_club" if genre == "edm" else (
                "orchestral" if genre == "orchestral" else (
                    "ballad_soft" if genre == "ballad" else ("rock" if genre in ("rock", "anime_rock") else "acoustic")
                )
            )
        )
    )
    b0 = b_idx * 4.0
    evs: list[NoteEvent] = []

    def _add(st: float, dur: float, pitch: int, vel: int) -> None:
        evs.append(NoteEvent("drums", b0 + st, dur, pitch, max(30, min(127, vel)), sec_name))

    if sec_name == "Intro":
        if style == "ancient_perc":
            _add(0.0, 0.75, 41, 78)
            _add(2.0, 0.5, 37, 68)
            _add(3.5, 0.5, 43, 82)
        elif style in ("ballad_soft", "jazz_swing"):
            _add(0.0, 0.5, 51, 68)
            _add(2.0, 0.5, 37, 62)
        else:
            _add(0.0, 0.5, 49, 98)
            _add(0.0, 0.5, 36, 98)
            _add(2.0, 0.5, 36, 92)
            _add(3.5, 0.25, 38, 96)
            _add(3.75, 0.25, 43, 102)
        return evs

    if sec_name == "Outro":
        _add(0.0, 1.0, 49 if style != "ancient_perc" else 51, 76)
        _add(0.0, 0.5, 41 if style == "ancient_perc" else 36, 72)
        return evs

    is_turn = (rep_count % 4 == 3)
    if style == "ancient_perc":
        k_vel = 88 if sec_name == "Chorus" else 68
        _add(0.0, 0.75, 41, k_vel)
        _add(2.0, 0.75, 43, k_vel - 6)
        if sec_name in ("PreChorus", "Chorus"):
            _add(1.5, 0.25, 37, 64)
            _add(3.0, 0.5, 45, k_vel - 4)
            _add(3.5, 0.5, 37, 68)
        if sec_name == "Chorus" and rep_count == 0:
            _add(0.0, 1.0, 49, 86)
    elif style == "jazz_swing":
        for bt in (0.0, 1.0, 1.67, 2.0, 3.0, 3.67):
            _add(bt, 0.3, 51, 74 if sec_name == "Chorus" else 62)
        for bt in (1.0, 3.0):
            _add(bt, 0.25, 44, 68)
        _add(0.0, 0.5, 36, 62)
        _add(2.0, 0.5, 36, 58)
        _add(1.5, 0.25, 37 if sec_name == "Verse" else 38, 60)
        _add(3.33, 0.25, 37 if sec_name == "Verse" else 38, 64)
    elif style == "ballad_soft":
        _add(0.0, 0.5, 36, 74 if sec_name == "Chorus" else 60)
        _add(2.25, 0.5, 36, 68 if sec_name == "Chorus" else 56)
        sn = 37 if sec_name == "Verse" else 38
        _add(1.0, 0.3, sn, 64 if sec_name == "Verse" else 80)
        _add(3.0, 0.3, sn, 68 if sec_name == "Verse" else 84)
        for bt in (0.0, 1.0, 2.0, 3.0) if sec_name == "Verse" else (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
            _add(bt, 0.2, 42, 48 if sec_name == "Verse" else 60)
    elif style == "trap_808":
        for bt in (0.0, 0.75, 2.5, 3.25):
            _add(bt, 0.4, 36, 98)
        _add(2.0, 0.4, 38, 102)
        for h_i in range(8):
            _add(h_i * 0.5, 0.18, 42, 68)
        if rep_count % 2 == 1:
            for r_i in range(4):
                _add(3.25 + r_i * 0.18, 0.15, 42, 74)
    elif style == "edm_club":
        for bt in (0.0, 1.0, 2.0, 3.0):
            _add(bt, 0.4, 36, 108 if sec_name == "Chorus" else 92)
            _add(bt + 0.5, 0.3, 46 if sec_name == "Chorus" else 42, 76)
        if sec_name in ("PreChorus", "Chorus"):
            _add(1.0, 0.3, 39, 96)
            _add(3.0, 0.3, 39, 96)
        if sec_name == "PreChorus" and is_turn:
            for r_i in range(4):
                _add(2.0 + r_i * 0.5, 0.25, 38, 84 + r_i * 8)
    elif style == "orchestral":
        _add(0.0, 1.0, 41, 96 if sec_name == "Chorus" else 74)
        _add(2.0, 1.0, 43, 86 if sec_name == "Chorus" else 68)
        if sec_name == "Chorus" and rep_count % 2 == 0:
            _add(0.0, 1.5, 49, 92)
    else:
        if sec_name == "Chorus" and rep_count == 0:
            _add(0.0, 0.8, 49, 102)
        k_pats = ([0.0, 0.75, 1.5, 2.0, 2.5], [0.0, 1.5, 2.0, 3.5]) if sec_name == "Chorus" else ([0.0, 1.5, 2.0], [0.0, 1.75, 2.0])
        for kt in k_pats[rep_count % 2]:
            _add(kt, 0.4, 36, 98 if sec_name == "Chorus" else 82)
        _add(1.0, 0.3, 38, 96 if sec_name == "Chorus" else 80)
        _add(3.0, 0.3, 38, 100 if sec_name == "Chorus" else 84)
        hat_n = 46 if sec_name == "Chorus" else 42
        for h_i in range(8):
            _add(h_i * 0.5, 0.2, hat_n, 72 if h_i % 2 == 0 else 56)
        if is_turn and sec_name in ("PreChorus", "Chorus"):
            for f_i, dp in enumerate((38, 45, 43, 38)):
                _add(3.0 + f_i * 0.25, 0.22, dp, 84 + f_i * 7)
    return evs


def tokens_to_arrangement(
    tokens: list[int],
    genre: str,
    scale: str,
    root_pc: int,
    bpm: float,
    target_duration_sec: float,
    drum_style: str = "auto",
    melody_character: str = "balanced",
) -> MultiTrackArrangement:
    raw_bars: list[tuple[str, str, list[NoteEvent]]] = []
    cur_sec = "Verse"
    cur_chord = "i"
    cur_track = "lead1"
    bar_events: list[NoteEvent] = []
    in_bar = False

    i = 0
    while i < len(tokens):
        t = tokens[i]
        if SECTION_OFFSET <= t < SECTION_OFFSET + len(SECTIONS):
            cur_sec = SECTIONS[t - SECTION_OFFSET]
        elif t == BAR_ID:
            if in_bar and bar_events:
                raw_bars.append((cur_sec, cur_chord, bar_events))
            in_bar = True
            bar_events = []
        elif CHORD_OFFSET <= t < CHORD_OFFSET + len(CHORD_NAMES):
            cur_chord = CHORD_NAMES[t - CHORD_OFFSET]
        elif TRACK_OFFSET <= t < TRACK_OFFSET + len(TRACKS):
            cur_track = TRACKS[t - TRACK_OFFSET]
        elif POS_OFFSET <= t < POS_OFFSET + 16:
            pos = t - POS_OFFSET
            if i + 3 < len(tokens):
                n_tok, d_tok, v_tok = tokens[i + 1], tokens[i + 2], tokens[i + 3]
                if (
                    NOTE_OFFSET <= n_tok < NOTE_OFFSET + 128
                    and DUR_OFFSET <= d_tok < DUR_OFFSET + 16
                    and VEL_OFFSET <= v_tok < VEL_OFFSET + 8
                ):
                    pitch = n_tok - NOTE_OFFSET
                    dur_beats = ((d_tok - DUR_OFFSET) + 1) * 0.25
                    vel = min(127, max(28, ((v_tok - VEL_OFFSET) + 1) * 15))
                    bar_events.append(
                        NoteEvent(
                            track=cur_track,
                            start_beat=pos * 0.25,
                            duration_beats=dur_beats,
                            midi_pitch=pitch,
                            velocity=vel,
                            section=cur_sec,
                        )
                    )
                    i += 4
                    continue
        i += 1
    if in_bar and bar_events:
        raw_bars.append((cur_sec, cur_chord, bar_events))

    # Fallback if generated sequence had fewer than 4 bars
    if len(raw_bars) < 4:
        from omnisonic.data.symbolic_corpus import generate_training_song_tokens

        return tokens_to_arrangement(
            generate_training_song_tokens(random.Random(42)),
            genre,
            scale,
            root_pc,
            bpm,
            target_duration_sec,
        )

    # Expand/tile ONE dramatic song arc proportional to bars_needed (no 2-second flickering loops!)
    beats_needed = max(8.0, target_duration_sec * (bpm / 60.0))
    bars_needed = max(4, int(math.ceil(beats_needed / 4.0)))

    # Filter vocal section pools strictly to bars WITH active singing (>= 3 vocal notes) so Verse/Chorus never drop silent!
    scale_iv = SCALES.get(scale, SCALES["minor"])
    scale_notes_vox = [m for m in range(59, 73) if ((m - root_pc) % 12) in scale_iv] or list(range(59, 73))

    def _ensure_vocal_bar(b: tuple[str, str, list[NoteEvent]], sec_tag: str, variant: int) -> tuple[str, str, list[NoteEvent]]:
        _, ch, evs = b
        v_evs = [e for e in evs if e.track == "vocal"]
        if len(v_evs) >= 3:
            return b
        # Synthesize expressive >=0.75-beat vocal phrase notes in natural studio register
        pats = [
            [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (3.0, 1.0)],
            [(0.0, 1.0), (1.0, 0.75), (1.75, 1.0), (2.75, 1.0)],
        ]
        pat = pats[variant % len(pats)]
        base_i = min(max(0, len(scale_notes_vox) - 4), 2 if sec_tag == "Chorus" else 0)
        synth_v = [
            NoteEvent("vocal", st, dur, scale_notes_vox[max(0, min(len(scale_notes_vox) - 1, base_i + (k % 3)))], 106 if sec_tag == "Chorus" else 90, sec_tag)
            for k, (st, dur) in enumerate(pat)
        ]
        keep = [e for e in evs if e.track != "vocal"] + synth_v
        return (sec_tag, ch, keep)

    raw_vocal_bars = [b for b in raw_bars if sum(1 for e in b[2] if e.track == "vocal") >= 3]
    verse_pool = [b for b in raw_bars if b[0] == "Verse" and sum(1 for e in b[2] if e.track == "vocal") >= 3] or raw_vocal_bars[:2] or [_ensure_vocal_bar(raw_bars[0], "Verse", 0)]
    pre_pool = [b for b in raw_bars if b[0] == "PreChorus" and sum(1 for e in b[2] if e.track == "vocal") >= 3] or verse_pool[:1]
    chorus_pool = [b for b in raw_bars if b[0] == "Chorus" and sum(1 for e in b[2] if e.track == "vocal") >= 3] or raw_vocal_bars[-2:] or [_ensure_vocal_bar(raw_bars[-1], "Chorus", 1)]
    intro_pool = [b for b in raw_bars if b[0] == "Intro"] or raw_bars[:1]
    outro_pool = [b for b in raw_bars if b[0] == "Outro"] or raw_bars[-1:]

    sec_progs = _SECTION_EIGHT_BAR_PROGS.get(genre, _SECTION_EIGHT_BAR_PROGS["pop"])

    def _tile(pool: list[tuple[str, str, list[NoteEvent]]], count: int, sec_label: str) -> list[tuple[str, str, list[NoteEvent]]]:
        prog_seq = sec_progs.get(sec_label if sec_label in sec_progs else "Verse", ["i", "VI", "III", "VII"])
        out_b = []
        for idx in range(count):
            _, _, evs = pool[idx % len(pool)]
            ch = prog_seq[idx % len(prog_seq)]
            filtered_evs = [e for e in evs if not (sec_label in ("Intro", "Outro") and e.track == "vocal")]
            out_b.append((sec_label, ch, filtered_evs))
        return out_b

    arranged_bars: list[tuple[str, str, list[NoteEvent]]] = []
    if bars_needed <= 6:
        arranged_bars.extend(_tile(intro_pool, 1, "Intro"))
        arranged_bars.extend(_tile(verse_pool, max(1, bars_needed - 3), "Verse"))
        arranged_bars.extend(_tile(chorus_pool, 2, "Chorus"))
    else:
        # Compact 1-bar intro so vocals ignite promptly at ~1.9s (124 BPM) / ~2.5s (96 BPM)
        n_intro = 1 if bars_needed <= 30 else 2
        n_outro = 1
        n_verse = max(4, round(bars_needed * 0.34))
        n_pre = max(2, round(bars_needed * 0.14))
        n_chorus = max(4, bars_needed - n_intro - n_verse - n_pre - n_outro)
        used = n_intro + n_verse + n_pre + n_chorus + n_outro
        if used > bars_needed and n_verse > 4:
            n_verse = max(4, n_verse - (used - bars_needed))

        arranged_bars.extend(_tile(intro_pool, n_intro, "Intro"))
        arranged_bars.extend(_tile(verse_pool, n_verse, "Verse"))
        arranged_bars.extend(_tile(pre_pool, n_pre, "PreChorus"))
        arranged_bars.extend(_tile(chorus_pool, n_chorus, "Chorus"))
        arranged_bars.extend(_tile(outro_pool, n_outro, "Outro"))
        arranged_bars = arranged_bars[:bars_needed]

    all_events: list[NoteEvent] = []
    chords_per_bar: list[str] = []
    section_bars: list[tuple[str, int, int]] = []
    prev_sec = None
    sec_start = 0

    seen_sec_bars: dict[str, int] = {}
    prev_chord_center = 60.0
    last_vox_pitch: int | None = None
    last_vox_repeats = 0

    def _shift_in_scale(p_val: int, deg_shift: int, lo_b: int, hi_b: int) -> int:
        scale_pitches = [m for m in range(lo_b, hi_b + 1) if ((m - root_pc) % 12) in scale_iv]
        if not scale_pitches:
            return max(lo_b, min(hi_b, p_val))
        nearest_i = min(range(len(scale_pitches)), key=lambda i: abs(scale_pitches[i] - p_val))
        tgt_i = max(0, min(len(scale_pitches) - 1, nearest_i + deg_shift))
        return scale_pitches[tgt_i]

    def _snap_to_pcs(p_val: int, pcs: list[int], lo_b: int, hi_b: int) -> int:
        cands = [m for m in range(lo_b, hi_b + 1) if (m % 12) in pcs]
        if not cands:
            return _shift_in_scale(p_val, 0, lo_b, hi_b)
        return min(cands, key=lambda m: abs(m - p_val))

    for b_idx, (sec_name, chord_name, evs) in enumerate(arranged_bars):
        rep_count = seen_sec_bars.get(sec_name, 0)
        seen_sec_bars[sec_name] = rep_count + 1
        chords_per_bar.append(chord_name)
        if sec_name != prev_sec:
            if prev_sec is not None:
                section_bars.append((prev_sec, sec_start, b_idx))
            prev_sec = sec_name
            sec_start = b_idx
        phrase_step = rep_count % 4

        # Bar-locked chord degree pitch classes & bass root (fixes static 1-chord droning!)
        triad = CHORD_TRIADS.get(chord_name, (0, 3, 7))
        chord_pcs = [(root_pc + iv) % 12 for iv in triad]
        bass_root = 36 + chord_pcs[0]
        while bass_root < 33:
            bass_root += 12
        while bass_root > 45:
            bass_root -= 12
        bass_5th = bass_root + 7 if (bass_root + 7) <= 50 else bass_root - 5

        # Voice-led 3-note chord voicing closest to previous bar's center
        best_voicing: list[int] = []
        best_cost = 1e9
        for r_oct in (48, 60):
            root_c = r_oct + chord_pcs[0]
            for inv in (0, 1, 2):
                cand_v = []
                for idx_pc, pc in enumerate(chord_pcs):
                    p_v = 48 + pc
                    while p_v < 52:
                        p_v += 12
                    if idx_pc < inv:
                        p_v += 12
                    while p_v > 68:
                        p_v -= 12
                    cand_v.append(p_v)
                cand_v = sorted(set(cand_v))
                if len(cand_v) < 3:
                    cand_v = [max(52, min(68, root_c)), max(52, min(68, root_c + 4)), max(52, min(68, root_c + 7))]
                avg_c = sum(cand_v) / float(len(cand_v))
                cost = abs(avg_c - prev_chord_center)
                if cost < best_cost:
                    best_cost = cost
                    best_voicing = cand_v
        if best_voicing:
            prev_chord_center = sum(best_voicing) / float(len(best_voicing))

        # Rebuild bass & voice-led chords strictly on this bar's harmony
        bass_pat = (
            [(0.0, 0.5, bass_root), (0.5, 0.5, bass_root + 12), (1.0, 0.5, bass_root), (1.5, 0.5, bass_root),
             (2.0, 0.5, bass_root), (2.5, 0.5, bass_root + 12), (3.0, 0.5, bass_root), (3.5, 0.5, bass_5th)]
            if (sec_name == "Chorus" and genre in ("rock", "anime_rock", "edm"))
            else [(0.0, 0.75, bass_root), (1.5, 0.5, bass_root), (2.0, 0.75, bass_root), (3.0, 0.75, bass_5th)]
        )
        for st_b, dur_b, b_p in bass_pat:
            all_events.append(
                NoteEvent("bass", b_idx * 4.0 + st_b, dur_b, b_p, 102 if sec_name == "Chorus" else 82, sec_name)
            )

        chord_beats = [0.0, 1.0, 2.0, 3.0] if (sec_name == "Chorus" and genre in ("rock", "anime_rock")) else [0.0, 2.0]
        chord_dur = 1.0 if len(chord_beats) == 4 else 2.0
        for st_c in chord_beats:
            for p_c in best_voicing:
                all_events.append(
                    NoteEvent("chords", b_idx * 4.0 + st_c, chord_dur, p_c, 92 if sec_name == "Chorus" else 74, sec_name)
                )

        # Render genre-matched drum groove directly from spec drum_style
        all_events.extend(_build_genre_bar_drums(drum_style, genre, sec_name, b_idx, rep_count))

        # Keep lead1 ACTIVE across ALL sections & evolve it across a 4-bar developmental arc (zero repetitive looping!)
        if not any(e.track == "lead1" for e in evs):
            synth_l1 = [
                NoteEvent("lead1", p_b, 0.5, 64 + (k % 3) * 2, 86 if sec_name == "Chorus" else 74, sec_name)
                for k, p_b in enumerate((0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5))
            ]
            evs = list(evs) + synth_l1
        if not any(e.track == "lead2" for e in evs) and sec_name != "Intro":
            evs = list(evs) + [
                NoteEvent("lead2", 0.0, 2.0, 55, 72, sec_name),
                NoteEvent("lead2", 2.0, 2.0, 57, 74, sec_name),
            ]

        for ev in sorted(evs, key=lambda e: e.start_beat):
            if ev.track in ("bass", "chords", "drums"):
                continue
            pitch = ev.midi_pitch
            dur_b = ev.duration_beats
            vel_b = ev.velocity
            if ev.track == "lead2":
                step_l2 = (1 if phrase_step == 1 else (2 if phrase_step == 2 else (-1 if phrase_step == 3 else 0)))
                pitch = _shift_in_scale(_snap_to_pcs(pitch, chord_pcs, 48, 65), step_l2, 48, 65)
            elif ev.track == "lead1":
                deg_seq = [0, 2, -1, 1][phrase_step]
                leap_b = 2 if (melody_character in ("energetic_leap", "bouncy_pop") and sec_name == "Chorus") else 0
                is_strong = abs(ev.start_beat - round(ev.start_beat)) < 0.08
                if is_strong:
                    base_strong = _snap_to_pcs(pitch + leap_b, chord_pcs, 56, 77)
                    pitch = _shift_in_scale(base_strong, 1 if phrase_step == 2 else 0, 56, 77)
                else:
                    pitch = _shift_in_scale(pitch + leap_b, deg_seq, 56, 77)
                vel_b = max(62, min(110, vel_b + (8 if sec_name == "Chorus" else -4)))
            elif ev.track == "vocal":
                lo_b, hi_b = (59, 68) if sec_name == "Verse" else ((61, 70) if sec_name == "PreChorus" else (63, 72))
                if phrase_step == 1 and ev.start_beat >= 1.5:
                    pitch = _shift_in_scale(pitch, 1, lo_b, hi_b)
                elif phrase_step == 2:
                    pitch = _shift_in_scale(pitch, 2, lo_b, hi_b)
                elif phrase_step == 3:
                    pitch = _shift_in_scale(pitch, -1 if ev.start_beat >= 2.0 else 0, lo_b, hi_b)
                else:
                    pitch = _shift_in_scale(pitch, 0, lo_b, hi_b)
                if ev.start_beat in (0.0, 2.0):
                    chord_cand = _snap_to_pcs(pitch, chord_pcs, lo_b, hi_b)
                    if abs(chord_cand - pitch) <= 2:
                        pitch = chord_cand
                if last_vox_pitch is not None:
                    if abs(pitch - last_vox_pitch) > 5:
                        near_v = [m for m in range(lo_b, hi_b + 1) if ((m - root_pc) % 12) in scale_iv and abs(m - last_vox_pitch) <= 5]
                        if near_v:
                            pitch = min(near_v, key=lambda m: abs(m - pitch))
                    if pitch == last_vox_pitch:
                        last_vox_repeats += 1
                        if last_vox_repeats >= 2:
                            pitch = _shift_in_scale(pitch, 1 if pitch <= hi_b - 2 else -1, lo_b, hi_b)
                            last_vox_repeats = 0
                    else:
                        last_vox_repeats = 0
                last_vox_pitch = pitch

            all_events.append(
                NoteEvent(
                    track=ev.track,
                    start_beat=b_idx * 4.0 + ev.start_beat,
                    duration_beats=dur_b,
                    midi_pitch=pitch,
                    velocity=vel_b,
                    section=sec_name,
                )
            )
    if prev_sec is not None:
        section_bars.append((prev_sec, sec_start, len(arranged_bars)))

    return MultiTrackArrangement(
        genre=genre,
        scale=scale,
        root_pc=root_pc,
        bpm=bpm,
        total_bars=len(arranged_bars),
        section_bars=section_bars,
        chords_per_bar=chords_per_bar,
        events=all_events,
    )


_ARR_CACHE: dict[tuple, MultiTrackArrangement] = {}


def _clone_arrangement(arr: MultiTrackArrangement) -> MultiTrackArrangement:
    return MultiTrackArrangement(
        genre=arr.genre,
        scale=arr.scale,
        root_pc=arr.root_pc,
        bpm=arr.bpm,
        total_bars=arr.total_bars,
        section_bars=list(arr.section_bars),
        chords_per_bar=list(arr.chords_per_bar),
        events=[
            NoteEvent(
                track=e.track,
                start_beat=e.start_beat,
                duration_beats=e.duration_beats,
                midi_pitch=e.midi_pitch,
                velocity=e.velocity,
                section=e.section,
            )
            for e in arr.events
        ],
    )


def compose_arrangement(
    composer: ComposerGPT,
    spec: ParsedSongSpec,
    seed: int | None = None,
) -> MultiTrackArrangement:
    genre, scale = _infer_genre_and_scale(spec)
    tok_scale = scale if scale in ("minor", "major", "pentatonic_minor", "dorian", "harmonic_minor") else ("major" if "major" in scale else "minor")
    cache_key = (
        id(composer),
        genre,
        scale,
        spec.target_root_pc,
        spec.register_bias,
        spec.drum_style,
        spec.melody_character,
        round(spec.bpm, 2),
        round(spec.duration_sec, 2),
        seed,
    )
    if seed is not None and cache_key in _ARR_CACHE:
        return _clone_arrangement(_ARR_CACHE[cache_key])

    rng = random.Random(seed)
    if spec.target_root_pc is not None:
        root_pc = int(spec.target_root_pc) % 12
    elif spec.register_bias == "high":
        root_pc = rng.choice([4, 5, 7, 9])
    elif spec.register_bias == "low":
        root_pc = rng.choice([0, 2, 10, 11])
    else:
        root_pc = rng.choice([0, 2, 4, 5, 7, 9, 11])

    toks = composer.generate_tokens(
        genre=genre,
        scale=tok_scale,
        root_pc=root_pc,
        bpm=spec.bpm,
        max_new_tokens=420,
        temperature=0.88,
        top_p=0.92,
        seed=seed,
    )
    arr = tokens_to_arrangement(
        toks,
        genre,
        scale,
        root_pc,
        spec.bpm,
        spec.duration_sec,
        drum_style=spec.drum_style,
        melody_character=spec.melody_character,
    )
    if seed is not None:
        if len(_ARR_CACHE) >= 32:
            _ARR_CACHE.pop(next(iter(_ARR_CACHE)))
        _ARR_CACHE[cache_key] = _clone_arrangement(arr)
    return arr
