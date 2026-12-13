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
    def __init__(self, d_model: int, n_heads: int) -> None:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        pos = torch.arange(s, device=x.device, dtype=torch.float32)
        q = _rope_with_positions(q, pos)
        k = _rope_with_positions(k, pos)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(b, s, d))
        x = x + self.mlp(self.norm2(x))
        return x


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

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))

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
        cur_track = "lead1"
        expect_pitch = False

        for _ in range(max_new_tokens):
            inp = torch.tensor([seq[-1024:]], dtype=torch.long, device=device)
            logits = self.forward(inp)[0, -1, :].float()

            # Constrain pitched NOTE tokens to scale so melodies stay 100% harmonic
            if expect_pitch and cur_track != "drums":
                note_mask = torch.full_like(logits, float("-inf"))
                for midi in range(36, 96):
                    if ((midi - root_pc) % 12) in scale_iv:
                        note_mask[NOTE_OFFSET + midi] = logits[NOTE_OFFSET + midi]
                if torch.isfinite(note_mask).any():
                    logits = note_mask

            logits = logits / max(0.2, temperature)
            probs = F.softmax(logits, dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_p, dim=-1)
            keep = cdf <= top_p
            keep[0] = True
            filtered_p = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
            filtered_p = filtered_p / filtered_p.sum().clamp(min=1e-8)
            choice = torch.multinomial(filtered_p, 1, generator=gen)
            tok = int(sorted_idx[choice].item())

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


def _infer_genre_and_scale(spec: ParsedSongSpec) -> tuple[str, str]:
    p = spec.raw_prompt.lower()
    if any(k in p for k in ("古風", "中國風", "武俠", "古箏", "二胡", "琵琶", "尺八")):
        return "ancient_cn", "pentatonic_minor"
    if any(k in p for k in ("日系", "動漫", "燃系", "anime")):
        return "anime_rock", "minor"
    if any(k in p for k in ("搖滾", "rock", "金屬", "metal")):
        return "rock", "minor"
    if any(k in p for k in ("交響", "史詩", "orchestra", "epic")):
        return "orchestral", "harmonic_minor"
    if any(k in p for k in ("電音", "edm", "cyber", "賽博")):
        return "edm", "minor"
    if any(k in p for k in ("抒情", "ballad", "鋼琴", "治癒")):
        return "ballad", "major"
    return "pop", "minor"


def tokens_to_arrangement(
    tokens: list[int],
    genre: str,
    scale: str,
    root_pc: int,
    bpm: float,
    target_duration_sec: float,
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

    # Expand/tile Verse & Chorus bars smoothly to match target_duration_sec
    beats_needed = max(8.0, target_duration_sec * (bpm / 60.0))
    bars_needed = max(4, int(math.ceil(beats_needed / 4.0)))

    verse_pool = [b for b in raw_bars if b[0] == "Verse"] or raw_bars[:2]
    pre_pool = [b for b in raw_bars if b[0] == "PreChorus"] or verse_pool[:1]
    chorus_pool = [b for b in raw_bars if b[0] == "Chorus"] or raw_bars[-2:]
    intro_pool = [b for b in raw_bars if b[0] == "Intro"] or raw_bars[:1]
    outro_pool = [b for b in raw_bars if b[0] == "Outro"] or raw_bars[-1:]

    arranged_bars: list[tuple[str, str, list[NoteEvent]]] = []
    if bars_needed <= 8:
        arranged_bars = raw_bars[:bars_needed]
    else:
        arranged_bars.extend(intro_pool[:2])
        while len(arranged_bars) < bars_needed - 2:
            arranged_bars.extend(verse_pool[:4])
            if len(arranged_bars) >= bars_needed - 2:
                break
            arranged_bars.extend(pre_pool[:2])
            if len(arranged_bars) >= bars_needed - 2:
                break
            arranged_bars.extend(chorus_pool[:4])
        arranged_bars = arranged_bars[: bars_needed - 1]
        arranged_bars.extend(outro_pool[:1])

    all_events: list[NoteEvent] = []
    chords_per_bar: list[str] = []
    section_bars: list[tuple[str, int, int]] = []
    prev_sec = None
    sec_start = 0

    scale_iv = SCALES.get(scale, SCALES["minor"])
    seen_sec_bars: dict[str, int] = {}

    for b_idx, (sec_name, chord_name, evs) in enumerate(arranged_bars):
        rep_count = seen_sec_bars.get(sec_name, 0)
        seen_sec_bars[sec_name] = rep_count + 1
        chords_per_bar.append(chord_name)
        if sec_name != prev_sec:
            if prev_sec is not None:
                section_bars.append((prev_sec, sec_start, b_idx))
            prev_sec = sec_name
            sec_start = b_idx
        for ev in evs:
            pitch = ev.midi_pitch
            # Apply subtle scale-locked phrase contour variation on repeated bars
            if ev.track in ("vocal", "lead1") and rep_count >= 2 and (rep_count % 2 == 1) and ev.start_beat >= 2.0:
                step = 2 if (b_idx % 2 == 0) else -2
                cand = pitch + step
                if ((cand - root_pc) % 12) in scale_iv:
                    pitch = cand
            all_events.append(
                NoteEvent(
                    track=ev.track,
                    start_beat=b_idx * 4.0 + ev.start_beat,
                    duration_beats=ev.duration_beats,
                    midi_pitch=pitch,
                    velocity=ev.velocity,
                    section=sec_name,
                )
            )
        # Add 4th-bar drummer snare/tom fill into next phrase
        if (b_idx % 4 == 3) and sec_name in ("Verse", "PreChorus", "Chorus"):
            for f_i, drum_p in enumerate((38, 45, 43, 38)):
                all_events.append(
                    NoteEvent(
                        track="drums",
                        start_beat=b_idx * 4.0 + 3.0 + f_i * 0.25,
                        duration_beats=0.25,
                        midi_pitch=drum_p,
                        velocity=85 + f_i * 8,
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


def compose_arrangement(
    composer: ComposerGPT,
    spec: ParsedSongSpec,
    seed: int | None = None,
) -> MultiTrackArrangement:
    genre, scale = _infer_genre_and_scale(spec)
    rng = random.Random(seed)
    root_pc = rng.choice([0, 2, 4, 5, 7, 9, 11])
    toks = composer.generate_tokens(
        genre=genre,
        scale=scale,
        root_pc=root_pc,
        bpm=spec.bpm,
        max_new_tokens=720,
        temperature=0.82,
        top_p=0.92,
        seed=seed,
    )
    return tokens_to_arrangement(toks, genre, scale, root_pc, spec.bpm, spec.duration_sec)
