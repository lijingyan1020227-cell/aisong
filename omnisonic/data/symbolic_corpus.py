"""Music-theory grounded multi-track symbolic corpus & tokenizer for ComposerGPT."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

# Fixed compact symbolic vocabulary (VOCAB_SIZE = 256)
VOCAB_SIZE = 256
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

GENRES = ["rock", "pop", "anime_rock", "ancient_cn", "edm", "orchestral", "ballad"]
SCALES: dict[str, tuple[int, ...]] = {
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "pentatonic_minor": (0, 3, 5, 7, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "pentatonic_major": (0, 2, 4, 7, 9),
    "hirajoshi": (0, 2, 3, 7, 8),
}
SCALE_NAMES = ["minor", "major", "pentatonic_minor", "dorian", "harmonic_minor"]
SECTIONS = ["Intro", "Verse", "PreChorus", "Chorus", "Bridge", "Outro"]
TRACKS = ["vocal", "lead1", "lead2", "chords", "bass", "drums"]

GENRE_OFFSET = 3        # 3..9
SCALE_OFFSET = 10       # 10..14
ROOT_OFFSET = 15        # 15..26 (12 pitch classes)
TEMPO_OFFSET = 27       # 27..34 (8 buckets)
SECTION_OFFSET = 35     # 35..40
BAR_ID = 41
CHORD_OFFSET = 42       # 42..53 (12 chord degrees/qualities)
TRACK_OFFSET = 54       # 54..59 (6 tracks)
POS_OFFSET = 60         # 60..75 (16 sixteenth-note positions)
NOTE_OFFSET = 76        # 76..203 (MIDI 0..127)
DUR_OFFSET = 204        # 204..219 (1..16 sixteenths)
VEL_OFFSET = 220        # 220..227 (0..7 velocity levels)

CHORD_NAMES = ["i", "ii", "III", "iv", "v", "V", "VI", "VII", "I", "IV", "vi", "iii"]
CHORD_TRIADS: dict[str, tuple[int, int, int]] = {
    "i": (0, 3, 7),
    "ii": (2, 5, 9),
    "III": (3, 7, 10),
    "iv": (5, 8, 0),
    "v": (7, 10, 2),
    "V": (7, 11, 2),
    "VI": (8, 0, 3),
    "VII": (10, 2, 5),
    "I": (0, 4, 7),
    "IV": (5, 9, 0),
    "vi": (9, 0, 4),
    "iii": (4, 7, 11),
}

_GENRE_PROGRESSIONS: dict[str, list[list[str]]] = {
    "anime_rock": [
        ["VI", "VII", "v", "vi"],
        ["i", "VI", "III", "VII"],
        ["IV", "V", "iii", "vi"],
    ],
    "rock": [
        ["i", "VII", "VI", "VII"],
        ["i", "iv", "VI", "V"],
    ],
    "ancient_cn": [
        ["i", "VI", "III", "VII"],
        ["i", "VII", "iv", "v"],
    ],
    "pop": [
        ["I", "V", "vi", "IV"],
        ["IV", "V", "iii", "vi"],
    ],
    "ballad": [
        ["I", "V", "vi", "iii"],
        ["vi", "IV", "I", "V"],
    ],
    "orchestral": [
        ["i", "VI", "iv", "V"],
        ["i", "VII", "VI", "V"],
    ],
    "edm": [
        ["i", "VI", "III", "VII"],
        ["vi", "IV", "I", "V"],
    ],
}


@dataclass
class NoteEvent:
    track: str
    start_beat: float
    duration_beats: float
    midi_pitch: int
    velocity: int
    section: str = "Verse"


@dataclass
class MultiTrackArrangement:
    genre: str
    scale: str
    root_pc: int
    bpm: float
    total_bars: int
    section_bars: list[tuple[str, int, int]] = field(default_factory=list)  # (name, start_bar, end_bar)
    chords_per_bar: list[str] = field(default_factory=list)
    events: list[NoteEvent] = field(default_factory=list)


def bpm_to_bucket(bpm: float) -> int:
    idx = int((bpm - 60.0) / 18.0)
    return max(0, min(7, idx))


def genre_token(genre: str) -> int:
    return GENRE_OFFSET + (GENRES.index(genre) if genre in GENRES else 0)


def scale_token(scale: str) -> int:
    return SCALE_OFFSET + (SCALE_NAMES.index(scale) if scale in SCALE_NAMES else 0)


def root_token(root_pc: int) -> int:
    return ROOT_OFFSET + (root_pc % 12)


def tempo_token(bpm: float) -> int:
    return TEMPO_OFFSET + bpm_to_bucket(bpm)


def section_token(sec: str) -> int:
    return SECTION_OFFSET + (SECTIONS.index(sec) if sec in SECTIONS else 1)


def chord_token(chord_name: str) -> int:
    return CHORD_OFFSET + (CHORD_NAMES.index(chord_name) if chord_name in CHORD_NAMES else 0)


def track_token(track: str) -> int:
    return TRACK_OFFSET + TRACKS.index(track)


def _snap_to_scale(midi: int, root_pc: int, scale_intervals: tuple[int, ...]) -> int:
    best = midi
    best_dist = 99
    for candidate in range(midi - 3, midi + 4):
        pc = (candidate - root_pc) % 12
        if pc in scale_intervals and abs(candidate - midi) < best_dist:
            best_dist = abs(candidate - midi)
            best = candidate
    return max(24, min(108, best))


_REAL_MOTIFS_CACHE: list[list[tuple[int, int, int]]] | None = None


def load_real_vocal_melody_motifs() -> list[list[tuple[int, int, int]]]:
    """Extracts & caches real human sung (interval_step, pos_16th, dur_16th) motifs from real_vocals/*.wav."""
    global _REAL_MOTIFS_CACHE
    if _REAL_MOTIFS_CACHE is not None:
        return _REAL_MOTIFS_CACHE

    cache_p = Path("data_cache/real_melody_motifs.json")
    if cache_p.exists():
        try:
            data = json.loads(cache_p.read_text(encoding="utf-8"))
            if isinstance(data, list) and len(data) >= 4:
                _REAL_MOTIFS_CACHE = [[tuple(x) for x in m] for m in data]
                return _REAL_MOTIFS_CACHE
        except Exception:
            pass

    motifs: list[list[tuple[int, int, int]]] = []
    real_dir = Path("data_cache/raw/normalized/opencpop_clean")
    if not real_dir.exists() or not any(real_dir.glob("*.wav")):
        real_dir = Path("data_cache/raw/normalized/vocals")
    if real_dir.exists():
        try:
            import numpy as np
            import pyworld as pw
            import soundfile as sf

            for wav_p in sorted(real_dir.glob("*.wav"))[:20]:
                arr, sr = sf.read(str(wav_p), dtype="float64")
                if arr.ndim == 2:
                    arr = arr.mean(axis=-1)
                if len(arr) < sr * 2:
                    continue
                seg = np.ascontiguousarray(arr[: sr * 8], dtype=np.float64)
                f0, t_ax = pw.dio(seg, int(sr), frame_period=20.0, f0_floor=90.0, f0_ceil=760.0)
                voiced = f0 > 85.0
                if voiced.mean() < 0.25:
                    continue
                midi_seq = np.where(voiced, np.round(69.0 + 12.0 * np.log2(np.maximum(80.0, f0) / 440.0)), -1).astype(np.int64)
                # Quantize into 16th-note phrase motifs across ~2s windows
                step_frames = max(2, int(round(0.125 / 0.020)))  # ~125ms per 16th note
                sampled = [int(midi_seq[i]) for i in range(0, len(midi_seq), step_frames)]
                cur_m: list[tuple[int, int, int]] = []
                base_p = 0
                p16 = 0
                for m_p in sampled:
                    if m_p > 0:
                        if not cur_m:
                            base_p = m_p
                            cur_m.append((0, p16 % 16, 2))
                        else:
                            iv = max(-7, min(9, m_p - base_p))
                            if iv != cur_m[-1][0] or (p16 - cur_m[-1][1]) >= 2:
                                cur_m.append((iv, p16 % 16, 2))
                        if len(cur_m) >= 5:
                            motifs.append(cur_m)
                            cur_m = []
                            p16 = 0
                    p16 += 1
                if len(motifs) >= 24:
                    break
        except Exception:
            pass

    if motifs:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(motifs), encoding="utf-8")
    _REAL_MOTIFS_CACHE = motifs
    return motifs


def generate_training_song_tokens(rng: random.Random | None = None, max_len: int = 1024) -> list[int]:
    r = rng or random
    genre = r.choice(GENRES)
    if genre in ("pop", "ballad"):
        scale = r.choice(["major", "minor"])
    elif genre == "ancient_cn":
        scale = r.choice(["pentatonic_minor", "dorian"])
    else:
        scale = r.choice(["minor", "harmonic_minor", "dorian"])

    root_pc = r.randint(0, 11)
    bpm = r.choice([76, 92, 118, 128, 140, 152])
    prog = r.choice(_GENRE_PROGRESSIONS[genre])
    scale_iv = SCALES[scale]
    real_motifs = load_real_vocal_melody_motifs()
    chosen_real_motif = r.choice(real_motifs) if (real_motifs and r.random() < 0.35) else None

    toks: list[int] = [
        BOS_ID,
        genre_token(genre),
        scale_token(scale),
        root_token(root_pc),
        tempo_token(bpm),
    ]

    # Evolving 12-bar dramatic arc: Intro(1) -> Verse(4) -> PreChorus(2) -> Chorus(4) -> Outro(1)
    arc = [
        ("Intro", 1),
        ("Verse", 4),
        ("PreChorus", 2),
        ("Chorus", 4),
        ("Outro", 1),
    ]
    verse_prog = prog
    chorus_prog = r.choice(_GENRE_PROGRESSIONS[genre])
    if chorus_prog == verse_prog and len(_GENRE_PROGRESSIONS[genre]) > 1:
        chorus_prog = [p for p in _GENRE_PROGRESSIONS[genre] if p != verse_prog][0]

    motif_offsets = [r.choice([0, 2, 4, 5, 7]) for _ in range(4)]
    bar_idx = 0
    for sec_name, n_bars in arc:
        toks.append(section_token(sec_name))
        for sec_local_bar in range(n_bars):
            active_prog = chorus_prog if sec_name in ("PreChorus", "Chorus") else verse_prog
            cname = active_prog[(bar_idx + sec_local_bar) % len(active_prog)]
            triad = CHORD_TRIADS[cname]
            toks.append(BAR_ID)
            toks.append(chord_token(cname))

            # 1. Vocal track (active ONLY in Verse, PreChorus, Chorus — >=0.75-beat singable notes + phrase breath rest!)
            if sec_name in ("Verse", "PreChorus", "Chorus"):
                toks.append(track_token("vocal"))
                base_oct = 62 if sec_name == "Chorus" else (60 if sec_name == "PreChorus" else 58)
                lo_v, hi_v = (62, 72) if sec_name == "Chorus" else ((60, 70) if sec_name == "PreChorus" else (58, 68))
                vel_v = 7 if sec_name == "Chorus" else 5
                is_phrase_tail = (sec_local_bar % 2 == 1) or (sec_local_bar == n_bars - 1)
                if is_phrase_tail:
                    patterns = [
                        [(0, 4), (4, 4), (8, 5)],
                        [(0, 3), (3, 4), (7, 6)],
                        [(0, 4), (4, 3), (7, 5)],
                    ]
                elif sec_name == "Verse":
                    patterns = [
                        [(0, 4), (4, 4), (8, 4), (12, 4)],
                        [(0, 5), (5, 3), (8, 4), (12, 4)],
                        [(0, 4), (4, 5), (9, 3), (12, 4)],
                    ]
                elif sec_name == "PreChorus":
                    patterns = [
                        [(0, 4), (4, 4), (8, 4), (12, 4)],
                        [(0, 6), (6, 3), (9, 3), (12, 4)],
                    ]
                else:
                    patterns = [
                        [(0, 4), (4, 4), (8, 4), (12, 4)],
                        [(0, 6), (6, 2), (8, 4), (12, 4)],
                        [(0, 4), (4, 3), (7, 5), (12, 4)],
                    ]
                pat = patterns[(bar_idx + r.randint(0, 1)) % len(patterns)]
                prev_v_pitch: int | None = None
                for idx_p, (pos, dur) in enumerate(pat):
                    if pos in (0, 8):
                        iv_step = triad[0 if pos == 0 else (idx_p % 3)]
                    elif chosen_real_motif is not None and idx_p < len(chosen_real_motif):
                        iv_step = chosen_real_motif[idx_p][0]
                    else:
                        leap = 5 if (sec_name == "Chorus" and idx_p == 2) else 0
                        iv_step = triad[idx_p % 3] + leap
                    climb = (idx_p % 3) * 2 if sec_name == "Chorus" else (idx_p % 2)
                    raw_pitch = base_oct + root_pc + iv_step + climb
                    while raw_pitch > hi_v:
                        raw_pitch -= 12
                    while raw_pitch < lo_v:
                        raw_pitch += 12
                    pitch = max(lo_v, min(hi_v, _snap_to_scale(raw_pitch, root_pc, scale_iv)))
                    if prev_v_pitch is not None and abs(pitch - prev_v_pitch) > 5:
                        cands = [
                            m for m in range(lo_v, hi_v + 1)
                            if ((m - root_pc) % 12) in scale_iv and abs(m - prev_v_pitch) <= 5
                        ]
                        if cands:
                            pitch = min(cands, key=lambda m: abs(m - pitch))
                    prev_v_pitch = pitch
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + pitch, DUR_OFFSET + (dur - 1), VEL_OFFSET + vel_v])

            # 2. Lead 1 (Active evolving solo/counter-melody across ALL bars — A-A'-B-C 4-bar phrase arc!)
            toks.append(track_token("lead1"))
            lead_dir = sec_local_bar % 4
            if sec_name in ("Intro", "Outro"):
                lead_pos = [0, 2, 4, 6, 8, 10, 12, 14] if genre in ("ancient_cn", "anime_rock", "pop") else [0, 4, 8, 12]
                oct_l = 66
            elif sec_name == "Verse":
                lead_pos = [0, 4, 8, 10, 12, 14] if lead_dir in (1, 3) else [2, 6, 10, 12, 14]
                oct_l = 62 + (2 if lead_dir in (1, 2) else 0)
            elif sec_name == "PreChorus":
                lead_pos = [0, 2, 4, 6, 8, 10, 12, 14]
                oct_l = 64 + sec_local_bar * 2
            else:
                lead_pos = [0, 2, 4, 6, 8, 10, 12, 14] if lead_dir in (0, 2) else [0, 3, 6, 8, 10, 12, 14]
                oct_l = 70 + (2 if lead_dir in (1, 2) else 0)
            for idx_p, pos in enumerate(lead_pos):
                deg_step = motif_offsets[(idx_p + sec_local_bar) % 4] + (lead_dir * 2 if lead_dir < 3 else -1)
                arp_jump = 7 if (len(lead_pos) >= 6 and idx_p == len(lead_pos) - 1 and lead_dir == 3) else 0
                pitch = _snap_to_scale(oct_l + root_pc + triad[idx_p % 3] + (deg_step % 5) + arp_jump, root_pc, scale_iv)
                dur = 2 if len(lead_pos) >= 6 else 4
                vel_l = 6 if sec_name in ("Intro", "Chorus") else 4
                toks.extend([POS_OFFSET + pos, NOTE_OFFSET + pitch, DUR_OFFSET + (dur - 1), VEL_OFFSET + vel_l])

            # 3. Lead 2 (Moving cello/erhu/strings counter-line — never static root drone)
            if sec_name != "Intro" or genre in ("orchestral", "ancient_cn"):
                toks.append(track_token("lead2"))
                l2_positions = [0, 4, 8, 12] if sec_name in ("PreChorus", "Chorus") else [0, 6, 10]
                for idx_p, pos in enumerate(l2_positions):
                    contour_step = (idx_p + sec_local_bar) % 3
                    pitch = _snap_to_scale(54 + root_pc + triad[contour_step] + (2 if sec_local_bar % 2 == 1 and idx_p == 1 else 0), root_pc, scale_iv)
                    l2_dur = 4 if len(l2_positions) == 4 else 5
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + pitch, DUR_OFFSET + (l2_dur - 1), VEL_OFFSET + (5 if sec_name == "Chorus" else 4)])

            # 4. Chords (PreChorus stop-time break on final bar beats 3-4 before Chorus drop!)
            toks.append(track_token("chords"))
            if sec_name == "PreChorus" and sec_local_bar == n_bars - 1:
                chord_pos = [0, 4]
            else:
                chord_pos = [0, 4, 8, 12] if sec_name == "Chorus" and genre in ("rock", "anime_rock") else [0, 8]
            for pos in chord_pos:
                for iv in triad:
                    pitch = max(48, min(76, 48 + root_pc + iv))
                    dur = 4 if len(chord_pos) == 4 or sec_name == "PreChorus" else 8
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + pitch, DUR_OFFSET + (dur - 1), VEL_OFFSET + (6 if sec_name == "Chorus" else 4)])

            # 5. Bass (walking/octave groove in Chorus & Pop/EDM)
            toks.append(track_token("bass"))
            bass_root = 36 + ((root_pc + triad[0]) % 12)
            bass_pos = [0, 2, 4, 6, 8, 10, 12, 14] if sec_name == "Chorus" and genre in ("rock", "anime_rock", "edm") else [0, 6, 8, 12]
            for idx_b, pos in enumerate(bass_pos):
                b_pitch = bass_root + (12 if (len(bass_pos) == 8 and idx_b % 2 == 1 and genre == "edm") else 0)
                toks.extend([POS_OFFSET + pos, NOTE_OFFSET + b_pitch, DUR_OFFSET + 1, VEL_OFFSET + (6 if sec_name == "Chorus" else 4)])

            # 6. Drums (GM MIDI: 36=Kick, 38=Snare, 42=ClosedHat, 46=OpenHat, 49=Crash, 45=Tom)
            toks.append(track_token("drums"))
            if sec_name == "Intro":
                for pos in [0, 8]:
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + 42, DUR_OFFSET + 1, VEL_OFFSET + 3])
            elif sec_name == "PreChorus":
                # PreChorus stop-time tension: snare build on beats 1-3 then dramatic breath stop at beat 4 before Chorus drop!
                for pos in [0, 4, 8, 10, 11]:
                    drum_n = 38 if pos >= 8 else 36
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + drum_n, DUR_OFFSET + 0, VEL_OFFSET + min(7, 3 + pos // 3)])
            elif sec_name == "Outro":
                toks.extend([POS_OFFSET + 0, NOTE_OFFSET + 49, DUR_OFFSET + 3, VEL_OFFSET + 5])
                toks.extend([POS_OFFSET + 0, NOTE_OFFSET + 36, DUR_OFFSET + 1, VEL_OFFSET + 4])
            else:
                if sec_name == "Chorus":
                    toks.extend([POS_OFFSET + 0, NOTE_OFFSET + 49, DUR_OFFSET + 3, VEL_OFFSET + 7])
                kick_pat = [0, 3, 6, 8, 10] if genre in ("anime_rock", "rock") and sec_name == "Chorus" else [0, 6, 8]
                for pos in kick_pat:
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + 36, DUR_OFFSET + 1, VEL_OFFSET + 6])
                for pos in [4, 12]:
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + 38, DUR_OFFSET + 1, VEL_OFFSET + 6])
                hat_note = 46 if sec_name == "Chorus" else 42
                for pos in range(0, 16, 2):
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + hat_note, DUR_OFFSET + 0, VEL_OFFSET + 4])

            bar_idx += 1

    toks.append(EOS_ID)
    return toks[:max_len]
