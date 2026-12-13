"""Music-theory grounded multi-track symbolic corpus & tokenizer for ComposerGPT."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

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
}
SCALE_NAMES = list(SCALES.keys())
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

    toks: list[int] = [
        BOS_ID,
        genre_token(genre),
        scale_token(scale),
        root_token(root_pc),
        tempo_token(bpm),
    ]

    # Compact 8-bar canonical arc per training sequence: Intro(1) -> Verse(2) -> PreChorus(1) -> Chorus(3) -> Outro(1)
    arc = [
        ("Intro", 1),
        ("Verse", 2),
        ("PreChorus", 1),
        ("Chorus", 3),
        ("Outro", 1),
    ]

    motif_offsets = [r.choice([0, 2, 4, 5, 7]) for _ in range(4)]
    bar_idx = 0
    for sec_name, n_bars in arc:
        toks.append(section_token(sec_name))
        for _ in range(n_bars):
            cname = prog[bar_idx % len(prog)]
            triad = CHORD_TRIADS[cname]
            toks.append(BAR_ID)
            toks.append(chord_token(cname))

            # 1. Vocal track (active ONLY in Verse, PreChorus, Chorus — Call-Response-Climb-Cadence!)
            if sec_name in ("Verse", "PreChorus", "Chorus"):
                toks.append(track_token("vocal"))
                base_oct = 64 if sec_name == "Chorus" else 60
                vel_v = 7 if sec_name == "Chorus" else 5
                if sec_name == "Verse":
                    # Varied melodic phrasing with breath space at end of phrase (pos 10..15 open for guitar/guzheng fill)
                    patterns = [
                        [(0, 2), (2, 2), (4, 3), (7, 3)],
                        [(0, 3), (3, 1), (4, 2), (6, 4)],
                        [(0, 2), (2, 4), (6, 2), (8, 3)],
                    ]
                elif sec_name == "PreChorus":
                    patterns = [
                        [(0, 2), (2, 2), (4, 2), (6, 2), (8, 4)],
                        [(0, 3), (3, 3), (6, 2), (8, 2), (10, 4)],
                    ]
                else:
                    # Soaring Chorus hook across full bar
                    patterns = [
                        [(0, 3), (3, 3), (6, 2), (8, 2), (10, 2), (12, 4)],
                        [(0, 2), (2, 2), (4, 4), (8, 2), (10, 2), (12, 4)],
                    ]
                pat = patterns[bar_idx % len(patterns)]
                for idx_p, (pos, dur) in enumerate(pat):
                    climb = (idx_p % 4) * 2 if sec_name == "Chorus" else (idx_p % 3)
                    raw_pitch = base_oct + root_pc + triad[idx_p % 3] + climb + (motif_offsets[idx_p % 4] if sec_name == "Chorus" else 0)
                    while raw_pitch > 76:
                        raw_pitch -= 12
                    while raw_pitch < 57:
                        raw_pitch += 12
                    pitch = _snap_to_scale(raw_pitch, root_pc, scale_iv)
                    pitch = max(57, min(76, pitch))
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + pitch, DUR_OFFSET + (dur - 1), VEL_OFFSET + vel_v])

            # 2. Lead 1 (Electric guitar / Guzheng / Piano: full hook in Intro/Outro, breath-gap fills in Verse!)
            toks.append(track_token("lead1"))
            if sec_name in ("Intro", "Outro"):
                lead_pos = [0, 2, 4, 6, 8, 10, 12, 14] if genre in ("ancient_cn", "anime_rock") else [0, 4, 8, 12]
                oct_l = 67
            elif sec_name == "Verse":
                # Only call-and-response fills in the vocal breath gap (pos 10..14) so singer stays clear!
                lead_pos = [10, 12, 14]
                oct_l = 60
            else:
                lead_pos = [0, 4, 8, 12]
                oct_l = 72 if sec_name == "Chorus" else 62
            for idx_p, pos in enumerate(lead_pos):
                pitch = _snap_to_scale(oct_l + root_pc + triad[idx_p % 3], root_pc, scale_iv)
                dur = 2 if len(lead_pos) != 4 else 4
                vel_l = 5 if sec_name in ("Intro", "Chorus") else 3
                toks.extend([POS_OFFSET + pos, NOTE_OFFSET + pitch, DUR_OFFSET + (dur - 1), VEL_OFFSET + vel_l])

            # 3. Lead 2 (Cello / Strings counter-melody)
            if sec_name != "Intro" or genre in ("orchestral", "ancient_cn"):
                toks.append(track_token("lead2"))
                for idx_p, pos in enumerate([0, 8]):
                    pitch = _snap_to_scale(55 + root_pc + triad[(idx_p + 1) % 3], root_pc, scale_iv)
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + pitch, DUR_OFFSET + 7, VEL_OFFSET + (5 if sec_name == "Chorus" else 3)])

            # 4. Chords (Power chords / Piano / Pad)
            toks.append(track_token("chords"))
            chord_pos = [0, 4, 8, 12] if sec_name == "Chorus" and genre in ("rock", "anime_rock") else [0, 8]
            for pos in chord_pos:
                for iv in triad:
                    pitch = max(48, min(76, 48 + root_pc + iv))
                    dur = 4 if len(chord_pos) == 4 else 8
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + pitch, DUR_OFFSET + (dur - 1), VEL_OFFSET + (6 if sec_name == "Chorus" else 4)])

            # 5. Bass
            toks.append(track_token("bass"))
            bass_root = 36 + ((root_pc + triad[0]) % 12)
            bass_pos = [0, 2, 4, 6, 8, 10, 12, 14] if sec_name == "Chorus" and genre in ("rock", "anime_rock", "edm") else [0, 6, 8, 12]
            for pos in bass_pos:
                toks.extend([POS_OFFSET + pos, NOTE_OFFSET + bass_root, DUR_OFFSET + 1, VEL_OFFSET + (6 if sec_name == "Chorus" else 4)])

            # 6. Drums (GM MIDI: 36=Kick, 38=Snare, 42=ClosedHat, 46=OpenHat, 49=Crash, 45=Tom)
            toks.append(track_token("drums"))
            if sec_name == "Intro":
                for pos in [0, 8]:
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + 42, DUR_OFFSET + 1, VEL_OFFSET + 3])
            elif sec_name == "PreChorus":
                # 16th-note snare build-up!
                for pos in [0, 4, 8, 10, 12, 13, 14, 15]:
                    drum_n = 38 if pos >= 8 else 36
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + drum_n, DUR_OFFSET + 0, VEL_OFFSET + min(7, 3 + pos // 3)])
            elif sec_name == "Outro":
                toks.extend([POS_OFFSET + 0, NOTE_OFFSET + 49, DUR_OFFSET + 3, VEL_OFFSET + 5])
                toks.extend([POS_OFFSET + 0, NOTE_OFFSET + 36, DUR_OFFSET + 1, VEL_OFFSET + 4])
            else:
                if sec_name == "Chorus":
                    toks.extend([POS_OFFSET + 0, NOTE_OFFSET + 49, DUR_OFFSET + 3, VEL_OFFSET + 7])
                for pos in [0, 6, 8]:
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + 36, DUR_OFFSET + 1, VEL_OFFSET + 6])
                for pos in [4, 12]:
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + 38, DUR_OFFSET + 1, VEL_OFFSET + 6])
                hat_note = 46 if sec_name == "Chorus" else 42
                for pos in range(0, 16, 2):
                    toks.extend([POS_OFFSET + pos, NOTE_OFFSET + hat_note, DUR_OFFSET + 0, VEL_OFFSET + 4])

            bar_idx += 1

    toks.append(EOS_ID)
    return toks[:max_len]
