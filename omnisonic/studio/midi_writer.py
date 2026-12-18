"""Pure-Python Standard MIDI File (Format 1) writer mapping all 96 OmniSonic instruments to GM."""

from __future__ import annotations

import struct
from pathlib import Path

from omnisonic.data.symbolic_corpus import NoteEvent

# Map OmniSonic canonical instrument -> General MIDI program (0-127)
INSTRUMENT_TO_GM: dict[str, int] = {
    "electric_guitar": 30,        # Distortion Guitar
    "distorted_guitar": 30,
    "overdriven_guitar": 29,      # Overdriven Guitar
    "clean_electric_guitar": 27,  # Electric Guitar (clean)
    "acoustic_guitar": 25,        # Acoustic Guitar (steel)
    "ukulele": 24,                # Acoustic Guitar (nylon/ukulele)
    "banjo": 105,                 # Banjo
    "mandolin": 25,
    "bouzouki": 25,
    "bass_guitar": 34,            # Electric Bass (pick)
    "slap_bass": 36,
    "synth_bass_808": 38,
    "reese_bass": 39,
    "sub_bass": 38,
    "acid_303": 38,
    "piano": 0,                   # Acoustic Grand Piano
    "grand_piano": 0,
    "electric_piano_rhodes": 4,
    "clavinet": 7,
    "organ": 16,
    "pipe_organ": 19,
    "harpsichord": 6,
    "accordion": 21,
    "harp": 46,
    "modular_drone": 89,
    "ambient_texture": 88,
    "violin": 40,
    "solo_violin": 40,
    "viola": 41,
    "cello": 42,
    "solo_cello": 42,
    "contrabass": 43,
    "string_ensemble": 48,
    "pizzicato_strings": 45,
    "full_orchestra": 48,
    "trumpet": 56,
    "trombone": 57,
    "french_horn": 60,
    "tuba": 58,
    "brass_section": 61,
    "saxophone": 65,
    "alto_sax": 65,
    "tenor_sax": 66,
    "flute": 73,
    "piccolo": 72,
    "clarinet": 71,
    "oboe": 68,
    "bassoon": 70,
    "pan_flute": 75,
    "harmonica": 22,
    "bagpipes": 109,
    "synth_lead": 81,             # Lead 2 (sawtooth)
    "synth_pad": 89,              # Pad 2 (warm)
    "warm_pad": 89,
    "arp_synth": 80,
    "fm_bell": 10,
    "pluck_synth": 81,
    "supersaw": 81,
    "choir_pad": 52,              # Choir Aahs
    "guzheng": 107,               # Koto / Plucked Asian Zither
    "koto": 107,
    "yangqin": 15,                # Dulcimer
    "guqin": 107,
    "pipa": 105,
    "shamisen": 106,
    "erhu": 110,                  # Fiddle
    "dizi": 73,
    "shakuhachi": 77,
    "suona": 111,
    "biwa": 105,
    "sanshin": 106,
    "sitar": 104,
    "oud": 105,
    "taiko": 116,                 # Taiko Drum
    "timpani": 47,
    "gong": 112,
    "conga_bongo": 117,
    "tabla": 116,
    "tambourine": 115,
    "shaker": 115,
    "marimba": 12,
    "vibraphone": 11,
    "xylophone": 13,
    "glockenspiel": 9,
    "kalimba": 108,
    "steel_drum": 114,
}


def _vlq(value: int) -> bytes:
    value = max(0, int(value))
    buf = [value & 0x7F]
    value >>= 7
    while value:
        buf.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(buf))


def _encode_track(events_ticks: list[tuple[int, bytes]]) -> bytes:
    events_ticks.sort(key=lambda x: x[0])
    out = bytearray()
    last_t = 0
    for t, data in events_ticks:
        delta = max(0, t - last_t)
        out.extend(_vlq(delta))
        out.extend(data)
        last_t = t
    out.extend(_vlq(0))
    out.extend(b"\xFF\x2F\x00")  # End of track
    return b"MTrk" + struct.pack(">I", len(out)) + bytes(out)


def write_midi_file(
    out_path: Path,
    events: list[NoteEvent],
    bpm: float,
    gm_program: int = 0,
    channel: int = 0,
    pan: int = 64,
) -> Path:
    """Writes a single-instrument or drum-channel MIDI file (480 ticks/beat)."""
    tpb = 480
    us_per_beat = int(round(60_000_000.0 / max(40.0, bpm)))

    meta_track = _encode_track([
        (0, b"\xFF\x51\x03" + us_per_beat.to_bytes(3, "big")),
        (0, b"\xFF\x58\x04\x04\x02\x18\x08"),
    ])

    ch = channel & 0x0F
    note_msgs: list[tuple[int, bytes]] = []
    if ch != 9:
        note_msgs.append((0, bytes([0xC0 | ch, gm_program & 0x7F])))
    note_msgs.append((0, bytes([0xB0 | ch, 10, max(0, min(127, pan))])))  # Pan
    note_msgs.append((0, bytes([0xB0 | ch, 7, 115])))                      # Volume
    note_msgs.append((0, bytes([0xB0 | ch, 11, 115])))                     # Expression
    if ch != 9:
        note_msgs.append((0, bytes([0xB0 | ch, 91, 45])))                  # Studio Reverb Send
        if gm_program not in (34, 36, 38, 39):
            note_msgs.append((0, bytes([0xB0 | ch, 93, 24])))              # Stereo Chorus Width

    for ev in events:
        t_on = max(0, int(round(ev.start_beat * tpb)))
        t_off = max(t_on + 30, int(round((ev.start_beat + ev.duration_beats) * tpb)))
        pitch = max(0, min(127, int(ev.midi_pitch)))
        vel = max(1, min(127, int(ev.velocity)))
        note_msgs.append((t_on, bytes([0x90 | ch, pitch, vel])))
        note_msgs.append((t_off, bytes([0x80 | ch, pitch, 0])))

    trk_bytes = _encode_track(note_msgs)
    header = b"MThd" + struct.pack(">IHHH", 6, 1, 2, tpb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + meta_track + trk_bytes)
    return out_path


def write_expressive_vocal_midi(
    out_path: Path,
    events: list[NoteEvent],
    bpm: float,
    gm_program: int = 53,
    channel: int = 0,
    pan: int = 64,
    octave_shift: int = 0,
) -> Path:
    """Writes vocal MIDI with human pitch-scoop, delayed 5.5Hz vibrato, and CC11 breath swells."""
    tpb = 480
    us_per_beat = int(round(60_000_000.0 / max(40.0, bpm)))
    sec_per_beat = 60.0 / max(40.0, bpm)

    meta_track = _encode_track([
        (0, b"\xFF\x51\x03" + us_per_beat.to_bytes(3, "big")),
        (0, b"\xFF\x58\x04\x04\x02\x18\x08"),
    ])

    ch = channel & 0x0F
    note_msgs: list[tuple[int, bytes]] = [
        (0, bytes([0xC0 | ch, gm_program & 0x7F])),
        (0, bytes([0xB0 | ch, 10, max(0, min(127, pan))])),
        (0, bytes([0xB0 | ch, 7, 122])),
        # Set Pitch Bend Sensitivity RPN 0,0 -> +-2 semitones
        (0, bytes([0xB0 | ch, 101, 0])),
        (0, bytes([0xB0 | ch, 100, 0])),
        (0, bytes([0xB0 | ch, 6, 2])),
    ]

    import math

    for ev in events:
        t_on = max(0, int(round(ev.start_beat * tpb)))
        t_off = max(t_on + 40, int(round((ev.start_beat + ev.duration_beats) * tpb)))
        pitch = max(24, min(108, int(ev.midi_pitch) + octave_shift))
        vel = max(35, min(127, int(ev.velocity)))
        note_msgs.append((t_on, bytes([0x90 | ch, pitch, vel])))
        note_msgs.append((t_off, bytes([0x80 | ch, pitch, 0])))

        # Emit ~30Hz continuous Pitch Bend & CC11 expression curves over note duration
        dur_sec = max(0.05, ev.duration_beats * sec_per_beat)
        n_steps = max(2, min(48, int(dur_sec * 35)))
        for s_i in range(n_steps):
            frac = s_i / float(max(1, n_steps - 1))
            t_s = frac * dur_sec
            t_tick = t_on + int(round((t_off - t_on) * frac))
            scoop_semi = -1.1 * math.exp(-t_s / 0.032)
            vib_depth = 0.24 * min(1.0, max(0.0, (t_s - 0.16) / 0.14))
            vib_semi = vib_depth * math.sin(2.0 * math.pi * 5.5 * t_s)
            semi = max(-2.0, min(2.0, scoop_semi + vib_semi))
            bend14 = max(0, min(16383, int(round(8192 + (semi / 2.0) * 8191))))
            lsb = bend14 & 0x7F
            msb = (bend14 >> 7) & 0x7F
            note_msgs.append((t_tick, bytes([0xE0 | ch, lsb, msb])))
            expr = int(round(78 + 44 * math.sin(math.pi * min(1.0, frac + 0.12))))
            note_msgs.append((t_tick, bytes([0xB0 | ch, 11, max(40, min(127, expr))])))
        note_msgs.append((t_off, bytes([0xE0 | ch, 0, 64])))  # Reset pitch bend

    trk_bytes = _encode_track(note_msgs)
    header = b"MThd" + struct.pack(">IHHH", 6, 1, 2, tpb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + meta_track + trk_bytes)
    return out_path
