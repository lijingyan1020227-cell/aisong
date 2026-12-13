"""Lossless SoundFont (FluidSynth CLI) stem renderer with pure-PyTorch physical-synth fallback."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from omnisonic.data.symbolic_corpus import NoteEvent
from omnisonic.studio.midi_writer import (
    INSTRUMENT_TO_GM,
    write_expressive_vocal_midi,
    write_midi_file,
)


def find_fluidsynth_and_soundfont() -> tuple[Path | None, Path | None]:
    fs_root = Path("bin/fluidsynth")
    exe = next(fs_root.rglob("fluidsynth.exe"), None) if fs_root.exists() else None
    if exe is None:
        import shutil
        sys_fs = shutil.which("fluidsynth")
        if sys_fs:
            exe = Path(sys_fs)

    sf_path = None
    for cand in (
        Path("data_cache/soundfonts/studio.sf2"),
        Path("data_cache/soundfonts/studio.sf3"),
    ):
        if cand.exists() and cand.stat().st_size > 1024 * 1024:
            sf_path = cand
            break
    return exe, sf_path


def _physical_fallback_render(
    events: list[NoteEvent],
    bpm: float,
    total_samples: int,
    sr: int = 44100,
    is_drums: bool = False,
    instrument_name: str = "piano",
) -> torch.Tensor:
    """Clean oversampled physical/modal fallback when FluidSynth or .sf2 is absent (e.g. CI)."""
    out = torch.zeros(2, total_samples, dtype=torch.float32)
    sec_per_beat = 60.0 / max(40.0, bpm)
    for ev in events:
        s0 = int(round(ev.start_beat * sec_per_beat * sr))
        dur_s = max(0.08, ev.duration_beats * sec_per_beat)
        n = min(total_samples - s0, int(round((dur_s + 0.25) * sr)))
        if s0 >= total_samples or n <= 16:
            continue
        t = torch.arange(n, dtype=torch.float32) / float(sr)
        vel = (ev.velocity / 127.0) * 0.35

        if is_drums:
            if ev.midi_pitch in (35, 36):  # Kick
                freq = 120.0 * torch.exp(-18.0 * t) + 46.0
                phase = 2.0 * math.pi * torch.cumsum(freq / sr, dim=0)
                sig = torch.sin(phase) * torch.exp(-9.0 * t) * vel * 1.6
            elif ev.midi_pitch in (38, 40):  # Snare
                body = torch.sin(2.0 * math.pi * 185.0 * t) * torch.exp(-22.0 * t)
                noise = torch.randn(n) * torch.exp(-16.0 * t) * 0.65
                sig = (body * 0.5 + noise) * vel * 1.2
            else:  # Hi-hat / crash
                decay = 3.5 if ev.midi_pitch == 49 else 24.0
                noise = torch.randn(n)
                hp = noise - torch.roll(noise, 1)
                sig = hp * torch.exp(-decay * t) * vel * 0.55
            out[0, s0 : s0 + n] += sig
            out[1, s0 : s0 + n] += sig
        else:
            f0 = 440.0 * (2.0 ** ((ev.midi_pitch - 69) / 12.0))
            # Multi-harmonic warm tone with exponential pluck/bow envelope
            attack = torch.clamp(t / 0.015, 0.0, 1.0)
            decay_rate = 3.5 if any(k in instrument_name for k in ("guitar", "guzheng", "piano", "koto")) else 0.8
            env = attack * torch.exp(-decay_rate * torch.clamp(t - 0.015, min=0.0))
            sig = torch.zeros(n, dtype=torch.float32)
            for k in range(1, 9):
                if k * f0 < sr * 0.45:
                    sig += (1.0 / (k ** 1.3)) * torch.sin(2.0 * math.pi * k * f0 * t)
            sig = sig * env * vel
            out[0, s0 : s0 + n] += sig * 0.96
            out[1, s0 : s0 + n] += sig * 1.0
    return out


def render_instrument_stem(
    events: list[NoteEvent],
    instrument_name: str,
    bpm: float,
    total_samples: int,
    sr: int = 44100,
    is_drums: bool = False,
    pan: int = 64,
) -> torch.Tensor:
    """Renders a stereo [2, total_samples] stem using FluidSynth + Studio SF2, or physical fallback."""
    if not events:
        return torch.zeros(2, total_samples, dtype=torch.float32)

    exe, sf_path = find_fluidsynth_and_soundfont()
    if exe is None or sf_path is None:
        return _physical_fallback_render(events, bpm, total_samples, sr, is_drums, instrument_name)

    gm_prog = INSTRUMENT_TO_GM.get(instrument_name, 0)
    channel = 9 if is_drums else 0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        mid_p = tmp_p / "stem.mid"
        wav_p = tmp_p / "stem.wav"
        write_midi_file(mid_p, events, bpm=bpm, gm_program=gm_prog, channel=channel, pan=pan)

        cmd = [
            str(exe),
            "-ni",
            "-g",
            "0.85",
            "-r",
            str(sr),
            "-F",
            str(wav_p),
            str(sf_path),
            str(mid_p),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not wav_p.exists():
            return _physical_fallback_render(events, bpm, total_samples, sr, is_drums, instrument_name)

        arr, file_sr = sf.read(str(wav_p), dtype="float32", always_2d=True)
        wav = torch.from_numpy(arr.T)  # [C, L]
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        elif wav.shape[0] > 2:
            wav = wav[:2]

    if wav.shape[-1] >= total_samples:
        return wav[:, :total_samples]
    out = torch.zeros(2, total_samples, dtype=torch.float32)
    out[:, : wav.shape[-1]] = wav
    return out


def render_expressive_vocal_sf2(
    events: list[NoteEvent],
    bpm: float,
    total_samples: int,
    sr: int = 44100,
    gm_program: int = 53,
    octave_shift: int = 0,
    pan: int = 64,
) -> torch.Tensor:
    """Renders real human voice SF2 samples with pitch-scoop, vibrato, and CC11 phrasing."""
    if not events:
        return torch.zeros(2, total_samples, dtype=torch.float32)
    exe, sf_path = find_fluidsynth_and_soundfont()
    if exe is None or sf_path is None:
        return torch.zeros(2, total_samples, dtype=torch.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        mid_p = tmp_p / "vocal.mid"
        wav_p = tmp_p / "vocal.wav"
        write_expressive_vocal_midi(
            mid_p, events, bpm=bpm, gm_program=gm_program, channel=0, pan=pan, octave_shift=octave_shift
        )
        cmd = [str(exe), "-ni", "-g", "0.95", "-r", str(sr), "-F", str(wav_p), str(sf_path), str(mid_p)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not wav_p.exists():
            return torch.zeros(2, total_samples, dtype=torch.float32)
        arr, _ = sf.read(str(wav_p), dtype="float32", always_2d=True)
        wav = torch.from_numpy(arr.T)
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        elif wav.shape[0] > 2:
            wav = wav[:2]

    if wav.shape[-1] >= total_samples:
        return wav[:, :total_samples]
    out = torch.zeros(2, total_samples, dtype=torch.float32)
    out[:, : wav.shape[-1]] = wav
    return out
