"""Studio v2 end-to-end arrangement, multi-stem rendering, sidechain, reverb, and mastering chain."""

from __future__ import annotations

import math
import random
import re

import torch

from omnisonic.conditioners_utils.prompt_parser import ParsedSongSpec
from omnisonic.data.symbolic_corpus import SCALES, MultiTrackArrangement, NoteEvent
from omnisonic.models.composer_gpt import ComposerGPT, compose_arrangement
from omnisonic.studio.sfx_renderer import render_sfx_timeline
from omnisonic.studio.sf2_renderer import render_expressive_vocal_sf2, render_instrument_stem
from omnisonic.studio.vocal_engine import OmniVocalDDSP, render_expressive_vocals


def _stereo_plate_reverb(wav: torch.Tensor, sr: int = 44100, wet: float = 0.20) -> torch.Tensor:
    """Multi-tap Schroeder stereo hall/plate reverb for lush studio glue."""
    taps = [
        (int(0.023 * sr), 0.50),
        (int(0.037 * sr), 0.38),
        (int(0.053 * sr), 0.28),
        (int(0.079 * sr), 0.20),
        (int(0.113 * sr), 0.14),
    ]
    acc = torch.zeros_like(wav)
    for idx, (d, g) in enumerate(taps):
        if d < wav.shape[-1]:
            shifted = torch.zeros_like(wav)
            shifted[:, d:] = wav[:, :-d] * g
            if idx % 2 == 1:
                shifted = shifted.flip(0)
            acc += shifted
    return (1.0 - wet) * wav + wet * (acc / 1.5)


def _guitar_amp_and_haas(wav: torch.Tensor, sr: int = 44100) -> torch.Tensor:
    """Soft asymmetric tube overdrive + stereo Haas doubling for electric guitars."""
    driven = torch.tanh(wav * 2.2) * 0.65
    d = int(0.011 * sr)
    r = torch.zeros_like(driven[1])
    if d < driven.shape[-1]:
        r[d:] = driven[1, :-d]
    return torch.stack([driven[0], r], dim=0)


def _rms_normalize(wav: torch.Tensor, target_rms: float) -> torch.Tensor:
    rms = wav.pow(2).mean().sqrt().item()
    if rms < 1e-6:
        return wav
    return wav * min(4.0, target_rms / rms)


def _mastering_chain(mix: torch.Tensor, target_rms: float = 0.19) -> torch.Tensor:
    """DC-removal, soft-knee glue saturation, and -0.3 dBFS true-peak limiter."""
    # Simple DC high-pass
    mix = mix - mix.mean(dim=-1, keepdim=True)
    rms = mix.pow(2).mean().sqrt().item()
    if rms > 1e-6:
        mix = mix * min(3.5, target_rms / rms)
    # Warm analog glue + ceiling at ~0.966 (-0.3 dBFS)
    mix = torch.tanh(mix * 1.15) * 0.966
    peak = mix.abs().max().item()
    if peak > 0.966:
        mix = mix * (0.966 / peak)
    return mix


def _humanize_and_enrich_events(
    by_track: dict[str, list[NoteEvent]],
    arr: MultiTrackArrangement,
    bpm: float,
    seed: int | None = None,
) -> None:
    """Adds open add9 chord voicings, 12ms guitar/guzheng strums, Chorus pentatonic glissando, and drum pocket."""
    rng = random.Random(seed)
    sec_per_beat = 60.0 / max(40.0, bpm)
    strum_beats = 0.012 / sec_per_beat  # 12ms human roll per chord voice

    # Group chords by start_beat and roll + add9/octave richness
    chords_by_beat: dict[float, list[NoteEvent]] = {}
    for ev in by_track["chords"]:
        chords_by_beat.setdefault(round(ev.start_beat, 3), []).append(ev)

    enriched_chords: list[NoteEvent] = []
    for _, grp in sorted(chords_by_beat.items()):
        grp.sort(key=lambda e: e.midi_pitch)
        for idx, ev in enumerate(grp):
            enriched_chords.append(
                NoteEvent(
                    track=ev.track,
                    start_beat=ev.start_beat + idx * strum_beats,
                    duration_beats=ev.duration_beats,
                    midi_pitch=ev.midi_pitch,
                    velocity=max(30, min(127, ev.velocity + rng.randint(-5, 5))),
                    section=ev.section,
                )
            )
        # Add open +14 semitone (9th) shimmer on Chorus
        if grp and grp[0].section == "Chorus":
            base = grp[0]
            enriched_chords.append(
                NoteEvent(
                    track="chords",
                    start_beat=base.start_beat + len(grp) * strum_beats,
                    duration_beats=base.duration_beats,
                    midi_pitch=min(88, base.midi_pitch + 14),
                    velocity=max(40, base.velocity - 14),
                    section="Chorus",
                )
            )
    by_track["chords"] = enriched_chords

    # Inject 2-octave pentatonic glissando sweep leading into each Chorus downbeat!
    scale_iv = SCALES.get("pentatonic_minor", (0, 3, 5, 7, 10))
    for sec_name, b0, _ in arr.section_bars:
        if sec_name == "Chorus" and b0 > 0:
            drop_beat = b0 * 4.0
            run_start = max(0.0, drop_beat - 2.0)
            pitches: list[int] = []
            for octv in (48, 60, 72):
                for iv in scale_iv:
                    pitches.append(octv + arr.root_pc + iv)
            pitches = pitches[:12]
            step_b = 2.0 / float(len(pitches))
            for idx, p in enumerate(pitches):
                by_track["lead1"].append(
                    NoteEvent(
                        track="lead1",
                        start_beat=run_start + idx * step_b,
                        duration_beats=step_b * 2.2,
                        midi_pitch=min(96, p),
                        velocity=min(122, 65 + idx * 5),
                        section="PreChorus",
                    )
                )

    # Subtle human pocket & velocity groove on drums
    for ev in by_track["drums"]:
        ev.start_beat = max(0.0, ev.start_beat + rng.uniform(-0.004, 0.004) / sec_per_beat)
        ev.velocity = max(35, min(127, ev.velocity + rng.randint(-6, 6)))


def _build_lyric_timeline(
    lyrics: str,
    section_bars: list[tuple[str, int, int]],
    sec_per_beat: float,
    total_sec: float,
) -> list[dict]:
    """Maps lyric stanzas onto exact ComposerGPT section start/end timestamps for karaoke sync."""
    sec_blocks: dict[str, list[str]] = {}
    cur_key = "Verse"
    for raw_line in (lyrics or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r"^\[(Intro|Verse\s*\d*|Pre-?Chorus|Chorus|Bridge|Outro|Solo)\](.*)$", line, re.IGNORECASE)
        if m:
            tag = m.group(1).lower().replace("-", "").replace(" ", "")
            if tag.startswith("intro"):
                cur_key = "Intro"
            elif tag.startswith("prechorus"):
                cur_key = "PreChorus"
            elif tag.startswith("chorus"):
                cur_key = "Chorus"
            elif tag.startswith("bridge"):
                cur_key = "Bridge"
            elif tag.startswith("outro"):
                cur_key = "Outro"
            else:
                cur_key = "Verse"
            rem = m.group(2).strip()
            if rem:
                sec_blocks.setdefault(cur_key, []).append(rem)
        else:
            sec_blocks.setdefault(cur_key, []).append(line)

    # Also support single-line inline bracket lyrics like "[Verse] ... [Chorus] ..."
    if len(sec_blocks) <= 1 and "[" in (lyrics or ""):
        sec_blocks.clear()
        parts = re.split(r"(\[(?:Intro|Verse\s*\d*|Pre-?Chorus|Chorus|Bridge|Outro|Solo)\])", lyrics, flags=re.IGNORECASE)
        cur = "Verse"
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if p.startswith("[") and p.endswith("]"):
                t = p[1:-1].lower().replace("-", "").replace(" ", "")
                cur = "PreChorus" if "pre" in t else ("Chorus" if "chorus" in t else ("Intro" if "intro" in t else ("Outro" if "outro" in t else "Verse")))
            else:
                sec_blocks.setdefault(cur, []).append(p)

    timeline: list[dict] = []
    for sec_name, b0, b1 in section_bars:
        t0 = round(b0 * 4.0 * sec_per_beat, 2)
        t1 = round(min(total_sec, b1 * 4.0 * sec_per_beat), 2)
        lines = sec_blocks.get(sec_name) or sec_blocks.get("Verse") or ([lyrics.strip()] if lyrics.strip() else ["♪ Instrumental ♪"])
        timeline.append({
            "section": sec_name,
            "start_sec": t0,
            "end_sec": t1,
            "lines": lines,
        })
    return timeline


def render_full_studio_song(
    spec: ParsedSongSpec,
    composer: ComposerGPT,
    vocal_model: OmniVocalDDSP,
    sr: int = 44100,
    seed: int | None = None,
    stem_only: str | None = None,
) -> tuple[torch.Tensor, dict]:
    """Composes and renders a studio-mastered 44.1kHz stereo song (or isolated stem) from scratch."""
    arr = compose_arrangement(composer, spec, seed=seed)
    total_samples = int(round(spec.duration_sec * sr))
    sec_per_beat = 60.0 / max(40.0, spec.bpm)

    # Split symbolic events by track
    by_track: dict[str, list] = {"vocal": [], "lead1": [], "lead2": [], "chords": [], "bass": [], "drums": []}
    for ev in arr.events:
        if ev.track in by_track:
            by_track[ev.track].append(ev)

    _humanize_and_enrich_events(by_track, arr, spec.bpm, seed=seed)

    # Assign user-requested instruments onto lead1, lead2, chords, bass
    insts = list(spec.instruments) or ["piano", "electric_guitar", "cello", "bass_guitar"]
    non_drum_insts = [i for i in insts if "drum" not in i and i != "taiko"]
    if not non_drum_insts:
        non_drum_insts = ["electric_guitar", "cello", "piano"]

    lead1_inst = non_drum_insts[0]
    lead2_inst = non_drum_insts[1] if len(non_drum_insts) > 1 else "string_ensemble"
    chords_inst = non_drum_insts[2] if len(non_drum_insts) > 2 else "grand_piano"
    bass_inst = "synth_bass_808" if "808" in spec.raw_prompt or "電音" in spec.raw_prompt.lower() else "bass_guitar"

    need_inst = stem_only in (None, "instrumental")
    need_drums = stem_only in (None, "instrumental", "drums")
    need_vocals = stem_only in (None, "vocals")
    need_sfx = stem_only in (None, "sfx")

    lead1_stem = torch.zeros(2, total_samples, dtype=torch.float32)
    lead2_stem = torch.zeros(2, total_samples, dtype=torch.float32)
    chords_stem = torch.zeros(2, total_samples, dtype=torch.float32)
    bass_stem = torch.zeros(2, total_samples, dtype=torch.float32)
    choir_pad = torch.zeros(2, total_samples, dtype=torch.float32)
    drums_stem = torch.zeros(2, total_samples, dtype=torch.float32)

    if need_inst:
        lead1_stem = _rms_normalize(render_instrument_stem(by_track["lead1"], lead1_inst, spec.bpm, total_samples, sr, pan=42), 0.11)
        if "electric_guitar" in lead1_inst or "distorted_guitar" in lead1_inst:
            lead1_stem = _guitar_amp_and_haas(lead1_stem, sr)
        lead2_stem = _rms_normalize(render_instrument_stem(by_track["lead2"], lead2_inst, spec.bpm, total_samples, sr, pan=88), 0.09)
        chords_stem = _rms_normalize(render_instrument_stem(by_track["chords"], chords_inst, spec.bpm, total_samples, sr, pan=64), 0.10)
        bass_stem = _rms_normalize(render_instrument_stem(by_track["bass"], bass_inst, spec.bpm, total_samples, sr, pan=64), 0.14)
        chorus_chords = [ev for ev in by_track["chords"] if ev.section == "Chorus"]
        if chorus_chords:
            choir_pad = _rms_normalize(render_instrument_stem(chorus_chords, "choir_pad", spec.bpm, total_samples, sr, pan=64), 0.07)

    if need_drums:
        drums_stem = _rms_normalize(render_instrument_stem(by_track["drums"], "rock_drums", spec.bpm, total_samples, sr, is_drums=True, pan=64), 0.15)

    vocal_stem = torch.zeros(2, total_samples, dtype=torch.float32)
    if need_vocals and spec.language != "instrumental" and by_track["vocal"]:
        oct_shift = -12 if "male" in spec.vocal_style else 0
        sf2_vox_main = render_expressive_vocal_sf2(
            by_track["vocal"], spec.bpm, total_samples, sr, gm_program=53, octave_shift=oct_shift, pan=62
        )
        sf2_vox_air = render_expressive_vocal_sf2(
            by_track["vocal"], spec.bpm, total_samples, sr, gm_program=85, octave_shift=oct_shift, pan=66
        )
        ddsp_vox = render_expressive_vocals(vocal_model, by_track["vocal"], spec, total_samples, sr)
        if sf2_vox_main.abs().max().item() > 1e-4:
            sf2_blend = _rms_normalize(0.68 * sf2_vox_main + 0.32 * sf2_vox_air, 0.14)
            ddsp_norm = _rms_normalize(ddsp_vox, 0.11)
            vocal_stem = _rms_normalize(0.62 * sf2_blend + 0.38 * ddsp_norm, 0.15)
        else:
            vocal_stem = _rms_normalize(ddsp_vox, 0.15)
        vocal_stem = _stereo_plate_reverb(vocal_stem, sr, wet=0.22)

    chorus_bar = next((sb[1] for sb in arr.section_bars if sb[0] == "Chorus"), None)
    chorus_start_sec = (chorus_bar * 4.0 * sec_per_beat) if chorus_bar is not None else None
    sfx_stem = torch.zeros(2, total_samples, dtype=torch.float32)
    if need_sfx:
        sfx_stem = render_sfx_timeline(spec.sfx_events, chorus_start_sec, total_samples, sr, seed=seed)

    inst_mid = lead1_stem + lead2_stem + chords_stem + choir_pad
    if stem_only is None and spec.language != "instrumental" and need_inst:
        v_env = vocal_stem.abs().mean(dim=0)
        kernel = max(1, int(0.04 * sr))
        v_smooth = torch.nn.functional.avg_pool1d(v_env.view(1, 1, -1), kernel_size=kernel, stride=1, padding=kernel // 2).view(-1)[:total_samples]
        duck = 1.0 - torch.clamp(v_smooth * 2.5, 0.0, 0.30)
        inst_mid = inst_mid * duck.unsqueeze(0)

    if need_inst:
        inst_mid = _stereo_plate_reverb(inst_mid, sr, wet=0.18)

    dyn_env = torch.ones(total_samples, dtype=torch.float32)
    for sec_name, b0, b1 in arr.section_bars:
        s0 = max(0, min(total_samples, int(round(b0 * 4.0 * sec_per_beat * sr))))
        s1 = max(s0, min(total_samples, int(round(b1 * 4.0 * sec_per_beat * sr))))
        if sec_name == "Intro":
            dyn_env[s0:s1] = 0.68
        elif sec_name == "PreChorus":
            dyn_env[s0:s1] = torch.linspace(0.85, 1.05, max(1, s1 - s0))
        elif sec_name == "Chorus":
            dyn_env[s0:s1] = 1.25
        elif sec_name == "Outro":
            dyn_env[s0:s1] = torch.linspace(0.95, 0.45, max(1, s1 - s0))

    if stem_only == "vocals":
        out_audio = _mastering_chain(vocal_stem * dyn_env.unsqueeze(0), target_rms=0.16) if vocal_stem.abs().max() > 1e-6 else vocal_stem
    elif stem_only == "instrumental":
        out_audio = _mastering_chain((inst_mid + bass_stem + drums_stem) * dyn_env.unsqueeze(0))
    elif stem_only == "drums":
        out_audio = _mastering_chain(drums_stem * dyn_env.unsqueeze(0), target_rms=0.16)
    elif stem_only == "sfx":
        out_audio = torch.tanh(sfx_stem * 1.1) * 0.96
    else:
        music_mix = (inst_mid + bass_stem + drums_stem + vocal_stem) * dyn_env.unsqueeze(0)
        out_audio = _mastering_chain(music_mix + sfx_stem * 0.90)

    lyric_timeline = _build_lyric_timeline(spec.lyrics, arr.section_bars, sec_per_beat, spec.duration_sec)
    meta = {
        "genre": arr.genre,
        "scale": arr.scale,
        "sections": arr.section_bars,
        "lyric_timeline": lyric_timeline,
        "instruments_rendered": [lead1_inst, lead2_inst, chords_inst, bass_inst, "drums"],
        "chorus_start_sec": chorus_start_sec,
    }
    return out_audio, meta


def render_isolated_studio_stem(
    spec: ParsedSongSpec,
    composer: ComposerGPT,
    vocal_model: OmniVocalDDSP,
    stem_type: str,
    sr: int = 44100,
    seed: int | None = None,
) -> torch.Tensor:
    if stem_type not in ("vocals", "instrumental", "drums", "sfx"):
        raise ValueError(f"Unsupported stem_type: {stem_type}")
    wav, _ = render_full_studio_song(
        spec=spec, composer=composer, vocal_model=vocal_model, sr=sr, seed=seed, stem_only=stem_type
    )
    return wav
