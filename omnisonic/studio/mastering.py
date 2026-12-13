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


def _fft_filter(
    wav: torch.Tensor,
    sr: int = 44100,
    hp_hz: float | None = None,
    lp_hz: float | None = None,
    lp_order: int = 4,
    bells: tuple[tuple[float, float, float], ...] = (),
) -> torch.Tensor:
    """Zero-phase FFT Butterworth high/low-pass + parametric bell EQ over [C, L] audio."""
    n = wav.shape[-1]
    if n < 16:
        return wav
    spec = torch.fft.rfft(wav, dim=-1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sr), device=wav.device, dtype=torch.float32)
    gain = torch.ones_like(freqs)
    if hp_hz is not None and hp_hz > 0.0:
        gain = gain / torch.sqrt(1.0 + (hp_hz / freqs.clamp(min=1.0)) ** 8)
        gain[0] = 0.0
    if lp_hz is not None and lp_hz > 0.0:
        gain = gain / torch.sqrt(1.0 + (freqs / lp_hz) ** (2 * lp_order))
    for fc, q, db_gain in bells:
        lin_delta = (10.0 ** (db_gain / 20.0)) - 1.0
        bw = max(40.0, fc / max(0.3, q))
        shape = 1.0 / (1.0 + ((freqs - fc) / bw) ** 2)
        gain = gain * torch.clamp(1.0 + lin_delta * shape, min=0.15)
    return torch.fft.irfft(spec * gain.unsqueeze(0), n=n, dim=-1)


def _guitar_amp_and_haas(wav: torch.Tensor, sr: int = 44100) -> torch.Tensor:
    """Tube overdrive + 4x12 speaker cabinet low-pass (4.2kHz) + stereo Haas doubling."""
    tight = _fft_filter(wav, sr, hp_hz=115.0)
    driven = torch.tanh(tight * 1.9) * 0.65
    # 6th-order 4x12 guitar cabinet rolloff kills harsh 6-16kHz GM MIDI distortion buzz
    cab = _fft_filter(driven, sr, hp_hz=105.0, lp_hz=4200.0, lp_order=6, bells=((2600.0, 1.4, -2.5),))
    d = int(0.011 * sr)
    r = torch.zeros_like(cab[1])
    if d < cab.shape[-1]:
        r[d:] = cab[1, :-d]
    return torch.stack([cab[0], r], dim=0)


def _studio_vocal_chain(ddsp_vox: torch.Tensor, sr: int, sec_per_beat: float) -> torch.Tensor:
    """Studio vocal channel strip: HPF + de-ess + smooth presence + leveling comp + 38ms pre-delay plate."""
    eq_vox = _fft_filter(
        ddsp_vox,
        sr,
        hp_hz=95.0,
        lp_hz=14500.0,
        lp_order=3,
        bells=(
            (260.0, 1.4, -2.2),    # Clean low-mid boxiness
            (2800.0, 1.2, 2.2),    # Natural presence
            (6200.0, 2.0, -2.2),   # Soft de-esser against sibilant fatigue
            (10500.0, 1.1, 1.5),   # Natural studio air
        ),
    )
    env_raw = eq_vox.abs().mean(dim=0)
    win = max(1, int(0.025 * sr))
    env = torch.nn.functional.avg_pool1d(env_raw.view(1, 1, -1), kernel_size=win, stride=1, padding=win // 2).view(-1)[: eq_vox.shape[-1]]
    thresh = float(max(0.04, env.mean().item() * 1.15))
    gain = torch.where(env > thresh, (thresh + (env - thresh) * 0.35) / env.clamp(min=1e-5), torch.ones_like(env))
    comp_vox = eq_vox * gain.unsqueeze(0)
    dry_vox = _rms_normalize(comp_vox, 0.265)
    # 38ms pre-delay before band-limited plate tail so dry consonants stay razor sharp
    wet_src = _fft_filter(dry_vox, sr, hp_hz=260.0, lp_hz=3800.0, lp_order=3)
    rev_full = _stereo_plate_reverb(wet_src, sr, wet=1.0) - wet_src
    pre_s = int(0.038 * sr)
    rev_delayed = torch.zeros_like(rev_full)
    if pre_s < rev_full.shape[-1]:
        rev_delayed[:, pre_s:] = rev_full[:, :-pre_s]
    return dry_vox + rev_delayed * 0.11


def _clamp_events_register(events: list[NoteEvent], lo_midi: int, hi_midi: int) -> list[NoteEvent]:
    """Octave-folds instrument pitches into natural warm register (eliminates screechy MIDI 89+ guitar/piano highs)."""
    out: list[NoteEvent] = []
    for ev in events:
        p = int(ev.midi_pitch)
        while p > hi_midi:
            p -= 12
        while p < lo_midi:
            p += 12
        p = max(lo_midi, min(hi_midi, p))
        out.append(
            NoteEvent(
                track=ev.track,
                start_beat=ev.start_beat,
                duration_beats=ev.duration_beats,
                midi_pitch=p,
                velocity=ev.velocity,
                section=ev.section,
            )
        )
    return out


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

    # Inject 2-octave scale-locked glissando sweep strictly inside final PreChorus vocal breath pause (beats 2.5..4.0)
    scale_iv = SCALES.get(arr.scale, (0, 3, 5, 7, 10))
    for sec_name, b0, _ in arr.section_bars:
        if sec_name == "Chorus" and b0 > 0:
            drop_beat = b0 * 4.0
            run_start = max(0.0, drop_beat - 1.4)
            pitches: list[int] = []
            for octv in (48, 60, 72):
                for iv in scale_iv:
                    pitches.append(octv + arr.root_pc + iv)
            pitches = pitches[:8]
            step_b = 1.4 / float(len(pitches))
            for idx, p in enumerate(pitches):
                by_track["lead1"].append(
                    NoteEvent(
                        track="lead1",
                        start_beat=run_start + idx * step_b,
                        duration_beats=step_b * 2.0,
                        midi_pitch=min(84, p),
                        velocity=min(115, 65 + idx * 5),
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

    # Assign user-requested instruments strictly by musical role & clamp registers cleanly
    insts = list(spec.instruments) or ["piano", "electric_guitar", "cello", "bass_guitar"]
    non_drum_insts = [i for i in insts if "drum" not in i and i != "taiko" and "bass" not in i]
    if not non_drum_insts:
        non_drum_insts = ["electric_guitar", "cello", "piano"]

    # Featured solo goes on lead1; polyphonic band harmony goes on chords (never plucked guzheng block chords!)
    melodic_priority = ("guzheng", "koto", "violin", "solo_violin", "erhu", "dizi", "flute", "synth_lead", "electric_guitar", "piano")
    lead1_inst = next((m for m in melodic_priority if m in non_drum_insts), non_drum_insts[0])
    rem_insts = [i for i in non_drum_insts if i != lead1_inst]
    lead2_inst = next((i for i in ("cello", "solo_cello", "string_ensemble", "erhu", "viola") if i in rem_insts), rem_insts[0] if rem_insts else "cello")
    is_rock_or_anime = arr.genre in ("rock", "anime_rock") or any("guitar" in i for i in insts)
    chords_inst = "warm_pad" if arr.genre == "edm" else "grand_piano"
    bass_inst = "synth_bass_808" if "808" in spec.raw_prompt or "電音" in spec.raw_prompt.lower() or arr.genre == "edm" else "bass_guitar"

    lead1_evs = _clamp_events_register(by_track["lead1"], 55, 76)
    lead2_evs = _clamp_events_register(by_track["lead2"], 48, 65)
    chord_evs = _clamp_events_register(by_track["chords"], 48, 70)
    bass_evs = _clamp_events_register(by_track["bass"], 31, 50)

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
        lead1_stem = _rms_normalize(render_instrument_stem(lead1_evs, lead1_inst, spec.bpm, total_samples, sr, pan=28), 0.064)
        if "electric_guitar" in lead1_inst or "distorted_guitar" in lead1_inst:
            lead1_stem = _guitar_amp_and_haas(lead1_stem, sr)
        lead2_stem = _rms_normalize(render_instrument_stem(lead2_evs, lead2_inst, spec.bpm, total_samples, sr, pan=100), 0.055)
        if is_rock_or_anime:
            rhythm_gtr_evs = _clamp_events_register(by_track["chords"], 43, 60)
            rhythm_gtr = _rms_normalize(render_instrument_stem(rhythm_gtr_evs, "electric_guitar", spec.bpm, total_samples, sr, pan=36), 0.055)
            rhythm_gtr = _guitar_amp_and_haas(rhythm_gtr, sr)
            piano_ch = _rms_normalize(render_instrument_stem(chord_evs, chords_inst, spec.bpm, total_samples, sr, pan=92), 0.048)
            chords_stem = rhythm_gtr + piano_ch
        else:
            chords_stem = _rms_normalize(render_instrument_stem(chord_evs, chords_inst, spec.bpm, total_samples, sr, pan=64), 0.062)
        bass_stem = _rms_normalize(render_instrument_stem(bass_evs, bass_inst, spec.bpm, total_samples, sr, pan=64), 0.095)
        bass_stem = _fft_filter(bass_stem, sr, hp_hz=35.0, lp_hz=2200.0, lp_order=3, bells=((85.0, 1.3, 2.5),))
        chorus_chords = [ev for ev in chord_evs if ev.section == "Chorus"]
        if chorus_chords:
            choir_pad = _rms_normalize(render_instrument_stem(chorus_chords, "choir_pad", spec.bpm, total_samples, sr, pan=64), 0.040)

    if need_drums:
        drums_stem = _rms_normalize(render_instrument_stem(by_track["drums"], "rock_drums", spec.bpm, total_samples, sr, is_drums=True, pan=64), 0.105)
        drums_stem = _fft_filter(drums_stem, sr, hp_hz=35.0, bells=((68.0, 1.4, 3.0), (380.0, 1.5, -2.5), (6800.0, 1.2, 2.0)))

    vocal_stem = torch.zeros(2, total_samples, dtype=torch.float32)
    if need_vocals and spec.language != "instrumental" and by_track["vocal"]:
        ddsp_vox = render_expressive_vocals(
            vocal_model,
            by_track["vocal"],
            spec,
            total_samples,
            sr,
            root_pc=arr.root_pc,
            scale=arr.scale,
            section_bars=arr.section_bars,
        )
        vocal_stem = _studio_vocal_chain(ddsp_vox, sr, sec_per_beat)

    chorus_bar = next((sb[1] for sb in arr.section_bars if sb[0] == "Chorus"), None)
    chorus_start_sec = (chorus_bar * 4.0 * sec_per_beat) if chorus_bar is not None else None
    sfx_stem = torch.zeros(2, total_samples, dtype=torch.float32)
    if need_sfx:
        sfx_stem = render_sfx_timeline(spec.sfx_events, chorus_start_sec, total_samples, sr, seed=seed)
        sfx_peak = float(sfx_stem.abs().max().item())
        if sfx_peak > 0.45:
            sfx_stem = sfx_stem * (0.45 / sfx_peak)

    # Kick-to-Bass Sidechain Ducking (<120Hz drum punch carves sub pocket in bass)
    if need_inst and need_drums and bass_stem.abs().max() > 1e-6 and drums_stem.abs().max() > 1e-6:
        kick_low = _fft_filter(drums_stem, sr, lp_hz=120.0, lp_order=4).abs().mean(dim=0)
        k_win = max(1, int(0.030 * sr))
        k_env = torch.nn.functional.avg_pool1d(kick_low.view(1, 1, -1), kernel_size=k_win, stride=1, padding=k_win // 2).view(-1)[:total_samples]
        k_norm = k_env / max(0.05, float(k_env.max().item()))
        bass_stem = bass_stem * (1.0 - torch.clamp(k_norm * 0.42, 0.0, 0.42)).unsqueeze(0)

    inst_mid = lead1_stem + lead2_stem + chords_stem + choir_pad
    if need_inst and inst_mid.abs().max() > 1e-6:
        # Clean sub-130Hz rumble from melodic stems + subtle 2.9kHz presence pocket for singer clarity
        bells = ((2900.0, 1.3, -3.0),) if (spec.language != "instrumental") else ()
        inst_mid = _fft_filter(inst_mid, sr, hp_hz=130.0, bells=bells)

    if stem_only is None and spec.language != "instrumental" and vocal_stem.abs().max() > 1e-5:
        v_env = vocal_stem.abs().mean(dim=0)
        kernel = max(1, int(0.035 * sr))
        v_smooth = torch.nn.functional.avg_pool1d(v_env.view(1, 1, -1), kernel_size=kernel, stride=1, padding=kernel // 2).view(-1)[:total_samples]
        if need_inst:
            # Mid-Channel Vocal Pocket Ducking: carve -6.5dB center pocket for human lead vocals while keeping Side stereo wide!
            duck = 1.0 - torch.clamp(v_smooth * 3.2, 0.0, 0.53)
            mid_ch = 0.5 * (inst_mid[0] + inst_mid[1]) * duck
            side_ch = 0.5 * (inst_mid[0] - inst_mid[1])
            inst_mid = torch.stack([mid_ch + side_ch, mid_ch - side_ch], dim=0)
        if need_sfx and sfx_stem.abs().max() > 1e-5:
            # Vocal-to-SFX Sidechain Ducking (-15dB when singing so storm/rain/blade never drown lyrics!)
            sfx_duck = 1.0 - torch.clamp(v_smooth * 3.8, 0.0, 0.82)
            sfx_stem = sfx_stem * sfx_duck.unsqueeze(0)

    if need_inst:
        inst_mid = _stereo_plate_reverb(inst_mid, sr, wet=0.18)

    inst_dyn = torch.ones(total_samples, dtype=torch.float32)
    vox_dyn = torch.ones(total_samples, dtype=torch.float32)
    for sec_name, b0, b1 in arr.section_bars:
        s0 = max(0, min(total_samples, int(round(b0 * 4.0 * sec_per_beat * sr))))
        s1 = max(s0, min(total_samples, int(round(b1 * 4.0 * sec_per_beat * sr))))
        n_s = max(1, s1 - s0)
        if sec_name == "Intro":
            inst_dyn[s0:s1] = 0.72
            vox_dyn[s0:s1] = 0.85
        elif sec_name == "Verse":
            inst_dyn[s0:s1] = 0.76
            vox_dyn[s0:s1] = 1.06
        elif sec_name == "PreChorus":
            inst_dyn[s0:s1] = torch.linspace(0.84, 1.06, n_s)
            vox_dyn[s0:s1] = 1.10
        elif sec_name == "Chorus":
            inst_dyn[s0:s1] = 1.24
            vox_dyn[s0:s1] = 1.16
        elif sec_name == "Outro":
            inst_dyn[s0:s1] = torch.linspace(0.92, 0.42, n_s)
            vox_dyn[s0:s1] = 0.90

    if stem_only == "vocals":
        out_audio = _mastering_chain(vocal_stem * vox_dyn.unsqueeze(0), target_rms=0.24) if vocal_stem.abs().max() > 1e-6 else vocal_stem
    elif stem_only == "instrumental":
        out_audio = _mastering_chain((inst_mid + bass_stem + drums_stem) * inst_dyn.unsqueeze(0))
    elif stem_only == "drums":
        out_audio = _mastering_chain(drums_stem * inst_dyn.unsqueeze(0), target_rms=0.16)
    elif stem_only == "sfx":
        out_audio = torch.tanh(sfx_stem * 1.1) * 0.96
    else:
        music_mix = (inst_mid + bass_stem + drums_stem) * inst_dyn.unsqueeze(0) + vocal_stem * vox_dyn.unsqueeze(0)
        out_audio = _mastering_chain(music_mix + sfx_stem * 0.58)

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
