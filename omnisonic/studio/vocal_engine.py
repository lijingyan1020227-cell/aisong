"""From-scratch OmniVocalDDSP: differentiable harmonic-plus-noise singing voice synthesizer."""

from __future__ import annotations

import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from omnisonic.conditioners_utils.prompt_parser import ParsedSongSpec
from omnisonic.data.symbolic_corpus import NoteEvent

VOWEL_IDS = {"ah": 0, "eh": 1, "ee": 2, "oh": 3, "oo": 4, "mm": 5, "air": 6}

# Classical human singing formant centers (Hz) and bandwidths (Hz) + 2.9kHz Singer's Formant
VOWEL_FORMANTS: dict[int, tuple[tuple[float, float, float], ...]] = {
    0: ((730.0, 90.0, 1.0), (1090.0, 110.0, 0.72), (2440.0, 140.0, 0.40), (2950.0, 180.0, 0.45)),  # ah
    1: ((530.0, 80.0, 1.0), (1840.0, 120.0, 0.68), (2480.0, 150.0, 0.42), (2950.0, 180.0, 0.42)),  # eh
    2: ((290.0, 65.0, 1.0), (2290.0, 130.0, 0.65), (3010.0, 160.0, 0.50), (3300.0, 200.0, 0.35)),  # ee
    3: ((500.0, 80.0, 1.0), (880.0, 100.0, 0.68), (2410.0, 140.0, 0.35), (2900.0, 180.0, 0.42)),   # oh
    4: ((320.0, 70.0, 1.0), (870.0, 100.0, 0.52), (2240.0, 140.0, 0.28), (2880.0, 180.0, 0.35)),   # oo
    5: ((270.0, 75.0, 1.0), (1150.0, 140.0, 0.25), (2300.0, 180.0, 0.14), (2900.0, 200.0, 0.16)),  # mm
    6: ((1200.0, 400.0, 0.3), (3800.0, 800.0, 0.8), (5800.0, 1100.0, 0.6), (7800.0, 1400.0, 0.3)), # air/cons
}


def compute_target_harmonic_envelope(
    f0_hz: torch.Tensor,      # [B, F]
    vowel_ids: torch.Tensor,  # [B, F]
    n_harmonics: int = 64,
    sr: int = 44100,
) -> torch.Tensor:
    """Computes physical vocal-tract Lorentzian formant resonance envelope at each harmonic k*f0."""
    device = f0_hz.device
    k = torch.arange(1, n_harmonics + 1, device=device, dtype=torch.float32).view(1, 1, n_harmonics)
    harm_freqs = f0_hz.unsqueeze(-1) * k  # [B, F, K]
    spectral_tilt = 1.0 / (k ** 0.72)     # Glottal source -4.3 dB/oct rolloff

    env = torch.zeros_like(harm_freqs)
    for vid, peaks in VOWEL_FORMANTS.items():
        mask = (vowel_ids == vid).unsqueeze(-1).float()
        if not mask.any():
            continue
        v_resp = torch.zeros_like(harm_freqs)
        for fc, bw, amp in peaks:
            v_resp = v_resp + amp / (1.0 + ((harm_freqs - fc) / bw) ** 2)
        env = env + mask * v_resp

    raw = spectral_tilt * env
    nyq_mask = (harm_freqs < (sr * 0.46)).float()
    raw = raw * nyq_mask
    # Normalize sum of harmonic amplitudes to 1.0 per frame
    return raw / raw.sum(dim=-1, keepdim=True).clamp(min=1e-6)


class _DDSPBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=5, dilation=dilation, padding=2 * dilation)
        self.norm = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.gelu(self.norm(self.conv1(x))))


class OmniVocalDDSP(nn.Module):
    """From-scratch Harmonic + Filtered-Noise Neural Singing Synthesizer (hop=441 @ 44.1kHz)."""

    def __init__(
        self,
        n_harmonics: int = 64,
        n_noise_bands: int = 65,
        hidden_dim: int = 192,
        hop_length: int = 441,
        sample_rate: int = 44100,
    ) -> None:
        super().__init__()
        self.n_harmonics = n_harmonics
        self.n_noise_bands = n_noise_bands
        self.hop_length = hop_length
        self.sample_rate = sample_rate

        self.vowel_emb = nn.Embedding(8, 48)
        self.style_emb = nn.Embedding(24, 48)
        self.in_proj = nn.Conv1d(3 + 48 + 48, hidden_dim, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(
            _DDSPBlock(hidden_dim, 1),
            _DDSPBlock(hidden_dim, 2),
            _DDSPBlock(hidden_dim, 4),
            _DDSPBlock(hidden_dim, 8),
        )
        self.harm_head = nn.Conv1d(hidden_dim, n_harmonics, kernel_size=1)
        self.amp_head = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.noise_head = nn.Conv1d(hidden_dim, n_noise_bands, kernel_size=1)

    def predict_controls(
        self,
        f0_hz: torch.Tensor,      # [B, F]
        loudness: torch.Tensor,   # [B, F] in [0..1]
        uv_flag: torch.Tensor,    # [B, F] 1=voiced, 0=unvoiced
        vowel_ids: torch.Tensor,  # [B, F]
        style_ids: torch.Tensor,  # [B, F]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_f0 = torch.log2(f0_hz.clamp(min=40.0) / 220.0)
        v_e = self.vowel_emb(vowel_ids).transpose(1, 2)
        s_e = self.style_emb(style_ids).transpose(1, 2)
        x = torch.cat([log_f0.unsqueeze(1), loudness.unsqueeze(1), uv_flag.unsqueeze(1), v_e, s_e], dim=1)
        h = self.blocks(F.gelu(self.in_proj(x)))

        harm_dist = F.softmax(self.harm_head(h), dim=1).transpose(1, 2)  # [B, F, K]
        harm_gain = F.softplus(self.amp_head(h)).squeeze(1)              # [B, F]
        noise_mag = torch.sigmoid(self.noise_head(h)).transpose(1, 2) * 0.15  # [B, F, N]
        return harm_dist, harm_gain, noise_mag

    def synthesize(
        self,
        f0_hz: torch.Tensor,
        loudness: torch.Tensor,
        uv_flag: torch.Tensor,
        vowel_ids: torch.Tensor,
        style_ids: torch.Tensor,
        use_physical_blend: float = 0.55,
    ) -> torch.Tensor:
        """Synthesizes 44.1kHz mono singing signal [B, L] with zero aliasing."""
        b, n_frames = f0_hz.shape
        target_len = n_frames * self.hop_length
        harm_dist, harm_gain, noise_mag = self.predict_controls(f0_hz, loudness, uv_flag, vowel_ids, style_ids)

        if use_physical_blend > 0.0:
            phys_dist = compute_target_harmonic_envelope(f0_hz, vowel_ids, self.n_harmonics, self.sample_rate)
            harm_dist = (1.0 - use_physical_blend) * harm_dist + use_physical_blend * phys_dist

        # Upsample frame controls to sample rate
        f0_up = F.interpolate(f0_hz.unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)
        uv_up = F.interpolate(uv_flag.unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)
        amp_up = F.interpolate((loudness * (0.4 + 0.6 * harm_gain)).unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)

        # Fundamental phase integration
        phase0 = 2.0 * math.pi * torch.cumsum(f0_up / float(self.sample_rate), dim=-1)

        # Sum harmonics in chunks to keep VRAM < 300MB even on 60s songs
        harm_audio = torch.zeros(b, target_len, device=f0_hz.device, dtype=torch.float32)
        chunk_k = 16
        for k0 in range(0, self.n_harmonics, chunk_k):
            k1 = min(self.n_harmonics, k0 + chunk_k)
            ks = torch.arange(k0 + 1, k1 + 1, device=f0_hz.device, dtype=torch.float32).view(1, -1, 1)
            dist_chunk = F.interpolate(harm_dist[:, :, k0:k1].transpose(1, 2), size=target_len, mode="linear", align_corners=False)
            nyq = (f0_up.unsqueeze(1) * ks < (self.sample_rate * 0.46)).float()
            harm_audio = harm_audio + (dist_chunk * nyq * torch.sin(phase0.unsqueeze(1) * ks)).sum(dim=1)

        harm_audio = harm_audio * amp_up * uv_up

        # Filtered breath & consonant noise (voiced aspiration + unvoiced bursts)
        white = torch.randn(b, target_len, device=f0_hz.device, dtype=torch.float32)
        n_fft = 1024  # win_length >= hop_length (441) required by torch.istft
        win = torch.hann_window(n_fft, device=f0_hz.device)
        spec_w = torch.stft(white, n_fft=n_fft, hop_length=self.hop_length, win_length=n_fft, window=win, return_complex=True)
        n_bins, n_stft_frames = spec_w.shape[-2], spec_w.shape[-1]
        # Interpolate [B, F, 65] -> [B, 513, n_stft_frames]
        n_mag_up = F.interpolate(
            noise_mag.transpose(1, 2).unsqueeze(1),
            size=(n_bins, n_stft_frames),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        spec_filt = spec_w * n_mag_up
        noise_audio = torch.istft(spec_filt, n_fft=n_fft, hop_length=self.hop_length, win_length=n_fft, window=win, length=target_len)

        breath_gate = F.interpolate((loudness * (1.2 - 0.85 * uv_flag)).unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)
        return harm_audio + noise_audio * breath_gate * 0.45


_VOWEL_TAG_RE = re.compile(r"<vocalise:(ah|eh|ee|oh|oo|mm|la)>")


def _lyrics_to_vowel_sequence(lyrics: str, n_notes: int) -> list[int]:
    if n_notes <= 0:
        return []
    vowels: list[int] = []
    # Parse explicit vocalise tags or infer natural vowel rotation from CJK/Japanese/English syllables
    for m in _VOWEL_TAG_RE.finditer(lyrics):
        tag = m.group(1)
        vowels.append(VOWEL_IDS.get("ah" if tag == "la" else tag, 0))
    if not vowels:
        for ch in lyrics:
            if ch.isspace() or ch in "[]<>|,.，。":
                continue
            low = ch.lower()
            if low in "a":
                vowels.append(VOWEL_IDS["ah"])
            elif low in "e":
                vowels.append(VOWEL_IDS["eh"])
            elif low in "i":
                vowels.append(VOWEL_IDS["ee"])
            elif low in "o":
                vowels.append(VOWEL_IDS["oh"])
            elif low in "u":
                vowels.append(VOWEL_IDS["oo"])
            elif ord(ch) > 127:
                # Natural singing vowel distribution for Chinese/Japanese syllables (a/o/e/i/u)
                vowels.append([0, 0, 3, 1, 2, 4][ord(ch) % 6])
    if not vowels:
        vowels = [0, 3, 0, 2, 0, 4]
    return [vowels[i % len(vowels)] for i in range(n_notes)]


@torch.no_grad()
def render_expressive_vocals(
    vocal_model: OmniVocalDDSP,
    vocal_events: list[NoteEvent],
    spec: ParsedSongSpec,
    total_samples: int,
    sr: int = 44100,
    hop_length: int = 441,
) -> torch.Tensor:
    """Renders stereo double-tracked expressive singing vocals locked to ComposerGPT melody."""
    if not vocal_events or spec.language == "instrumental":
        return torch.zeros(2, total_samples, dtype=torch.float32)

    device = next(vocal_model.parameters()).device
    n_frames = max(1, (total_samples + hop_length - 1) // hop_length)
    sec_per_beat = 60.0 / max(40.0, spec.bpm)
    frame_dt = hop_length / float(sr)

    f0_hz = torch.full((1, n_frames), 261.63, device=device, dtype=torch.float32)
    loudness = torch.zeros((1, n_frames), device=device, dtype=torch.float32)
    uv_flag = torch.zeros((1, n_frames), device=device, dtype=torch.float32)
    vowel_ids = torch.zeros((1, n_frames), device=device, dtype=torch.long)
    style_ids = torch.full((1, n_frames), spec.vocal_style_id, device=device, dtype=torch.long)

    note_vowels = _lyrics_to_vowel_sequence(spec.lyrics, len(vocal_events))

    for idx, ev in enumerate(vocal_events):
        t0 = ev.start_beat * sec_per_beat
        t1 = (ev.start_beat + ev.duration_beats) * sec_per_beat
        f_start = max(0, int(round(t0 / frame_dt)))
        f_end = min(n_frames, int(round(t1 / frame_dt)))
        span = f_end - f_start
        if span <= 1:
            continue

        note_f0 = 440.0 * (2.0 ** ((ev.midi_pitch - 69) / 12.0))
        if "male" in spec.vocal_style:
            note_f0 *= 0.5  # Male octave register

        t_rel = torch.arange(span, device=device, dtype=torch.float32) * frame_dt
        # Human pitch scoop (-1.5 semitones gliding up over 45ms) + delayed 5.5Hz vibrato + subtle organic jitter
        scoop = -1.5 * torch.exp(-t_rel / 0.030)
        vib_depth = 0.28 * torch.clamp((t_rel - 0.16) / 0.14, 0.0, 1.0)
        vibrato = vib_depth * torch.sin(2.0 * math.pi * 5.5 * t_rel)
        micro_drift = 0.05 * torch.sin(2.0 * math.pi * 1.7 * t_rel + idx)
        f0_curve = note_f0 * (2.0 ** ((scoop + vibrato + micro_drift) / 12.0))

        # ADSR loudness contour with short consonant breath onset
        att = torch.clamp(t_rel / 0.035, 0.0, 1.0)
        rel_env = torch.clamp((t_rel[-1] - t_rel) / 0.05, 0.0, 1.0)
        vel_amp = 0.45 + 0.50 * (ev.velocity / 127.0)
        env = att * rel_env * vel_amp

        f0_hz[0, f_start:f_end] = f0_curve
        loudness[0, f_start:f_end] = torch.maximum(loudness[0, f_start:f_end], env)
        uv_flag[0, f_start:f_end] = 1.0
        # Brief consonant air burst on first 2 frames (20ms) + diphthong glide on longer notes
        if span > 4:
            uv_flag[0, f_start : f_start + 2] = 0.25
            vowel_ids[0, f_start : f_start + 2] = VOWEL_IDS["air"]
            if span > 14:
                mid = f_start + span // 2
                vowel_ids[0, f_start + 2 : mid] = note_vowels[idx]
                vowel_ids[0, mid:f_end] = note_vowels[(idx + 1) % len(note_vowels)]
            else:
                vowel_ids[0, f_start + 2 : f_end] = note_vowels[idx]
        else:
            vowel_ids[0, f_start:f_end] = note_vowels[idx]

    mono_lead = vocal_model.synthesize(f0_hz, loudness, uv_flag, vowel_ids, style_ids)[0, :total_samples].cpu()
    # Gentle stereo double-tracking (slight micro-delay + L/R pitch warmth)
    delay_s = int(0.014 * sr)
    right_ch = torch.zeros_like(mono_lead)
    right_ch[delay_s:] = mono_lead[:-delay_s] * 0.94
    left_ch = mono_lead
    stereo = torch.stack([0.85 * left_ch + 0.20 * right_ch, 0.85 * right_ch + 0.20 * left_ch], dim=0)

    # 1/4-note low-passed stereo echo
    echo_delay = min(total_samples - 1, int(round(sec_per_beat * sr)))
    if echo_delay > 1000:
        echo = torch.zeros_like(stereo)
        echo[0, echo_delay:] = stereo[1, :-echo_delay] * 0.22
        echo[1, echo_delay:] = stereo[0, :-echo_delay] * 0.22
        stereo = stereo + echo

    return stereo
