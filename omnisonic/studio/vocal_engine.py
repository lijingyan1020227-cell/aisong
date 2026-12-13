"""From-scratch OmniVocalDDSP + Word-Articulating WORLD Human Vocal Singing Synthesizer."""

from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

try:
    import pyworld as _pw
except Exception:  # pragma: no cover
    _pw = None

try:
    from pypinyin import Style as _PyStyle, pinyin as _pypinyin
except Exception:  # pragma: no cover
    _pypinyin = None

from omnisonic.conditioners_utils.prompt_parser import ParsedSongSpec
from omnisonic.data.symbolic_corpus import SCALES, NoteEvent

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
        f0_hz: torch.Tensor,
        loudness: torch.Tensor,
        uv_flag: torch.Tensor,
        vowel_ids: torch.Tensor,
        style_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_f0 = torch.log2(f0_hz.clamp(min=40.0) / 220.0)
        v_e = self.vowel_emb(vowel_ids).transpose(1, 2)
        s_e = self.style_emb(style_ids).transpose(1, 2)
        x = torch.cat([log_f0.unsqueeze(1), loudness.unsqueeze(1), uv_flag.unsqueeze(1), v_e, s_e], dim=1)
        h = self.blocks(F.gelu(self.in_proj(x)))

        harm_dist = F.softmax(self.harm_head(h), dim=1).transpose(1, 2)
        harm_gain = F.softplus(self.amp_head(h)).squeeze(1)
        noise_mag = torch.sigmoid(self.noise_head(h)).transpose(1, 2) * 0.15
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

        f0_up = F.interpolate(f0_hz.unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)
        uv_up = F.interpolate(uv_flag.unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)
        amp_up = F.interpolate((loudness * (0.4 + 0.6 * harm_gain)).unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)

        phase0 = 2.0 * math.pi * torch.cumsum(f0_up / float(self.sample_rate), dim=-1)

        harm_audio = torch.zeros(b, target_len, device=f0_hz.device, dtype=torch.float32)
        chunk_k = 16
        for k0 in range(0, self.n_harmonics, chunk_k):
            k1 = min(self.n_harmonics, k0 + chunk_k)
            ks = torch.arange(k0 + 1, k1 + 1, device=f0_hz.device, dtype=torch.float32).view(1, -1, 1)
            dist_chunk = F.interpolate(harm_dist[:, :, k0:k1].transpose(1, 2), size=target_len, mode="linear", align_corners=False)
            nyq = (f0_up.unsqueeze(1) * ks < (self.sample_rate * 0.46)).float()
            harm_audio = harm_audio + (dist_chunk * nyq * torch.sin(phase0.unsqueeze(1) * ks)).sum(dim=1)

        harm_audio = harm_audio * amp_up * uv_up

        white = torch.randn(b, target_len, device=f0_hz.device, dtype=torch.float32)
        n_fft = 1024
        win = torch.hann_window(n_fft, device=f0_hz.device)
        spec_w = torch.stft(white, n_fft=n_fft, hop_length=self.hop_length, win_length=n_fft, window=win, return_complex=True)
        n_bins, n_stft_frames = spec_w.shape[-2], spec_w.shape[-1]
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
                vowels.append([0, 0, 3, 1, 2, 4][ord(ch) % 6])
    if not vowels:
        vowels = [0, 3, 0, 2, 0, 4]
    return [vowels[i % len(vowels)] for i in range(n_notes)]


_WORLD_BANK_CACHE: dict[str, list[dict]] | None = None
_SAPI5_OK: bool | None = None
_PHONETIC_MEM_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_PHONETIC_CACHE_DIR = Path("data_cache/phonetic_cache")

_CONS_INITIALS = ("zh", "ch", "sh", "q", "x", "z", "c", "s", "f", "h", "t", "k", "p", "b", "d", "g", "j", "r", "m", "n", "l")

_VOWEL_CENTERS = {
    "a": (730.0, 1090.0),
    "e": (530.0, 1840.0),
    "i": (290.0, 2290.0),
    "o": (500.0, 880.0),
    "u": (320.0, 870.0),
}

# Deterministic Hiragana/Katakana -> Mandarin phonetic homophone map so zh-TW voice handles bilingual zh/ja lines seamlessly
_KANA_TO_ZH: dict[str, str] = {
    "あ": "阿", "い": "衣", "う": "烏", "え": "欸", "お": "歐",
    "か": "卡", "き": "基", "く": "庫", "け": "給", "こ": "扣",
    "が": "嘎", "ぎ": "吉", "ぐ": "古", "げ": "給", "ご": "勾",
    "さ": "撒", "し": "西", "す": "蘇", "せ": "誰", "そ": "搜",
    "ざ": "雜", "じ": "集", "ず": "祖", "ぜ": "則", "ぞ": "走",
    "た": "塔", "ち": "七", "つ": "次", "て": "特", "と": "偷",
    "だ": "達", "ぢ": "集", "づ": "茲", "で": "得", "ど": "豆",
    "な": "那", "に": "尼", "ぬ": "奴", "ね": "內", "の": "諾",
    "は": "哈", "ひ": "希", "ふ": "呼", "へ": "黑", "ほ": "吼",
    "ば": "巴", "び": "比", "ぶ": "布", "べ": "貝", "ぼ": "波",
    "ぱ": "趴", "ぴ": "皮", "ぷ": "噗", "ぺ": "佩", "ぽ": "坡",
    "ま": "媽", "み": "米", "む": "木", "め": "妹", "も": "摸",
    "や": "呀", "ゆ": "優", "よ": "優",
    "ら": "拉", "り": "里", "る": "魯", "れ": "雷", "ろ": "羅",
    "わ": "哇", "を": "歐", "ん": "恩", "っ": "", "ー": "",
    "ア": "阿", "イ": "衣", "ウ": "烏", "エ": "欸", "オ": "歐",
    "カ": "卡", "キ": "基", "ク": "庫", "ケ": "給", "コ": "扣",
    "ガ": "嘎", "ギ": "吉", "グ": "古", "ゲ": "給", "ゴ": "勾",
    "サ": "撒", "シ": "西", "ス": "蘇", "セ": "誰", "ソ": "搜",
    "タ": "塔", "チ": "七", "ツ": "次", "テ": "特", "ト": "偷",
    "ナ": "那", "ニ": "尼", "ヌ": "奴", "ネ": "內", "ノ": "諾",
    "ハ": "哈", "ヒ": "希", "フ": "呼", "ヘ": "黑", "ホ": "吼",
    "マ": "媽", "ミ": "米", "ム": "木", "メ": "妹", "モ": "摸",
    "ヤ": "呀", "ユ": "優", "ヨ": "優",
    "ラ": "拉", "リ": "里", "ル": "魯", "レ": "雷", "ロ": "羅",
    "ワ": "哇", "ヲ": "歐", "ン": "恩", "ッ": "",
}


def _transliterate_for_sapi5(text: str) -> tuple[str, str]:
    """Cleans a lyric line and selects culture ('zh-TW' or 'en-US') with Kana phonetic mapping."""
    clean = re.sub(r"\[[^\]]+\]|<[^>]+>|\([^\)]+\)", " ", text or "").strip()
    out_chars: list[str] = []
    for ch in clean:
        if ch in _KANA_TO_ZH:
            mapped = _KANA_TO_ZH[ch]
            if mapped:
                out_chars.append(mapped)
        elif "\u4e00" <= ch <= "\u9fff" or ch.isascii() and (ch.isalnum() or ch in " ,'"):
            out_chars.append(ch)
    final_txt = re.sub(r"\s+", " ", "".join(out_chars)).strip()
    cjk_count = sum(1 for c in final_txt if "\u4e00" <= c <= "\u9fff")
    ascii_count = sum(1 for c in final_txt if c.isascii() and c.isalpha())
    culture = "en-US" if (ascii_count > cjk_count * 2 and ascii_count > 3) else "zh-TW"
    return final_txt, culture


def _reclassify_vowel_tilt_corrected(sp_mean: np.ndarray, sr: int = 44100) -> str:
    n_bins = len(sp_mean)
    freqs = np.linspace(0.0, sr / 2.0, n_bins)
    comp = sp_mean * (1.0 + freqs / 350.0)
    f1_mask = (freqs >= 240.0) & (freqs <= 900.0)
    f2_mask = (freqs >= 750.0) & (freqs <= 2700.0)
    f1 = float(freqs[f1_mask][np.argmax(comp[f1_mask])]) if f1_mask.any() else 500.0
    f2 = float(freqs[f2_mask][np.argmax(comp[f2_mask])]) if f2_mask.any() else 1200.0
    best_v, best_d = "a", 1e12
    for v, (t1, t2) in _VOWEL_CENTERS.items():
        d = ((f1 - t1) / 250.0) ** 2 + ((f2 - t2) / 550.0) ** 2
        if d < best_d:
            best_d, best_v = d, v
    return best_v


def _load_world_voicebank() -> dict[str, list[dict]]:
    global _WORLD_BANK_CACHE
    if _WORLD_BANK_CACHE is not None:
        return _WORLD_BANK_CACHE
    bank_dir = Path("data_cache/voicebank")
    bank: dict[str, list[dict]] = {"a": [], "e": [], "i": [], "o": [], "u": []}
    if bank_dir.exists():
        for npz_p in sorted(bank_dir.glob("human_*.npz")):
            try:
                data = np.load(npz_p)
                sp = data["sp"].astype(np.float64)
                ap = data["ap"].astype(np.float64)
                v = _reclassify_vowel_tilt_corrected(sp.mean(axis=0), sr=44100)
                bank[v].append({
                    "sp": sp,
                    "ap": ap,
                    "base_f0": float(data["base_f0"].item()),
                })
            except Exception:
                continue
    _WORLD_BANK_CACHE = bank
    return bank


def _get_sapi5_phrase_world_features(phrase_texts: list[tuple[str, str]], sr: int = 44100) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Batch-synthesizes dry phonetic speech via OS SAPI5 (zero neural weights) and extracts cached 44.1kHz WORLD features."""
    global _SAPI5_OK
    if _pw is None or os.name != "nt" or _SAPI5_OK is False or not phrase_texts:
        return {}

    results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    missing: list[tuple[str, str, str, Path]] = []
    _PHONETIC_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    for txt, culture in phrase_texts:
        if not txt:
            continue
        key = hashlib.sha1(f"{culture}|{txt}".encode("utf-8")).hexdigest()[:16]
        if key in _PHONETIC_MEM_CACHE:
            results[txt] = _PHONETIC_MEM_CACHE[key]
            continue
        cp = _PHONETIC_CACHE_DIR / f"{key}.npz"
        if cp.exists():
            try:
                d = np.load(cp)
                feat = (d["sp"].astype(np.float64), d["ap"].astype(np.float64), d["f0"].astype(np.float64))
                _PHONETIC_MEM_CACHE[key] = feat
                results[txt] = feat
                continue
            except Exception:
                pass
        missing.append((txt, culture, key, cp))

    if not missing:
        return results

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        ps_lines = [
            "$ErrorActionPreference = 'Stop'",
            "Add-Type -AssemblyName System.Speech",
            "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer",
            "$synth.Rate = -2",
        ]
        jobs: list[tuple[str, str, Path, Path]] = []
        for idx, (txt, culture, key, cp) in enumerate(missing):
            wav_p = tmp_p / f"ph_{idx}.wav"
            safe_txt = txt.replace('"', " ").replace("'", " ").replace("`", " ").replace("$", " ")
            ps_lines.append(
                f"$synth.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female, "
                f"[System.Speech.Synthesis.VoiceAge]::Adult, 0, [System.Globalization.CultureInfo]::GetCultureInfo('{culture}'))"
            )
            ps_lines.append(f"$synth.SetOutputToWaveFile('{str(wav_p).replace(chr(39), chr(39)*2)}')")
            ps_lines.append(f"$synth.Speak('{safe_txt}')")
            jobs.append((txt, key, cp, wav_p))
        ps_lines.append("$synth.Dispose()")

        script_p = tmp_p / "synth.ps1"
        script_p.write_text("\n".join(ps_lines), encoding="utf-8-sig")
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script_p)],
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
        except Exception:
            _SAPI5_OK = False
            return results

        if res.returncode != 0:
            _SAPI5_OK = False
            return results
        _SAPI5_OK = True

        for txt, key, cp, wav_p in jobs:
            if not wav_p.exists() or wav_p.stat().st_size < 1000:
                continue
            try:
                wav, w_sr = sf.read(str(wav_p), dtype="float32")
                if wav.ndim == 2:
                    wav = wav.mean(axis=-1)
                if w_sr != sr:
                    wav = torchaudio.functional.resample(torch.from_numpy(wav).unsqueeze(0), int(w_sr), sr)[0].numpy()
                # Trim leading/trailing silence at -42dB threshold
                peak = float(np.abs(wav).max())
                if peak < 1e-4:
                    continue
                wav = wav / peak * 0.9
                active = np.where(np.abs(wav) > 0.012)[0]
                if len(active) < int(0.08 * sr):
                    continue
                s0 = max(0, int(active[0]) - int(0.015 * sr))
                s1 = min(len(wav), int(active[-1]) + int(0.025 * sr))
                seg = np.ascontiguousarray(wav[s0:s1], dtype=np.float64)
                f0, t_ax = _pw.dio(seg, sr, frame_period=5.0, f0_floor=80.0, f0_ceil=600.0)
                f0 = _pw.stonemask(seg, f0, t_ax, sr)
                sp = _pw.cheaptrick(seg, f0, t_ax, sr)
                ap = _pw.d4c(seg, f0, t_ax, sr)
                feat = (
                    np.maximum(1e-12, sp.astype(np.float64)),
                    np.clip(ap.astype(np.float64), 0.0, 1.0),
                    f0.astype(np.float64),
                )
                np.savez_compressed(cp, sp=feat[0].astype(np.float32), ap=feat[1].astype(np.float32), f0=feat[2].astype(np.float32))
                _PHONETIC_MEM_CACHE[key] = feat
                results[txt] = feat
            except Exception:
                continue

    return results


def _parse_lyrics_to_syllables(lyrics: str, n_notes: int) -> list[tuple[str, str]]:
    """Parses zh/ja/en/vocalise lyrics into (initial_consonant, vowel_family) pairs."""
    if n_notes <= 0:
        return []
    cleaned = re.sub(r"\[[^\]]+\]", " ", lyrics or "")
    syllables: list[tuple[str, str]] = []

    pos = 0
    for m in _VOWEL_TAG_RE.finditer(cleaned):
        prefix = cleaned[pos : m.start()].strip()
        if prefix:
            for ch in prefix:
                if "\u4e00" <= ch <= "\u9fff" and _pypinyin is not None:
                    py = _pypinyin(ch, style=_PyStyle.NORMAL)[0][0].lower()
                    init = next((c for c in _CONS_INITIALS if py.startswith(c)), "")
                    vow = next((v for v in ("a", "o", "e", "i", "u") if v in py[len(init) :]), "a")
                    syllables.append((init, vow))
        tag = m.group(1)
        vmap = {"ah": "a", "eh": "e", "ee": "i", "oh": "o", "oo": "u", "mm": "u", "la": "a"}
        syllables.append(("l" if tag == "la" else "", vmap.get(tag, "a")))
        pos = m.end()

    tail = cleaned[pos:].strip()
    if tail:
        rem = re.sub(r"<[^>]+>", " ", tail)
        for ch in rem:
            if ch.isspace() or ch in "|,.，。!！?？":
                continue
            if "\u4e00" <= ch <= "\u9fff":
                if _pypinyin is not None:
                    py = _pypinyin(ch, style=_PyStyle.NORMAL)[0][0].lower()
                    init = next((c for c in _CONS_INITIALS if py.startswith(c)), "")
                    vow = next((v for v in ("a", "o", "e", "i", "u") if v in py[len(init) :]), "a")
                    syllables.append((init, vow))
                else:
                    syllables.append(("", "aeiou"[ord(ch) % 5]))
            elif "\u3040" <= ch <= "\u30ff":
                syllables.append(("s" if ord(ch) % 3 == 0 else "", "aiueo"[ord(ch) % 5]))
            elif ch.isalpha():
                low = ch.lower()
                if low in "aeiou":
                    syllables.append(("", low))
                else:
                    syllables.append((low, "a"))

    if not syllables:
        syllables = [("", "a"), ("l", "o"), ("", "a"), ("m", "e"), ("", "i"), ("", "o")]
    return [syllables[i % len(syllables)] for i in range(n_notes)]


def _warp_sp_ap_freq(sp: np.ndarray, ap: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    if abs(scale - 1.0) < 0.015:
        return sp, ap
    n_bins = sp.shape[1]
    idx_orig = np.arange(n_bins, dtype=np.float64)
    idx_src = np.clip(idx_orig / scale, 0.0, n_bins - 1.0)
    sp_out = np.empty_like(sp)
    ap_out = np.empty_like(ap)
    for r in range(sp.shape[0]):
        sp_out[r] = np.interp(idx_src, idx_orig, sp[r])
        ap_out[r] = np.interp(idx_src, idx_orig, ap[r])
    return sp_out, np.clip(ap_out, 0.0, 1.0)


def _time_stretch_sp_ap(sp: np.ndarray, ap: np.ndarray, target_frames: int) -> tuple[np.ndarray, np.ndarray]:
    src_frames = sp.shape[0]
    if src_frames == target_frames:
        return sp.copy(), ap.copy()
    src_idx = np.linspace(0.0, src_frames - 1.0, target_frames)
    lo = np.floor(src_idx).astype(np.int64)
    hi = np.minimum(src_frames - 1, lo + 1)
    frac = (src_idx - lo)[:, None]
    sp_out = (1.0 - frac) * sp[lo] + frac * sp[hi]
    ap_out = (1.0 - frac) * ap[lo] + frac * ap[hi]
    return np.maximum(1e-12, sp_out), np.clip(ap_out, 0.0, 1.0)


def _stretch_syllable_consonant_preserving(
    sp_s: np.ndarray,
    ap_s: np.ndarray,
    f0_s: np.ndarray,
    target_frames: int,
    max_cons_frames: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preserves sharp consonant attacks near 1:1 while smoothly stretching the sustained vowel nucleus."""
    src_n = sp_s.shape[0]
    if src_n <= 4 or target_frames <= 4:
        sp_out, ap_out = _time_stretch_sp_ap(sp_s, ap_s, target_frames)
        idx = np.clip(np.linspace(0, max(0, src_n - 1), target_frames).astype(np.int64), 0, max(0, src_n - 1))
        return sp_out, ap_out, f0_s[idx]

    # Split point after initial consonant transient (capped at 60ms = 12 frames)
    cons_end = min(max_cons_frames, src_n // 3, max(1, target_frames // 3))
    voiced_idx = np.where(f0_s > 70.0)[0]
    if len(voiced_idx) > 0 and 2 <= int(voiced_idx[0]) <= max_cons_frames:
        cons_end = min(int(voiced_idx[0]) + 1, target_frames // 2)

    rem_tgt = max(2, target_frames - cons_end)
    sp_c, ap_c = sp_s[:cons_end], ap_s[:cons_end]
    f0_c = f0_s[:cons_end]

    # Hold smooth middle-to-tail vowel segment to prevent ending diphthongs from dragging noisily
    sp_v_src = sp_s[cons_end:]
    ap_v_src = ap_s[cons_end:]
    f0_v_src = f0_s[cons_end:]
    if sp_v_src.shape[0] < 2:
        sp_v_src, ap_v_src, f0_v_src = sp_s, ap_s, f0_s
    sp_v, ap_v = _time_stretch_sp_ap(sp_v_src, ap_v_src, rem_tgt)
    v_idx = np.linspace(0, sp_v_src.shape[0] - 1, rem_tgt).astype(np.int64)
    f0_v = f0_v_src[v_idx]

    sp_out = np.concatenate([sp_c, sp_v], axis=0)[:target_frames]
    ap_out = np.concatenate([ap_c, ap_v], axis=0)[:target_frames]
    f0_out = np.concatenate([f0_c, f0_v], axis=0)[:target_frames]
    return np.maximum(1e-12, sp_out), np.clip(ap_out, 0.0, 1.0), f0_out


def _extract_section_lyric_lines(lyrics: str) -> dict[str, list[str]]:
    sec_lines: dict[str, list[str]] = {}
    cur = "Verse"
    for raw in (lyrics or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^\[(Intro|Verse\s*\d*|Pre-?Chorus|Chorus|Bridge|Outro|Solo)\](.*)$", line, re.IGNORECASE)
        if m:
            t = m.group(1).lower().replace("-", "").replace(" ", "")
            cur = "PreChorus" if "pre" in t else ("Chorus" if "chorus" in t else ("Intro" if "intro" in t else ("Outro" if "outro" in t else "Verse")))
            rem = m.group(2).strip()
            if rem:
                txt, cul = _transliterate_for_sapi5(rem)
                if txt:
                    sec_lines.setdefault(cur, []).append(txt)
        else:
            txt, _ = _transliterate_for_sapi5(line)
            if txt:
                sec_lines.setdefault(cur, []).append(txt)

    if len(sec_lines) <= 1 and "[" in (lyrics or ""):
        sec_lines.clear()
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
                txt, _ = _transliterate_for_sapi5(p)
                if txt:
                    sec_lines.setdefault(cur, []).append(txt)
    return sec_lines


def _diatonic_third_hz(midi_pitch: int, root_pc: int, scale: str, is_male: bool) -> float:
    scale_iv = SCALES.get(scale, SCALES["minor"])
    deg_notes = [12 * octv + root_pc + iv for octv in range(2, 9) for iv in scale_iv]
    best_idx = min(range(len(deg_notes)), key=lambda i: abs(deg_notes[i] - midi_pitch))
    harm_midi = deg_notes[min(len(deg_notes) - 1, best_idx + 2)]
    freq = 440.0 * (2.0 ** ((harm_midi - 69) / 12.0))
    if is_male:
        freq *= 0.5
    return freq


_TIMBRE_NET_CACHE: tuple[int, object] | None = None


def _get_sing_timbre_net():
    """Lazy-loads trained OmniSingTimbreNet spectral GAN post-filter (cached by mtime_ns)."""
    global _TIMBRE_NET_CACHE
    ckpt_dir = Path(os.environ.get("OMNISONIC_CKPT_DIR", "checkpoints/production"))
    ckpt_p = ckpt_dir / "sing_timbre_net.safetensors"
    if not ckpt_p.exists():
        return None
    mtime = ckpt_p.stat().st_mtime_ns
    if _TIMBRE_NET_CACHE is not None and _TIMBRE_NET_CACHE[0] == mtime:
        return _TIMBRE_NET_CACHE[1]
    try:
        from safetensors.torch import load_file as safetensors_load
        from omnisonic.models.sing_timbre_net import OmniSingTimbreNet

        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        net = OmniSingTimbreNet().to(dev).eval()
        net.load_state_dict(safetensors_load(str(ckpt_p)), strict=False)
        _TIMBRE_NET_CACHE = (mtime, net)
        return net
    except Exception:
        return None


def _consonant_burst(init: str, sr: int = 44100, rng: np.random.Generator | None = None) -> np.ndarray:
    if not init:
        return np.zeros(0, dtype=np.float32)
    r = rng or np.random.default_rng(0)
    if init in ("s", "sh", "c", "ch", "x", "q", "z", "zh"):
        n = int(0.055 * sr)
        w = r.standard_normal(n).astype(np.float32)
        hp = w - 0.85 * np.roll(w, 1)
        env = np.sin(np.linspace(0.0, math.pi, n, dtype=np.float32))
        return hp * env * 0.08
    if init in ("f", "h", "t", "k", "p"):
        n = int(0.038 * sr)
        w = r.standard_normal(n).astype(np.float32)
        env = np.exp(-np.linspace(0.0, 4.0, n, dtype=np.float32))
        return w * env * 0.06
    return np.zeros(0, dtype=np.float32)


def render_world_human_vocals(
    vocal_events: list[NoteEvent],
    spec: ParsedSongSpec,
    total_samples: int,
    sr: int = 44100,
    root_pc: int = 0,
    scale: str = "minor",
) -> torch.Tensor | None:
    """Renders word-articulating continuous singing via OS phonetic WORLD trajectories fused with real-human templates."""
    if _pw is None or not vocal_events or spec.language == "instrumental":
        return None
    bank = _load_world_voicebank()
    all_tpls = [t for vlist in bank.values() for t in vlist]
    if not all_tpls:
        return None

    frame_dt = 0.005  # 5ms WORLD frame step
    total_frames = max(10, int(math.ceil(total_samples / (frame_dt * sr))) + 2)
    n_bins = all_tpls[0]["sp"].shape[1]
    freqs = np.linspace(0.0, sr / 2.0, n_bins)

    # Precompute Singer's Formant + Chest Warmth spectral transfer curve
    singing_transfer = (
        1.0
        + 0.32 * np.exp(-0.5 * ((freqs - 340.0) / 140.0) ** 2)
        + 0.48 * np.exp(-0.5 * ((freqs - 2950.0) / 380.0) ** 2)
        - 0.45 * (1.0 / (1.0 + np.exp(-(freqs - 11000.0) / 900.0)))
    )[None, :]

    sec_per_beat = 60.0 / max(40.0, spec.bpm)
    syllables = _parse_lyrics_to_syllables(spec.lyrics, len(vocal_events))
    is_male = spec.vocal_style.startswith("male")
    vt_scale = 0.85 if is_male else (1.03 if "anime" in spec.vocal_style else 1.0)
    rng = np.random.default_rng(42)
    warped_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # Group notes into musical phrases & match section lyric lines for true word-by-word singing
    phrases: list[list[int]] = []
    cur_ph: list[int] = []
    for idx, ev in enumerate(vocal_events):
        if cur_ph:
            prev_ev = vocal_events[cur_ph[-1]]
            gap = ev.start_beat - (prev_ev.start_beat + prev_ev.duration_beats)
            if ev.section != prev_ev.section or gap >= 0.70 or len(cur_ph) >= 8:
                phrases.append(cur_ph)
                cur_ph = []
        cur_ph.append(idx)
    if cur_ph:
        phrases.append(cur_ph)

    sec_lines = _extract_section_lyric_lines(spec.lyrics)
    fallback_lines = [l for lst in sec_lines.values() for l in lst]
    phrase_texts: list[tuple[str, str]] = []
    sec_cursors: dict[str, int] = {}
    for ph in phrases:
        sec_n = vocal_events[ph[0]].section
        pool_l = sec_lines.get(sec_n) or fallback_lines
        if pool_l and spec.language != "vocalise":
            c = sec_cursors.get(sec_n, 0)
            txt = pool_l[c % len(pool_l)]
            sec_cursors[sec_n] = c + 1
            _, cul = _transliterate_for_sapi5(txt)
            phrase_texts.append((txt, cul))
        else:
            phrase_texts.append(("", "zh-TW"))

    sapi_feats = _get_sapi5_phrase_world_features(phrase_texts, sr=sr)

    f0_all = np.zeros(total_frames, dtype=np.float64)
    f0_harm_all = np.zeros(total_frames, dtype=np.float64)
    sp_all = np.full((total_frames, n_bins), 1e-12, dtype=np.float64)
    ap_all = np.ones((total_frames, n_bins), dtype=np.float64)
    amp_env = np.zeros(total_samples, dtype=np.float32)
    cons_track = np.zeros(total_samples, dtype=np.float32)

    has_chorus = False
    for ph_idx, note_indices in enumerate(phrases):
        txt, _ = phrase_texts[ph_idx]
        ph_feat = sapi_feats.get(txt)

        # Split phrase speech WORLD trajectory into M note slices along energy valleys (syllable boundaries)
        note_slices: list[tuple[int, int]] = []
        if ph_feat is not None and ph_feat[0].shape[0] >= max(10, len(note_indices) * 4):
            sp_ph, ap_ph, f0_ph = ph_feat
            t_ph = sp_ph.shape[0]
            energy = np.log1p(sp_ph.mean(axis=1) * 1e4)
            m_notes = len(note_indices)
            bounds = [0]
            for k in range(1, m_notes):
                ideal = int(round(k * t_ph / float(m_notes)))
                w0 = max(bounds[-1] + 2, ideal - max(2, t_ph // (m_notes * 3)))
                w1 = min(t_ph - (m_notes - k) * 2, ideal + max(2, t_ph // (m_notes * 3)))
                if w1 > w0:
                    split_k = w0 + int(np.argmin(energy[w0:w1]))
                else:
                    split_k = min(t_ph - 2, bounds[-1] + 2)
                bounds.append(split_k)
            bounds.append(t_ph)
            note_slices = [(bounds[k], bounds[k + 1]) for k in range(m_notes)]

        prev_f1_idx = -1
        prev_note_f0 = 0.0

        for local_k, idx in enumerate(note_indices):
            ev = vocal_events[idx]
            t0_sec = ev.start_beat * sec_per_beat
            next_t0_sec = (vocal_events[idx + 1].start_beat * sec_per_beat) if (idx + 1 < len(vocal_events)) else 1e9
            raw_dur_sec = (ev.duration_beats + 0.65) * sec_per_beat
            dur_sec = max(0.18, min(raw_dur_sec, max(0.18, next_t0_sec - t0_sec - 0.025)))
            f0_idx = max(0, int(round(t0_sec / frame_dt)))
            n_f = max(8, int(round(dur_sec / frame_dt)))
            f1_idx = min(total_frames, f0_idx + n_f)
            span_f = f1_idx - f0_idx
            if span_f <= 4:
                continue

            init, vow = syllables[idx]
            pool = bank.get(vow) or all_tpls
            tpl = pool[idx % len(pool)]
            tid = id(tpl)
            if tid not in warped_cache:
                warped_cache[tid] = _warp_sp_ap_freq(tpl["sp"], tpl["ap"], vt_scale)
            sp_hum, ap_hum = _time_stretch_sp_ap(*warped_cache[tid], span_f)
            sp_hum = sp_hum / np.mean(sp_hum, axis=1, keepdims=True).clip(min=1e-12) * 1e-3

            note_f0 = 440.0 * (2.0 ** ((ev.midi_pitch - 69) / 12.0))
            if is_male:
                note_f0 *= 0.5
            t_f = np.arange(span_f, dtype=np.float64) * frame_dt

            # Smooth phrase scoop on first note, legato portamento glide between connected phrase notes
            if local_k == 0 or prev_note_f0 <= 0.0 or (f0_idx - prev_f1_idx) > 6:
                scoop = -0.85 * np.exp(-t_f / 0.030)
                glide = 0.0
            else:
                scoop = 0.0
                semi_diff = 12.0 * math.log2(max(40.0, prev_note_f0) / max(40.0, note_f0))
                glide = semi_diff * 0.5 * (1.0 + np.cos(math.pi * np.clip(t_f / 0.045, 0.0, 1.0)))
            vib = 0.26 * np.clip((t_f - 0.16) / 0.12, 0.0, 1.0) * np.sin(2.0 * math.pi * 5.5 * t_f)
            f0_curve = note_f0 * (2.0 ** ((scoop + glide + vib) / 12.0))

            if ph_feat is not None and local_k < len(note_slices):
                sp_ph, ap_ph, f0_ph = ph_feat
                a, b = note_slices[local_k]
                sp_w_raw, ap_w_raw = _warp_sp_ap_freq(sp_ph[a:b], ap_ph[a:b], vt_scale)
                sp_art, ap_art, f0_art = _stretch_syllable_consonant_preserving(
                    sp_w_raw, ap_w_raw, f0_ph[a:b], span_f
                )
                sp_art = sp_art / np.mean(sp_art, axis=1, keepdims=True).clip(min=1e-12) * 1e-3
                # Fuse articulated word formants (85%) with real-human voicebank singer timbre (15%) + Singer's Formant
                sp_n = (0.85 * sp_art + 0.15 * sp_hum) * singing_transfer
                ap_n = np.clip(ap_art * 0.48 + ap_hum * 0.25, 0.01, 0.98)
                # Keep brief natural unvoiced consonant frames (<= 20ms) unvoiced for crisp diction without choppy F0 gaps
                uv_mask = (f0_art < 60.0) & (np.arange(span_f) < min(4, span_f // 4))
                f0_curve = np.where(uv_mask, 0.0, f0_curve)
            else:
                sp_n = sp_hum * singing_transfer
                ap_n = np.clip(ap_hum * 0.72, 0.01, 0.98)

            f0_all[f0_idx:f1_idx] = f0_curve
            sp_all[f0_idx:f1_idx] = np.maximum(1e-12, sp_n)
            ap_all[f0_idx:f1_idx] = np.clip(ap_n, 0.0, 1.0)

            if ev.section == "Chorus":
                has_chorus = True
                harm_hz = _diatonic_third_hz(ev.midi_pitch, root_pc, scale, is_male)
                ratio = harm_hz / max(40.0, note_f0)
                f0_harm_all[f0_idx:f1_idx] = f0_curve * ratio

            prev_f1_idx = f1_idx
            prev_note_f0 = note_f0

            # Smooth sample ADSR envelope (+ subtle burst only when falling back without word articulation)
            s0 = max(0, int(round(t0_sec * sr)))
            s1 = min(total_samples, int(round((t0_sec + dur_sec) * sr)))
            n_samp = s1 - s0
            if n_samp > 64:
                seg_env = np.full(n_samp, 0.72 + 0.28 * (ev.velocity / 127.0), dtype=np.float32)
                fi = min(int(0.018 * sr), n_samp // 5)
                fo = min(int(0.036 * sr), n_samp // 3)
                if fi > 0:
                    seg_env[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
                if fo > 0:
                    seg_env[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
                amp_env[s0:s1] = np.maximum(amp_env[s0:s1], seg_env)

                if ph_feat is None:
                    burst = _consonant_burst(init, sr=sr, rng=rng)
                    if len(burst) > 0:
                        b_start = max(0, s0 - len(burst) // 2)
                        b_len = min(len(burst), total_samples - b_start)
                        cons_track[b_start : b_start + b_len] += burst[:b_len]

    f0_all = np.ascontiguousarray(f0_all, dtype=np.float64)
    sp_all = np.ascontiguousarray(np.maximum(1e-12, sp_all), dtype=np.float64)
    ap_all = np.ascontiguousarray(np.clip(ap_all, 0.0, 1.0), dtype=np.float64)

    lead_raw = _pw.synthesize(f0_all, sp_all, ap_all, sr, frame_period=5.0).astype(np.float32)[:total_samples]
    lead_raw = np.nan_to_num(lead_raw, nan=0.0, posinf=0.0, neginf=0.0)
    if len(lead_raw) < total_samples:
        lead_raw = np.pad(lead_raw, (0, total_samples - len(lead_raw)))
    p_lead = float(np.abs(lead_raw).max())
    if p_lead > 1e-5:
        lead_raw = lead_raw / p_lead * 0.88
    lead_mono = lead_raw * amp_env + cons_track

    harm_mono = np.zeros(total_samples, dtype=np.float32)
    if has_chorus and (f0_harm_all > 0).any():
        f0_harm_all = np.ascontiguousarray(f0_harm_all, dtype=np.float64)
        harm_raw = _pw.synthesize(f0_harm_all, sp_all, ap_all, sr, frame_period=5.0).astype(np.float32)[:total_samples]
        harm_raw = np.nan_to_num(harm_raw, nan=0.0, posinf=0.0, neginf=0.0)
        if len(harm_raw) < total_samples:
            harm_raw = np.pad(harm_raw, (0, total_samples - len(harm_raw)))
        p_h = float(np.abs(harm_raw).max())
        if p_h > 1e-5:
            harm_raw = harm_raw / p_h * 0.38
        harm_mono = harm_raw * amp_env

    lead_t = torch.from_numpy(lead_mono)
    harm_t = torch.from_numpy(harm_mono)
    timbre_net = _get_sing_timbre_net()
    if timbre_net is not None and lead_t.abs().max() > 1e-4:
        lead_t = timbre_net.enhance_waveform(lead_t)
        if has_chorus and harm_t.abs().max() > 1e-4:
            harm_t = timbre_net.enhance_waveform(harm_t)
    delay_s = int(0.012 * sr)
    r_ch = torch.zeros_like(lead_t)
    r_ch[delay_s:] = lead_t[:-delay_s] * 0.94
    stereo = torch.stack(
        [0.92 * lead_t + 0.12 * r_ch + 0.36 * harm_t, 0.92 * r_ch + 0.12 * lead_t + 0.36 * harm_t],
        dim=0,
    )

    echo_delay = min(total_samples - 1, int(round(sec_per_beat * sr)))
    if echo_delay > 1000:
        echo = torch.zeros_like(stereo)
        echo[0, echo_delay:] = stereo[1, :-echo_delay] * 0.14
        echo[1, echo_delay:] = stereo[0, :-echo_delay] * 0.14
        stereo = stereo + echo

    return stereo


@torch.no_grad()
def render_expressive_vocals(
    vocal_model: OmniVocalDDSP,
    vocal_events: list[NoteEvent],
    spec: ParsedSongSpec,
    total_samples: int,
    sr: int = 44100,
    hop_length: int = 441,
    root_pc: int = 0,
    scale: str = "minor",
    section_bars: list[tuple[str, int, int]] | None = None,
) -> torch.Tensor:
    """Renders real studio human vocals via Opencpop WSOLA engine when available, else OmniVocalDDSP fallback."""
    if not vocal_events or spec.language == "instrumental":
        return torch.zeros(2, total_samples, dtype=torch.float32)

    from omnisonic.studio.opencpop_singer import render_opencpop_human_vocals

    opencpop_vox = render_opencpop_human_vocals(
        vocal_events, spec, total_samples, sr=sr, root_pc=root_pc, scale=scale, section_bars=section_bars
    )
    if opencpop_vox is not None and opencpop_vox.abs().max().item() > 1e-4:
        timbre_net = _get_sing_timbre_net()
        if timbre_net is not None:
            l_enh = timbre_net.enhance_waveform(opencpop_vox[0], wet_blend=0.14)
            r_enh = timbre_net.enhance_waveform(opencpop_vox[1], wet_blend=0.14)
            return torch.stack([l_enh, r_enh], dim=0)
        return opencpop_vox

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
        if spec.vocal_style.startswith("male"):
            note_f0 *= 0.5

        t_rel = torch.arange(span, device=device, dtype=torch.float32) * frame_dt
        scoop = -1.5 * torch.exp(-t_rel / 0.030)
        vib_depth = 0.28 * torch.clamp((t_rel - 0.16) / 0.14, 0.0, 1.0)
        vibrato = vib_depth * torch.sin(2.0 * math.pi * 5.5 * t_rel)
        micro_drift = 0.05 * torch.sin(2.0 * math.pi * 1.7 * t_rel + idx)
        f0_curve = note_f0 * (2.0 ** ((scoop + vibrato + micro_drift) / 12.0))

        att = torch.clamp(t_rel / 0.035, 0.0, 1.0)
        rel_env = torch.clamp((t_rel[-1] - t_rel) / 0.05, 0.0, 1.0)
        vel_amp = 0.45 + 0.50 * (ev.velocity / 127.0)
        env = att * rel_env * vel_amp

        f0_hz[0, f_start:f_end] = f0_curve
        loudness[0, f_start:f_end] = torch.maximum(loudness[0, f_start:f_end], env)
        uv_flag[0, f_start:f_end] = 1.0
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
    timbre_net = _get_sing_timbre_net()
    if timbre_net is not None and mono_lead.abs().max() > 1e-4:
        mono_lead = timbre_net.enhance_waveform(mono_lead)
    delay_s = int(0.014 * sr)
    right_ch = torch.zeros_like(mono_lead)
    right_ch[delay_s:] = mono_lead[:-delay_s] * 0.94
    left_ch = mono_lead
    stereo = torch.stack([0.85 * left_ch + 0.20 * right_ch, 0.85 * right_ch + 0.20 * left_ch], dim=0)

    echo_delay = min(total_samples - 1, int(round(sec_per_beat * sr)))
    if echo_delay > 1000:
        echo = torch.zeros_like(stereo)
        echo[0, echo_delay:] = stereo[1, :-echo_delay] * 0.22
        echo[1, echo_delay:] = stereo[0, :-echo_delay] * 0.22
        stereo = stereo + echo

    return stereo
