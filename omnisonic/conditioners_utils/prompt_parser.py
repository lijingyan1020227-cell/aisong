"""One-line natural language prompt parser for OmniSonic."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from omnisonic.conditioners_utils.taxonomy import (
    INSTRUMENT_ALIASES,
    INSTRUMENT_TO_ID,
    LANG_TO_ID,
    SFX_ALIASES,
    SFX_TO_ID,
    VOCAL_STYLE_ALIASES,
    VOCAL_STYLE_TO_ID,
)


@dataclass
class TimelineSFXEvent:
    sfx_name: str
    sfx_id: int
    start_sec: float
    end_sec: float
    gain: float = 0.85
    pan: float = 0.0  # -1.0 (left) to +1.0 (right)


@dataclass
class ParsedSongSpec:
    raw_prompt: str
    duration_sec: float
    bpm: float
    language: str
    language_id: int
    vocal_style: str
    vocal_style_id: int
    instruments: list[str] = field(default_factory=list)
    instrument_ids: list[int] = field(default_factory=list)
    sfx_events: list[TimelineSFXEvent] = field(default_factory=list)
    lyrics: str = ""
    custom_lyrics: bool = False
    target_root_pc: int | None = None
    target_scale: str | None = None
    register_bias: str = "normal"        # low | normal | high
    drum_style: str = "auto"             # rock | acoustic | ballad_soft | ancient_perc | jazz_swing | edm_club | trap_808 | orchestral | none
    melody_character: str = "balanced"   # energetic_leap | lyrical_flowing | pentatonic_grace | rhythmic_rap | ethereal_long | bouncy_pop


_BPM_RE = re.compile(r"(\d{2,3})\s*bpm", re.IGNORECASE)
_QUOTE_LYRIC_RE = re.compile(r"(?:歌詞|lyrics)\s*[:：]\s*(.+)$|「([^」]+)」", re.IGNORECASE)
_TIME_SPEC_RE = re.compile(
    r"^(?:(\d+):(\d{1,2})|(\d+(?:\.\d+)?))(?:-(?:(\d+):(\d{1,2})|(\d+(?:\.\d+)?)))?:([A-Za-z0-9_\u4e00-\u9fff\u3040-\u30ff ]+?)(?:@pan=([+-]?\d+(?:\.\d+)?))?$"
)


def _parse_sec(m_str: str | None, s_str: str | None, f_str: str | None) -> float:
    if f_str is not None:
        return float(f_str)
    return int(m_str or 0) * 60.0 + int(s_str or 0)


def _resolve_sfx_names(label: str) -> list[str]:
    clean = label.strip().lower().replace(" ", "_")
    if clean in SFX_TO_ID and clean != "none":
        return [clean]
    for alias, mapped in SFX_ALIASES.items():
        if alias.lower() in label.lower():
            return mapped
    return []


def _infer_bpm(prompt_lower: str) -> float:
    m = _BPM_RE.search(prompt_lower)
    if m:
        return float(max(45, min(210, int(m.group(1)))))
    if any(k in prompt_lower for k in ("dnb", "drum and bass", "碎拍")):
        return 172.0
    if any(k in prompt_lower for k in ("搖滾", "rock", "燃", "metal", "金屬", "anime", "動漫")):
        return 124.0
    if any(k in prompt_lower for k in ("edm", "電音", "techno", "house", "舞曲", "drop")):
        return 126.0
    if any(k in prompt_lower for k in ("輕快", "活潑", "快樂", "歡快", "陽光", "bouncy", "funk")):
        return 118.0
    if any(k in prompt_lower for k in ("古風", "中國風", "武俠", "國風", "古箏", "二胡")):
        return 94.0
    if any(k in prompt_lower for k in ("jazz", "爵士", "r&b", "rnb", "soul", "lofi", "lo-fi", "慵懶", "blues")):
        return 88.0
    if any(k in prompt_lower for k in ("hip hop", "hiphop", "trap", "饒舌", "說唱")):
        return 92.0
    if any(k in prompt_lower for k in ("抒情", "ballad", "慢歌", "民謠", "ambient", "環境", "治癒", "悲傷")):
        return 76.0
    return 108.0


_NOTE_PC_MAP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_KEY_ZH_PREFIX_RE = re.compile(r"([升降])\s*([A-G])\s*(大調|小調|major|minor|maj|min|m)?")
_KEY_STD_RE = re.compile(r"(?<![A-Za-z])([A-G])\s*(#|♯|b|♭)?\s*(大調|小調|major|minor|maj|min|m\b)")


def _infer_key_scale_and_register(prompt: str, vocal_style: str) -> tuple[int | None, str | None, str, str, str]:
    """Parses explicit musical key, mood-faithful scale, vocal register bias, drum style & melody character."""
    p_low = prompt.lower()
    target_root: int | None = None
    target_scale: str | None = None

    m_zh = _KEY_ZH_PREFIX_RE.search(prompt)
    if m_zh:
        acc, note, qual = m_zh.group(1), m_zh.group(2), (m_zh.group(3) or "").lower()
        target_root = (_NOTE_PC_MAP[note] + (1 if acc == "升" else -1)) % 12
        if qual in ("小調", "minor", "min", "m"):
            target_scale = "minor"
        elif qual in ("大調", "major", "maj"):
            target_scale = "major"
    else:
        for m in _KEY_STD_RE.finditer(prompt):
            note, acc, qual = m.group(1), (m.group(2) or ""), (m.group(3) or "").lower()
            delta = 1 if acc in ("#", "♯") else (-1 if acc in ("b", "♭") else 0)
            target_root = (_NOTE_PC_MAP[note] + delta) % 12
            if qual in ("小調", "minor", "min", "m"):
                target_scale = "minor"
            elif qual in ("大調", "major", "maj"):
                target_scale = "major"
            break

    is_asian = any(k in p_low for k in ("古風", "中國風", "武俠", "國風", "古箏", "二胡", "琵琶", "竹笛", "尺八", "五聲"))
    is_rock = any(k in p_low for k in ("搖滾", "rock", "燃", "metal", "金屬", "anime", "動漫"))
    is_jazz_rnb = any(k in p_low for k in ("爵士", "jazz", "r&b", "rnb", "soul", "靈魂", "慵懶", "lofi", "lo-fi", "funk", "city pop"))
    is_edm = any(k in p_low for k in ("電音", "edm", "cyber", "賽博", "techno", "house"))
    is_epic = any(k in p_low for k in ("史詩", "交響", "epic", "orchestra", "哥德", "gothic"))
    is_happy = any(k in p_low for k in ("快樂", "歡快", "陽光", "甜美", "輕快", "活潑", "青春", "清新", "幸福", "希望", "happy", "sunny", "bright", "uplifting", "sweet", "大調"))
    is_sad = any(k in p_low for k in ("悲傷", "憂鬱", "淒美", "心碎", "孤單", "難過", "眼淚", "哭", "黑暗", "離別", "思念", "小調", "sad", "melancholic", "dark", "tragic"))

    if target_scale is None:
        if is_asian:
            target_scale = "pentatonic_major" if is_happy and not is_sad else "pentatonic_minor"
        elif is_jazz_rnb and not is_rock:
            target_scale = "dorian"
        elif is_epic and not is_happy:
            target_scale = "harmonic_minor"
        elif is_sad:
            target_scale = "minor"
        elif is_happy and not is_rock:
            target_scale = "major"

    # Register bias
    if any(k in p_low for k in ("高音", "高亢", "女高音", "男高音", "清亮", "激昂", "穿雲", "soprano", "tenor", "high")) or vocal_style in ("female_soprano_opera", "male_tenor_opera"):
        reg_bias = "high"
    elif any(k in p_low for k in ("低沉", "低音", "磁性", "渾厚", "深沉", "男低音", "大叔", "baritone", "low", "deep")) or vocal_style in ("male_baritone",):
        reg_bias = "low"
    else:
        reg_bias = "normal"

    # Drum style
    if any(k in p_low for k in ("無鼓", "純鋼琴", "純吉他", "清唱", "無打擊", "no drums")):
        drum_style = "none"
    elif is_asian and not is_rock and not is_edm:
        drum_style = "ancient_perc"
    elif is_jazz_rnb:
        drum_style = "jazz_swing"
    elif any(k in p_low for k in ("trap", "饒舌", "說唱", "hip hop", "hiphop", "808")):
        drum_style = "trap_808"
    elif is_edm:
        drum_style = "edm_club"
    elif is_rock:
        drum_style = "rock"
    elif is_epic:
        drum_style = "orchestral"
    elif any(k in p_low for k in ("抒情", "慢歌", "民謠", "ballad", "悲傷", "溫柔", "治癒", "acoustic")):
        drum_style = "ballad_soft"
    else:
        drum_style = "acoustic"

    # Melody character
    if any(k in p_low for k in ("饒舌", "說唱", "rap", "fast")):
        mel_char = "rhythmic_rap"
    elif is_rock or any(k in p_low for k in ("爆發", "激昂", "燃", "跳躍", "活潑", "輕快", "bouncy")):
        mel_char = "energetic_leap" if (is_rock or "爆發" in p_low or "激昂" in p_low) else "bouncy_pop"
    elif is_asian or "悠揚" in p_low or "五聲" in p_low:
        mel_char = "pentatonic_grace"
    elif any(k in p_low for k in ("空靈", "吟唱", "ethereal", "環境")):
        mel_char = "ethereal_long"
    else:
        mel_char = "lyrical_flowing"

    return target_root, target_scale, reg_bias, drum_style, mel_char


def _infer_language_and_vocal(
    prompt: str,
    explicit_lang: str | None,
    explicit_vocal: str | None,
    explicit_lyrics: str | None,
) -> tuple[str, str]:
    p_low = prompt.lower()

    # Instrumental override
    if explicit_lang == "instrumental" or any(
        k in p_low for k in ("純音樂", "無人聲", "instrumental", "no vocal", "bgm")
    ):
        return "instrumental", "none"

    # Explicit vocal style
    vocal = "none"
    if explicit_vocal:
        v_key = explicit_vocal.strip().lower()
        if v_key in VOCAL_STYLE_TO_ID:
            vocal = v_key
        elif explicit_vocal.strip() in VOCAL_STYLE_ALIASES:
            vocal = VOCAL_STYLE_ALIASES[explicit_vocal.strip()]
    else:
        rem_v = p_low
        for alias in sorted(VOCAL_STYLE_ALIASES.keys(), key=len, reverse=True):
            al_low = alias.lower()
            if al_low in rem_v:
                if vocal == "none":
                    vocal = VOCAL_STYLE_ALIASES[alias]
                rem_v = rem_v.replace(al_low, " ")

    # Language detection
    if explicit_lang and explicit_lang in LANG_TO_ID:
        lang = explicit_lang
    else:
        has_zh = any(k in p_low for k in ("中文", "國語", "華語", "mandarin", "chinese"))
        has_ja = any(k in p_low for k in ("日文", "日語", "日系", "動漫", "japanese", "anime"))
        has_en = any(k in p_low for k in ("英文", "英語", "english"))
        has_voc = any(k in p_low for k in ("吟唱", "無詞", "哼唱", "vocalise", "chant"))

        if has_voc:
            lang = "vocalise"
        elif (has_zh and has_ja) or (has_zh and has_en) or (has_ja and has_en) or "混唱" in p_low or "雙語" in p_low:
            lang = "mixed"
        elif has_ja or re.search(r"[\u3040-\u30ff]", prompt):
            lang = "ja"
        elif has_zh:
            lang = "zh"
        elif has_en:
            lang = "en"
        elif explicit_lyrics:
            if re.search(r"[\u3040-\u30ff]", explicit_lyrics):
                lang = "ja"
            elif re.search(r"[\u4e00-\u9fff]", explicit_lyrics):
                lang = "zh"
            else:
                lang = "en"
        else:
            lang = "vocalise" if vocal.startswith("vocalise_") else "zh"

    if vocal == "none" and lang != "instrumental":
        if lang == "vocalise":
            vocal = "vocalise_angelic_ah"
        elif any(k in p_low for k in ("對唱", "男女合唱", "男女對唱", "duet")):
            vocal = "duet_male_female"
        elif any(k in p_low for k in ("大合唱", "唱詩班", "choir")):
            vocal = "epic_choir"
        elif "男" in p_low or "male" in p_low or "baritone" in p_low or "tenor" in p_low:
            if any(k in p_low for k in ("低沉", "磁性", "渾厚", "低音", "大叔", "爵士", "慵懶", "baritone")):
                vocal = "male_baritone"
            elif any(k in p_low for k in ("嘶吼", "重金屬", "metal", "screamo")):
                vocal = "male_screamo_metal"
            elif any(k in p_low for k in ("饒舌", "說唱", "rap", "trap")):
                vocal = "male_rap_flow"
            elif any(k in p_low for k in ("r&b", "rnb", "假音", "靈魂")):
                vocal = "male_rnb_falsetto"
            elif any(k in p_low for k in ("高音", "高亢", "激昂", "tenor", "歌劇")):
                vocal = "male_tenor_opera"
            elif any(k in p_low for k in ("搖滾", "rock", "燃")):
                vocal = "male_rock_raspy"
            elif any(k in p_low for k in ("抒情", "溫柔", "慢歌", "ballad", "悲傷")):
                vocal = "male_mandarin_ballad"
            else:
                vocal = "male_pop"
        elif lang == "ja":
            vocal = "female_anime_rock" if ("燃" in p_low or "搖滾" in p_low) else "female_pop"
        else:
            if any(k in p_low for k in ("女高音", "歌劇", "soprano")):
                vocal = "female_soprano_opera"
            elif any(k in p_low for k in ("氣音", "耳語", "空靈", "治癒", "輕聲", "溫柔")):
                vocal = "female_airy_whisper"
            elif any(k in p_low for k in ("爵士", "慵懶", "磁性", "r&b", "rnb", "soul")):
                vocal = "female_rnb_soul"
            elif any(k in p_low for k in ("古風", "民謠", "folk")):
                vocal = "female_folk_warm"
            elif any(k in p_low for k in ("燃", "動漫", "anime")):
                vocal = "female_anime_rock"
            elif any(k in p_low for k in ("搖滾", "rock", "爆發", "高亢")):
                vocal = "female_rock_belting"
            elif any(k in p_low for k in ("抒情", "悲傷", "慢歌", "ballad")):
                vocal = "female_mandarin_ballad"
            else:
                vocal = "female_pop"

    return lang, vocal


def parse_one_line_prompt(
    prompt: str,
    duration_sec: float = 45.0,
    explicit_lyrics: str | None = None,
    explicit_lang: str | None = None,
    explicit_inst: list[str] | None = None,
    explicit_sfx: list[str] | None = None,
    explicit_vocal: str | None = None,
    explicit_bpm: float | None = None,
    explicit_lyrics_is_custom: bool = False,
) -> ParsedSongSpec:
    p_low = prompt.lower()
    dur = float(max(4.0, min(180.0, duration_sec)))
    bpm = float(explicit_bpm) if explicit_bpm else _infer_bpm(p_low)
    lang, vocal = _infer_language_and_vocal(prompt, explicit_lang, explicit_vocal, explicit_lyrics)
    target_root_pc, target_scale, register_bias, drum_style, melody_character = _infer_key_scale_and_register(
        prompt, vocal
    )

    # Instruments
    inst_set: list[str] = []
    if explicit_inst:
        for item in explicit_inst:
            key = item.strip().lower()
            if key in INSTRUMENT_TO_ID and key != "none":
                if key not in inst_set:
                    inst_set.append(key)
            elif item.strip() in INSTRUMENT_ALIASES:
                for mapped in INSTRUMENT_ALIASES[item.strip()]:
                    if mapped not in inst_set:
                        inst_set.append(mapped)
    else:
        rem_p = p_low
        for alias in sorted(INSTRUMENT_ALIASES.keys(), key=len, reverse=True):
            al_low = alias.lower()
            if al_low in rem_p:
                for mapped in INSTRUMENT_ALIASES[alias]:
                    if mapped not in inst_set:
                        inst_set.append(mapped)
                rem_p = rem_p.replace(al_low, " ")

    if not inst_set:
        if any(k in p_low for k in ("爵士", "jazz", "r&b", "rnb", "soul", "lofi", "lo-fi", "慵懶")):
            inst_set = ["saxophone", "electric_piano_rhodes", "contrabass", "jazz_drums"]
        elif any(k in p_low for k in ("饒舌", "說唱", "hip hop", "hiphop", "trap")):
            inst_set = ["synth_bass_808", "electric_piano_rhodes", "synth_lead", "trap_drums"]
        elif any(k in p_low for k in ("搖滾", "rock", "燃", "anime")):
            inst_set = ["electric_guitar", "bass_guitar", "rock_drums", "piano"]
        elif any(k in p_low for k in ("古風", "中國風", "武俠", "國風")):
            inst_set = ["guzheng", "erhu", "dizi", "taiko"]
        elif any(k in p_low for k in ("電音", "edm", "cyber", "賽博")):
            inst_set = ["synth_lead", "synth_pad", "synth_bass_808", "edm_four_on_floor"]
        elif any(k in p_low for k in ("史詩", "交響", "epic", "orchestra")):
            inst_set = ["string_ensemble", "brass_section", "timpani", "choir_pad"]
        elif any(k in p_low for k in ("民謠", "folk", "鄉村", "country")):
            inst_set = ["acoustic_guitar", "violin", "harmonica", "cello"]
        else:
            inst_set = ["piano", "acoustic_guitar", "cello", "acoustic_drums"]

    inst_ids = [INSTRUMENT_TO_ID[i] for i in inst_set if i in INSTRUMENT_TO_ID]

    # SFX Events (explicit syntax first, then prose timeline inference)
    sfx_events: list[TimelineSFXEvent] = []
    if explicit_sfx:
        for idx, spec in enumerate(explicit_sfx):
            m = _TIME_SPEC_RE.match(spec.strip())
            if m:
                start = _parse_sec(m.group(1), m.group(2), m.group(3))
                if m.group(4) or m.group(6):
                    end = _parse_sec(m.group(4), m.group(5), m.group(6))
                else:
                    end = min(dur, start + 3.0)
                pan = float(m.group(8)) if m.group(8) else (0.0 if idx % 2 == 0 else 0.25)
                for sfx_name in _resolve_sfx_names(m.group(7)):
                    sfx_events.append(
                        TimelineSFXEvent(
                            sfx_name=sfx_name,
                            sfx_id=SFX_TO_ID[sfx_name],
                            start_sec=max(0.0, min(dur - 0.2, start)),
                            end_sec=max(min(dur, start + 0.5), min(dur, end)),
                            pan=max(-1.0, min(1.0, pan)),
                        )
                    )
            else:
                for sfx_name in _resolve_sfx_names(spec):
                    t0 = min(dur * 0.1 * idx, dur - 2.0)
                    sfx_events.append(
                        TimelineSFXEvent(
                            sfx_name=sfx_name,
                            sfx_id=SFX_TO_ID[sfx_name],
                            start_sec=max(0.0, t0),
                            end_sec=min(dur, t0 + 3.5),
                        )
                    )

    # Prose SFX scanning
    prose_matches: list[str] = []
    for alias in sorted(SFX_ALIASES.keys(), key=len, reverse=True):
        if alias.lower() in p_low:
            for sfx_name in SFX_ALIASES[alias]:
                if sfx_name not in prose_matches and all(e.sfx_name != sfx_name for e in sfx_events):
                    prose_matches.append(sfx_name)

    if prose_matches:
        has_intro_cue = any(k in p_low for k in ("前奏", "開頭", "intro", "opening"))
        has_mid_cue = any(k in p_low for k in ("中段", "間奏", "drop"))
        has_outro_cue = any(k in p_low for k in ("結尾", "尾奏", "outro", "ending"))
        intro_cap = min(2.4, max(1.6, dur * 0.08))
        ambient_sfx = {"heavy_storm", "rain", "thunder", "wind", "ocean_waves", "wind_chime", "vinyl_crackle"}
        impact_sfx = {"sword_unsheathe", "blade_whoosh", "metal_clash"}
        for idx, sfx_name in enumerate(prose_matches):
            if has_outro_cue and idx == len(prose_matches) - 1 and len(prose_matches) > 1 and not has_intro_cue:
                t0, t1 = max(0.0, dur * 0.84), dur
                gain_sfx = 0.45
            elif has_intro_cue and (sfx_name in ambient_sfx or sfx_name in impact_sfx):
                if sfx_name in impact_sfx:
                    t0 = max(0.4, intro_cap - 1.2 + 0.25 * (idx % 2))
                    t1 = min(dur, intro_cap + 0.15)
                    gain_sfx = 0.50
                elif sfx_name == "thunder":
                    t0, t1 = 0.15, min(dur, intro_cap + 0.15)
                    gain_sfx = 0.48
                else:
                    t0, t1 = 0.0, min(dur, intro_cap + 0.2)
                    gain_sfx = 0.30
            elif has_mid_cue and idx > 0:
                t0, t1 = dur * 0.45, min(dur, dur * 0.45 + 2.5)
                gain_sfx = 0.42
            elif idx == 0:
                t0, t1 = 0.0, min(dur, intro_cap)
                gain_sfx = 0.34 if sfx_name in ambient_sfx else 0.50
            else:
                t0 = min(intro_cap * 0.5, 0.4 + 0.5 * idx)
                t1 = min(dur, intro_cap + 0.2)
                gain_sfx = 0.32 if sfx_name in ambient_sfx else 0.48
            pan = -0.25 if idx % 2 == 0 else 0.25
            sfx_events.append(
                TimelineSFXEvent(
                    sfx_name=sfx_name,
                    sfx_id=SFX_TO_ID[sfx_name],
                    start_sec=round(max(0.0, t0), 2),
                    end_sec=round(max(t0 + 0.8, t1), 2),
                    gain=gain_sfx,
                    pan=pan,
                )
            )

    # Lyrics extraction / expressive vocalise fallback
    lyrics = explicit_lyrics or ""
    matched_quote = False
    if not lyrics:
        qm = _QUOTE_LYRIC_RE.search(prompt)
        if qm:
            lyrics = (qm.group(1) or qm.group(2) or "").strip()
            matched_quote = bool(lyrics)
    is_custom_lyrics = bool(explicit_lyrics_is_custom or matched_quote)

    if not lyrics and lang != "instrumental":
        if lang == "vocalise":
            lyrics = "[Intro] <vocalise:mm> <breath> [Verse] <vocalise:ah> <vibrato> [Chorus] <vocalise:oh> <belt> [Outro] <vocalise:ah> <whisper>"
        elif lang == "ja":
            lyrics = "[Intro] <breath> [Verse] <vocalise:ah> [Chorus] <vocalise:oh> <belt> [Outro] <vocalise:mm>"
        elif lang == "mixed":
            lyrics = "[Intro] <breath> [Verse] <zh> <vocalise:ah> [Chorus] <ja> <vocalise:oh> <belt> [Outro] <vocalise:mm>"
        else:
            lyrics = "[Intro] <breath> [Verse] <vocalise:ah> [Chorus] <vocalise:la> <belt> [Outro] <vocalise:mm>"

    return ParsedSongSpec(
        raw_prompt=prompt,
        duration_sec=dur,
        bpm=bpm,
        language=lang,
        language_id=LANG_TO_ID[lang],
        vocal_style=vocal,
        vocal_style_id=VOCAL_STYLE_TO_ID.get(vocal, 0),
        instruments=inst_set,
        instrument_ids=inst_ids,
        sfx_events=sfx_events,
        lyrics=lyrics,
        custom_lyrics=is_custom_lyrics,
        target_root_pc=target_root_pc,
        target_scale=target_scale,
        register_bias=register_bias,
        drum_style=drum_style,
        melody_character=melody_character,
    )
