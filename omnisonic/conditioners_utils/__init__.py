"""Multilingual G2P, instrument/SFX taxonomy, and one-line prompt parsing."""

from omnisonic.conditioners_utils.g2p_multilingual import MultilingualLyricTokenizer
from omnisonic.conditioners_utils.lyric_writer import generate_song_title_and_lyrics
from omnisonic.conditioners_utils.prompt_parser import ParsedSongSpec, TimelineSFXEvent, parse_one_line_prompt
from omnisonic.conditioners_utils.taxonomy import (
    ID_TO_INSTRUMENT,
    ID_TO_LANG,
    ID_TO_SFX,
    ID_TO_VOCAL_STYLE,
    INSTRUMENT_TO_ID,
    LANG_TO_ID,
    SFX_TO_ID,
    VOCAL_STYLE_TO_ID,
)

__all__ = [
    "INSTRUMENT_TO_ID",
    "ID_TO_INSTRUMENT",
    "SFX_TO_ID",
    "ID_TO_SFX",
    "VOCAL_STYLE_TO_ID",
    "ID_TO_VOCAL_STYLE",
    "LANG_TO_ID",
    "ID_TO_LANG",
    "MultilingualLyricTokenizer",
    "TimelineSFXEvent",
    "ParsedSongSpec",
    "parse_one_line_prompt",
]
