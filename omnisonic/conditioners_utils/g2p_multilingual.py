"""Zero-pretrained deterministic multilingual lyric & vocalise phoneme-byte tokenizer."""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

try:
    from pypinyin import Style, pinyin as _pypinyin
except Exception:  # pragma: no cover - optional at pure unit-test minimal env
    _pypinyin = None

# Token layout inside vocab_size=4096:
# 0..31    : special & control tags
# 32..63   : structure & vocal expression tags
# 64..127  : language / vocalise phoneme tags
# 256..511 : raw UTF-8 byte fallback (never drops to <unk>)
# 512..4095: deterministic hashed phoneme/syllable bucket (Mandarin tonal finals, Japanese morae, English clusters)
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SEP_ID = 3
BYTE_OFFSET = 256
PHONEME_OFFSET = 512
DEFAULT_VOCAB_SIZE = 4096

SPECIAL_TOKENS: dict[str, int] = {
    "<pad>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<sep>": 3,
    "<zh>": 4,
    "<en>": 5,
    "<ja>": 6,
    "<vocalise>": 7,
    "<instrumental>": 8,
    "<mixed>": 9,
    "[Intro]": 32,
    "[Verse]": 33,
    "[PreChorus]": 34,
    "[Chorus]": 35,
    "[Bridge]": 36,
    "[Drop]": 37,
    "[Outro]": 38,
    "[Solo]": 39,
    "<vibrato>": 40,
    "<breath>": 41,
    "<falsetto>": 42,
    "<belt>": 43,
    "<whisper>": 44,
    "<vocalise:ah>": 64,
    "<vocalise:oh>": 65,
    "<vocalise:ee>": 66,
    "<vocalise:oo>": 67,
    "<vocalise:mm>": 68,
    "<vocalise:la>": 69,
    "<vocalise:na>": 70,
    "<Q>": 71,      # Japanese geminate consonant sokuon
    "<N>": 72,      # Japanese moraic nasal
    "<LONG>": 73,   # Japanese vowel elongation
}

# Built-in Hiragana/Katakana -> moraic romaji table (no external NLP model)
_KANA_TO_MORA: dict[str, str] = {
    # Digraphs (checked before single kana)
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo",
    "しゃ": "sha", "しゅ": "shu", "しょ": "sho",
    "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho",
    "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo",
    "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo",
    "みゃ": "mya", "みゅ": "myu", "みょ": "myo",
    "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo",
    "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo",
    "じゃ": "ja", "じゅ": "ju", "じょ": "jo",
    "びゃ": "bya", "びゅ": "byu", "びょ": "byo",
    "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo",
    "キャ": "kya", "キュ": "kyu", "キョ": "kyo",
    "シャ": "sha", "シュ": "shu", "ショ": "sho",
    "チャ": "cha", "チュ": "chu", "チョ": "cho",
    "ニャ": "nya", "ニュ": "nyu", "ニョ": "nyo",
    "ヒャ": "hya", "ヒュ": "hyu", "ヒョ": "hyo",
    "ミャ": "mya", "ミュ": "myu", "ミョ": "myo",
    "リャ": "rya", "リュ": "ryu", "リョ": "ryo",
    "ギャ": "gya", "ギュ": "gyu", "ギョ": "gyo",
    "ジャ": "ja", "ジュ": "ju", "ジョ": "jo",
    "ビャ": "bya", "ビュ": "byu", "ビョ": "byo",
    "ピャ": "pya", "ピュ": "pyu", "ピョ": "pyo",
    # Monographs Hiragana
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "を": "wo", "ん": "<N>", "っ": "<Q>",
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o",
    # Monographs Katakana
    "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o",
    "カ": "ka", "キ": "ki", "ク": "ku", "ケ": "ke", "コ": "ko",
    "サ": "sa", "シ": "shi", "ス": "su", "セ": "se", "ソ": "so",
    "タ": "ta", "チ": "chi", "ツ": "tsu", "テ": "te", "ト": "to",
    "ナ": "na", "ニ": "ni", "ヌ": "nu", "ネ": "ne", "ノ": "no",
    "ハ": "ha", "ヒ": "hi", "フ": "fu", "ヘ": "he", "ホ": "ho",
    "マ": "ma", "ミ": "mi", "ム": "mu", "メ": "me", "モ": "mo",
    "ヤ": "ya", "ユ": "yu", "ヨ": "yo",
    "ラ": "ra", "リ": "ri", "ル": "ru", "レ": "re", "ロ": "ro",
    "ワ": "wa", "ヲ": "wo", "ン": "<N>", "ッ": "<Q>", "ー": "<LONG>",
    "ガ": "ga", "ギ": "gi", "グ": "gu", "ゲ": "ge", "ゴ": "go",
    "ザ": "za", "ジ": "ji", "ズ": "zu", "ゼ": "ze", "ゾ": "zo",
    "ダ": "da", "ヂ": "ji", "ヅ": "zu", "デ": "de", "ド": "do",
    "バ": "ba", "ビ": "bi", "ブ": "bu", "ベ": "be", "ボ": "bo",
    "パ": "pa", "ピ": "pi", "プ": "pu", "ペ": "pe", "ポ": "po",
}

_TAG_PATTERN = re.compile(r"(\[[A-Za-z0-9_]+\]|<[A-Za-z0-9_:]+>)")
_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")
_KANA_CHAR = re.compile(r"[\u3040-\u30ff]")
_LATIN_WORD = re.compile(r"[A-Za-z']+")
_EN_CLUSTER_RE = re.compile(r"ch|sh|th|ph|wh|qu|ck|ng|[aeiouy]+|[^aeiouy]", re.IGNORECASE)

_PINYIN_INITIALS = (
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w",
)


class MultilingualLyricTokenizer:
    """Deterministic zh/en/ja/vocalise phoneme + UTF-8 byte hybrid tokenizer."""

    def __init__(self, vocab_size: int = DEFAULT_VOCAB_SIZE) -> None:
        if vocab_size < 1024:
            raise ValueError(f"vocab_size must be >= 1024, got {vocab_size}")
        self.vocab_size = vocab_size
        self.pad_id = PAD_ID
        self.bos_id = BOS_ID
        self.eos_id = EOS_ID

    def _hash_phoneme(self, symbol: str) -> int:
        if symbol in SPECIAL_TOKENS:
            return SPECIAL_TOKENS[symbol]
        digest = hashlib.blake2b(symbol.encode("utf-8"), digest_size=4).digest()
        val = int.from_bytes(digest, "little")
        span = self.vocab_size - PHONEME_OFFSET
        return PHONEME_OFFSET + (val % span)

    def _encode_bytes(self, text: str) -> list[int]:
        return [BYTE_OFFSET + b for b in text.encode("utf-8")]

    def _encode_mandarin_char(self, ch: str) -> list[int]:
        if _pypinyin is not None:
            res = _pypinyin(ch, style=Style.TONE3, neutral_tone_with_five=True)
            if res and res[0]:
                py = res[0][0].lower()
                for init in _PINYIN_INITIALS:
                    if py.startswith(init) and len(py) > len(init):
                        final = py[len(init):]
                        return [
                            self._hash_phoneme(f"zh_i:{init}"),
                            self._hash_phoneme(f"zh_f:{final}"),
                        ]
                return [self._hash_phoneme(f"zh_f:{py}")]
        return self._encode_bytes(ch)

    def _encode_english_word(self, word: str) -> list[int]:
        clusters = _EN_CLUSTER_RE.findall(word.lower())
        if not clusters:
            return self._encode_bytes(word)
        return [self._hash_phoneme(f"en:{c}") for c in clusters]

    def encode(
        self,
        text: str,
        language: str = "mixed",
        max_len: int = 512,
        add_special_tokens: bool = True,
    ) -> list[int]:
        tokens: list[int] = []
        if add_special_tokens:
            tokens.append(BOS_ID)
            lang_tag = f"<{language}>"
            if lang_tag in SPECIAL_TOKENS:
                tokens.append(SPECIAL_TOKENS[lang_tag])

        parts = _TAG_PATTERN.split(text or "")
        for part in parts:
            if not part:
                continue
            if part in SPECIAL_TOKENS:
                tokens.append(SPECIAL_TOKENS[part])
                continue
            i = 0
            n = len(part)
            while i < n:
                # 1. Check 2-char kana digraph
                if i + 1 < n and part[i : i + 2] in _KANA_TO_MORA:
                    mora = _KANA_TO_MORA[part[i : i + 2]]
                    tokens.append(self._hash_phoneme(f"ja:{mora}"))
                    i += 2
                    continue
                ch = part[i]
                # 2. Single kana
                if ch in _KANA_TO_MORA:
                    mora = _KANA_TO_MORA[ch]
                    if mora in SPECIAL_TOKENS:
                        tokens.append(SPECIAL_TOKENS[mora])
                    else:
                        tokens.append(self._hash_phoneme(f"ja:{mora}"))
                    i += 1
                    continue
                # 3. English word span
                if ch.isascii() and ch.isalpha():
                    m = _LATIN_WORD.match(part, i)
                    if m:
                        tokens.extend(self._encode_english_word(m.group(0)))
                        i = m.end()
                        continue
                # 4. CJK ideograph (Mandarin pinyin if zh/mixed, else UTF-8 bytes + ja kanji marker)
                if _CJK_CHAR.match(ch):
                    if language == "ja":
                        tokens.extend(self._encode_bytes(ch))
                    else:
                        tokens.extend(self._encode_mandarin_char(ch))
                    i += 1
                    continue
                # 5. Whitespace / punctuation -> separator or UTF-8 byte
                if ch in ("\n", "|", "。", "，", ",", ";"):
                    tokens.append(SEP_ID)
                elif not ch.isspace():
                    tokens.extend(self._encode_bytes(ch))
                i += 1

        if add_special_tokens:
            if len(tokens) >= max_len:
                tokens = tokens[: max_len - 1]
            tokens.append(EOS_ID)
        else:
            tokens = tokens[:max_len]
        return tokens

    def batch_encode(
        self,
        texts: Sequence[str],
        languages: Sequence[str] | None = None,
        max_len: int = 512,
    ) -> tuple[list[list[int]], list[list[bool]]]:
        if languages is None:
            languages = ["mixed"] * len(texts)
        encoded = [
            self.encode(t, language=lang, max_len=max_len)
            for t, lang in zip(texts, languages)
        ]
        peak_len = max((len(seq) for seq in encoded), default=2)
        peak_len = min(max(peak_len, 2), max_len)
        padded: list[list[int]] = []
        masks: list[list[bool]] = []
        for seq in encoded:
            pad_n = peak_len - len(seq)
            padded.append(seq + [PAD_ID] * pad_n)
            masks.append([True] * len(seq) + [False] * pad_n)
        return padded, masks
