"""Builds continuous unbroken studio human singing phrase bank from 240 anechoic Opencpop phrases."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf
import torch
import torchaudio

_KRUM_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KRUM_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)

_INITS = {
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s", "y", "w",
}

_BIGRAM_ZH: dict[tuple[str, str], str] = {
    ("xing", "hai"): "星海", ("wo", "men"): "我們", ("wei", "xiao"): "微笑", ("chen", "ai"): "塵埃",
    ("shun", "jian"): "瞬間", ("dong", "jie"): "凍結", ("shi", "jian"): "時間", ("shuang", "yan"): "雙眼",
    ("jian", "ding"): "堅定", ("ming", "tian"): "明天", ("mei", "you"): "沒有", ("ye", "xv"): "也許",
    ("yi", "jing"): "已經", ("gan", "shou"): "感受", ("zhi", "jian"): "指尖", ("fa", "duan"): "髮端",
    ("feng", "kuang"): "瘋狂", ("shan", "beng"): "山崩", ("hai", "xiao"): "海嘯", ("shi", "jie"): "世界",
    ("hei", "ye"): "黑夜", ("guang", "mang"): "光芒", ("hui", "yi"): "回憶", ("wen", "rou"): "溫柔",
    ("gu", "dan"): "孤單", ("xin", "tiao"): "心跳", ("meng", "xiang"): "夢想", ("tian", "kong"): "天空",
    ("feng", "yu"): "風雨", ("yan", "lei"): "眼淚", ("yong", "yuan"): "永遠", ("ru", "he"): "如何",
    ("mian", "dui"): "面對", ("hao", "han"): "浩瀚", ("piao", "fu"): "漂浮", ("wu", "nai"): "無奈",
    ("wei", "le"): "為了", ("xiang", "dao"): "想到", ("wang", "zhe"): "望著", ("ji", "zhu"): "記住",
    ("yi", "pian"): "一片", ("mei", "li"): "美麗", ("wen", "nuan"): "溫暖", ("xing", "chen"): "星辰",
    ("cheng", "shi"): "城市", ("feng", "jing"): "風景", ("li", "liang"): "力量", ("zi", "you"): "自由",
    ("yuan", "fang"): "遠方", ("guo", "qv"): "過去", ("wei", "lai"): "未來", ("sheng", "ming"): "生命",
    ("ling", "hun"): "靈魂", ("ji", "mo"): "寂寞", ("bei", "shang"): "悲傷", ("kuai", "le"): "快樂",
    ("xing", "fu"): "幸福", ("xi", "wang"): "希望", ("yong", "qi"): "勇氣", ("jian", "chi"): "堅持",
    ("fang", "qi"): "放棄", ("hu", "xi"): "呼吸", ("sheng", "yin"): "聲音", ("xuan", "lv"): "旋律",
    ("ji", "yi"): "記憶", ("si", "nian"): "思念", ("ai", "qing"): "愛情", ("ni", "de"): "你的",
    ("wo", "de"): "我的", ("ta", "de"): "他的", ("zhi", "dao"): "知道", ("ming", "bai"): "明白",
    ("xiang", "xin"): "相信", ("deng", "dai"): "等待", ("li", "kai"): "離開", ("hui", "lai"): "回來",
    ("kan", "jian"): "看見", ("ting", "jian"): "聽見", ("shuo", "chu"): "說出", ("biao", "shi"): "表示",
    ("chuan", "guo"): "穿過", ("fei", "xiang"): "飛翔", ("ben", "pao"): "奔跑", ("ran", "shao"): "燃燒",
    ("zhan", "fang"): "綻放", ("shui", "mian"): "水面", ("yue", "guang"): "月光", ("yang", "guang"): "陽光",
    ("feng", "er"): "風兒", ("yu", "shui"): "雨水", ("xue", "hua"): "雪花", ("hua", "ban"): "花瓣",
    ("chun", "tian"): "春天", ("xia", "tian"): "夏天", ("qiu", "tian"): "秋天", ("dong", "tian"): "冬天",
    ("qing", "chun"): "青春", ("sui", "yue"): "歲月", ("shi", "guang"): "時光", ("ren", "sheng"): "人生",
    ("shao", "nian"): "少年", ("hai", "bian"): "海邊", ("shan", "ding"): "山頂", ("yun", "duan"): "雲端",
    ("ye", "kong"): "夜空", ("xing", "guang"): "星光", ("zhao", "liang"): "照亮", ("shou", "hu"): "守護",
    ("yong", "bao"): "擁抱", ("wei", "xiao"): "微笑", ("gan", "dong"): "感動", ("xin", "dong"): "心動",
    ("mi", "mang"): "迷茫", ("zhen", "shi"): "真實", ("meng", "jing"): "夢境", ("huan", "xiang"): "幻想",
    ("zi", "ji"): "自己", ("bi", "ci"): "彼此", ("shui", "jing"): "水晶", ("cai", "hong"): "彩虹",
    ("wu", "yun"): "烏雲", ("shan", "dian"): "閃電", ("lei", "ming"): "雷鳴", ("feng", "bao"): "風暴",
    ("jiao", "bu"): "腳步", ("qian", "fang"): "前方", ("jin", "tou"): "盡頭", ("kai", "shi"): "開始",
    ("jie", "shu"): "結束", ("chong", "xin"): "重新", ("zai", "ci"): "再次", ("yi", "qi"): "一起",
    ("bu", "zai"): "不再", ("bu", "hui"): "不會", ("bu", "neng"): "不能", ("bu", "yao"): "不要",
    ("zen", "me"): "怎麼", ("wei", "shen"): "為什", ("shen", "me"): "什麼", ("na", "li"): "哪裡",
    ("zhe", "li"): "這裡", ("zhe", "yang"): "這樣", ("na", "yang"): "那樣", ("yi", "yang"): "一樣",
    ("zui", "hou"): "最後", ("di", "yi"): "第一", ("suo", "you"): "所有", ("yi", "qie"): "一切",
    ("mei", "ge"): "每個", ("ru", "guo"): "如果", ("sui", "ran"): "雖然", ("dan", "shi"): "但是",
    ("yin", "wei"): "因為", ("suo", "yi"): "所以", ("zhi", "yao"): "只要", ("hai", "shi"): "還是",
    ("ji", "jing"): "寂靜", ("ji", "de"): "記得", ("shou", "ge"): "首歌", ("sha", "na"): "剎那",
    ("cha", "na"): "剎那", ("ye", "ji"): "也記", ("zhe", "yi"): "這一", ("na", "yi"): "那一",
}

_NGRAM_ZH: dict[tuple[str, ...], str] = {
    ("bu", "yue", "er", "tong"): "不約而同",
    ("bu", "yve", "er", "tong"): "不約而同",
    ("xia", "yi", "miao"): "下一秒",
    ("yi", "sha", "na"): "一剎那",
    ("yi", "cha", "na"): "一剎那",
    ("yi", "shou", "ge"): "一首歌",
    ("jiu", "suan", "shi"): "就算是",
    ("gu", "zi", "li"): "骨子裡",
}

_SYL_ZH: dict[str, str] = {
    "a": "啊", "ai": "愛", "an": "安", "ang": "昂", "ao": "傲",
    "ba": "吧", "bai": "白", "ban": "半", "bang": "旁", "bao": "抱", "bei": "悲", "ben": "奔", "beng": "崩",
    "bi": "彼", "bian": "邊", "biao": "表", "bie": "別", "bin": "濱", "bing": "冰", "bo": "波", "bu": "不",
    "ca": "擦", "cai": "彩", "can": "殘", "cang": "蒼", "cao": "草", "ce": "側", "cen": "岑", "ceng": "曾",
    "cha": "茶", "chai": "拆", "chan": "纏", "chang": "長", "chao": "潮", "che": "澈", "chen": "塵", "cheng": "城",
    "chi": "癡", "chong": "重", "chou": "愁", "chu": "初", "chuan": "穿", "chuang": "窗", "chui": "吹", "chun": "春", "chuo": "綽", "ci": "此", "cong": "從", "cou": "湊", "cu": "簇", "cuan": "竄", "cui": "脆", "cun": "存", "cuo": "錯",
    "da": "大", "dai": "帶", "dan": "單", "dang": "當", "dao": "到", "de": "的", "dei": "得", "deng": "等",
    "di": "地", "dian": "點", "diao": "凋", "die": "蝶", "ding": "定", "diu": "丟", "dong": "動", "dou": "都",
    "du": "獨", "duan": "段", "dui": "對", "dun": "頓", "duo": "多",
    "e": "額", "ei": "欸", "en": "恩", "er": "而",
    "fa": "髮", "fan": "繁", "fang": "方", "fei": "飛", "fen": "紛", "feng": "風", "fo": "佛", "fou": "否", "fu": "浮",
    "ga": "嘎", "gai": "該", "gan": "感", "gang": "剛", "gao": "高", "ge": "歌", "gei": "給", "gen": "跟", "geng": "更",
    "gong": "共", "gou": "夠", "gu": "孤", "gua": "掛", "guai": "怪", "guan": "關", "guang": "光", "gui": "歸", "gun": "滾", "guo": "過",
    "ha": "哈", "hai": "海", "han": "寒", "hang": "航", "hao": "好", "he": "和", "hei": "黑", "hen": "很", "heng": "恆",
    "hong": "紅", "hou": "後", "hu": "呼", "hua": "花", "huai": "懷", "huan": "幻", "huang": "荒", "hui": "回", "hun": "魂", "huo": "火",
    "ji": "記", "jia": "家", "jian": "見", "jiang": "江", "jiao": "交", "jie": "界", "jin": "今", "jing": "靜", "jiong": "迥", "jiu": "久",
    "jv": "聚", "jvan": "卷", "jve": "覺", "jvn": "君",
    "ka": "卡", "kai": "開", "kan": "看", "kang": "康", "kao": "靠", "ke": "可", "ken": "肯", "keng": "鏗",
    "kong": "空", "kou": "口", "ku": "哭", "kua": "跨", "kuai": "快", "kuan": "寬", "kuang": "狂", "kui": "窺", "kun": "困", "kuo": "闊",
    "la": "啦", "lai": "來", "lan": "藍", "lang": "浪", "lao": "老", "le": "了", "lei": "淚", "leng": "冷",
    "li": "離", "lia": "倆", "lian": "戀", "liang": "亮", "liao": "了", "lie": "烈", "lin": "林", "ling": "零", "liu": "流",
    "long": "龍", "lou": "樓", "lu": "路", "luan": "亂", "lun": "輪", "luo": "落", "lv": "旅", "lve": "掠",
    "ma": "嗎", "mai": "埋", "man": "漫", "mang": "茫", "mao": "貓", "me": "麼", "mei": "沒", "men": "們", "meng": "夢",
    "mi": "迷", "mian": "面", "miao": "秒", "mie": "滅", "min": "敏", "ming": "明", "miu": "謬", "mo": "默", "mou": "某", "mu": "暮",
    "na": "那", "nai": "奈", "nan": "難", "nang": "囊", "nao": "鬧", "ne": "呢", "nei": "內", "nen": "嫩", "neng": "能",
    "ni": "你", "nian": "念", "niang": "釀", "niao": "鳥", "nie": "捏", "nin": "您", "ning": "凝", "niu": "流", "nong": "濃", "nou": "某",
    "nu": "怒", "nuan": "暖", "nuo": "諾", "nv": "女", "nve": "虐",
    "o": "喔", "ou": "歐",
    "pa": "怕", "pai": "拍", "pan": "盼", "pang": "旁", "pao": "跑", "pei": "陪", "pen": "噴", "peng": "碰",
    "pi": "疲", "pian": "片", "piao": "漂", "pie": "瞥", "pin": "拼", "ping": "平", "po": "破", "pou": "剖", "pu": "撲",
    "qi": "起", "qia": "恰", "qian": "千", "qiang": "牆", "qiao": "悄", "qie": "切", "qin": "琴", "qing": "晴", "qiong": "窮", "qiu": "秋",
    "qv": "去", "qvan": "全", "qve": "卻", "qvn": "群",
    "ran": "燃", "rang": "讓", "rao": "繞", "re": "熱", "ren": "人", "reng": "仍", "ri": "日", "rong": "融", "rou": "柔",
    "ru": "如", "ruan": "軟", "rui": "蕊", "run": "潤", "ruo": "若",
    "sa": "灑", "sai": "賽", "san": "散", "sang": "喪", "sao": "掃", "se": "色", "sen": "森", "seng": "僧",
    "sha": "沙", "shai": "曬", "shan": "山", "shang": "傷", "shao": "少", "she": "捨", "shen": "深", "sheng": "聲",
    "shi": "時", "shou": "首", "shu": "書", "shua": "刷", "shuai": "衰", "shuan": "拴", "shuang": "雙", "shui": "水", "shun": "瞬", "shuo": "說",
    "si": "思", "song": "送", "sou": "搜", "su": "訴", "suan": "酸", "sui": "歲", "sun": "損", "suo": "所",
    "ta": "她", "tai": "太", "tan": "嘆", "tang": "燙", "tao": "逃", "te": "特", "teng": "疼", "ti": "提",
    "tian": "天", "tiao": "跳", "tie": "貼", "ting": "聽", "tong": "痛", "tou": "透", "tu": "途", "tuan": "團", "tui": "退", "tun": "吞", "tuo": "託",
    "wa": "哇", "wai": "外", "wan": "晚", "wang": "望", "wei": "微", "wen": "溫", "weng": "嗡", "wo": "我", "wu": "無",
    "xi": "惜", "xia": "下", "xian": "線", "xiang": "想", "xiao": "笑", "xie": "寫", "xin": "心", "xing": "星", "xiong": "胸", "xiu": "休",
    "xv": "許", "xvan": "旋", "xve": "雪", "xvn": "尋",
    "ya": "呀", "yan": "眼", "yang": "陽", "yao": "遙", "ye": "也", "yi": "一", "yin": "音", "ying": "影", "yong": "永", "you": "有",
    "yv": "雨", "yvan": "遠", "yve": "月", "yvn": "雲",
    "za": "雜", "zai": "在", "zan": "暫", "zang": "藏", "zao": "早", "ze": "擇", "zei": "賊", "zen": "怎", "zeng": "增",
    "zha": "扎", "zhai": "摘", "zhan": "綻", "zhang": "張", "zhao": "照", "zhe": "著", "zhen": "真", "zheng": "正",
    "zhi": "只", "zhong": "中", "zhou": "洲", "zhu": "住", "zhua": "抓", "zhuai": "拽", "zhuan": "轉", "zhuang": "裝", "zhui": "追", "zhun": "準", "zhuo": "捉",
    "zi": "字", "zong": "總", "zou": "走", "zu": "足", "zuan": "鑽", "zui": "最", "zun": "尊", "zuo": "做",
}


def _decode_opencpop_phonemes_to_zh(ph_str: str) -> str:
    """Converts Opencpop space-separated phoneme string into readable Traditional Chinese lyrics."""
    toks = [t.strip() for t in (ph_str or "").split() if t.strip()]
    syls: list[str] = []  # syllables or " " breath separators
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in ("AP", "SP"):
            if syls and syls[-1] != " ":
                syls.append(" ")
            i += 1
            continue
        if t in _INITS:
            if i + 1 < len(toks) and toks[i + 1] not in _INITS and toks[i + 1] not in ("AP", "SP"):
                init, rime = t, toks[i + 1]
                i += 2
            else:
                i += 1
                continue
        else:
            init, rime = "", t
            i += 1
        # Skip consecutive melismatic repetitions of the same vowel hold (e.g. "h ai ai ai")
        while i < len(toks) and toks[i] == rime:
            i += 1
        key = f"{init}{rime}"
        if init in ("y", "w") and rime == "ou":
            key = f"{init}ou"
        elif init == "w" and rime == "ei":
            key = "wei"
        elif init in ("j", "q", "x", "y") and rime.startswith("u"):
            key = f"{init}v{rime[1:]}"
        syls.append(key)

    while syls and syls[-1] == " ":
        syls.pop()

    out_chars: list[str] = []
    idx = 0
    while idx < len(syls):
        cur = syls[idx]
        if cur == " ":
            if out_chars and out_chars[-1] != " ":
                out_chars.append(" ")
            idx += 1
            continue
        matched = False
        for ng_len in (4, 3):
            if idx + ng_len <= len(syls):
                ng = tuple(syls[idx : idx + ng_len])
                if " " not in ng and ng in _NGRAM_ZH:
                    out_chars.append(_NGRAM_ZH[ng])
                    idx += ng_len
                    matched = True
                    break
        if matched:
            continue
        if idx + 1 < len(syls) and syls[idx + 1] != " ":
            bg = (cur, syls[idx + 1])
            if bg in _BIGRAM_ZH:
                out_chars.append(_BIGRAM_ZH[bg])
                idx += 2
                continue
        out_chars.append(_SYL_ZH.get(cur, "啊"))
        idx += 1
    return "".join(out_chars).strip()


def _detect_key_krumhansl(midi_voiced: np.ndarray) -> tuple[int, str]:
    hist = np.zeros(12, dtype=np.float64)
    for m in midi_voiced:
        hist[int(round(m)) % 12] += 1.0
    if hist.sum() < 1e-6 or np.std(hist) < 1e-9:
        return 0, "minor"

    best_corr = -1e9
    best_root = 0
    best_scale = "minor"
    for r_pc in range(12):
        maj_rot = np.roll(_KRUM_MAJOR, r_pc)
        min_rot = np.roll(_KRUM_MINOR, r_pc)
        c_maj = float(np.corrcoef(hist, maj_rot)[0, 1])
        c_min = float(np.corrcoef(hist, min_rot)[0, 1])
        if c_maj > best_corr:
            best_corr, best_root, best_scale = c_maj, r_pc, "major"
        if c_min > best_corr:
            best_corr, best_root, best_scale = c_min, r_pc, "minor"
    return best_root, best_scale


def _match_hf_brightness(seg_norm: torch.Tensor, sr: int = 44100, target_ratio: float = 0.22) -> torch.Tensor:
    n = seg_norm.numel()
    if n < 256:
        return seg_norm
    spec = torch.fft.rfft(seg_norm)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sr))
    lf_e = spec[(freqs >= 120.0) & (freqs < 2800.0)].abs().pow(2).sum().item()
    hf_e = spec[freqs >= 2800.0].abs().pow(2).sum().item()
    if lf_e < 1e-8 or hf_e < 1e-10:
        return seg_norm
    ratio = math.sqrt(hf_e / lf_e)
    gain_hf = max(0.81, min(1.23, math.sqrt(target_ratio / max(0.02, ratio))))
    shelf = 1.0 + (gain_hf - 1.0) * torch.sigmoid((freqs - 2800.0) / 350.0)
    return torch.fft.irfft(spec * shelf, n=n).clamp(-0.93, 0.93)


def build_continuous_phrase_bank(
    clean_dir: Path = Path("data_cache/raw/normalized/opencpop_clean"),
    out_path: Path = Path("data_cache/opencpop_bank/continuous_phrases.pt"),
) -> dict[str, int]:
    sr = 44100
    wav_files = sorted(clean_dir.glob("acesinger1_*.wav"))
    phrases: list[dict] = []

    for wav_p in wav_files:
        json_p = wav_p.with_suffix(".json")
        raw_lyrics = ""
        if json_p.exists():
            try:
                raw_lyrics = json.loads(json_p.read_text(encoding="utf-8")).get("lyrics", "")
            except Exception:
                pass
        zh_text = _decode_opencpop_phonemes_to_zh(raw_lyrics)
        if len(zh_text.replace(" ", "")) < 4:
            continue

        arr, w_sr = sf.read(str(wav_p), dtype="float32")
        if arr.ndim == 2:
            arr = arr.mean(axis=-1)
        if int(w_sr) != sr:
            arr = torchaudio.functional.resample(torch.from_numpy(arr).unsqueeze(0), int(w_sr), sr)[0].numpy()

        peak = float(np.abs(arr).max())
        if peak < 1e-3:
            continue
        arr = arr / peak * 0.90

        active = np.where(np.abs(arr) > 0.014)[0]
        if len(active) < int(1.6 * sr):
            continue
        s0 = max(0, int(active[0]) - int(0.085 * sr))
        s1 = min(len(arr), int(active[-1]) + int(0.130 * sr))
        trim = np.ascontiguousarray(arr[s0:s1], dtype=np.float64)
        dur_sec = len(trim) / float(sr)
        if not (2.0 <= dur_sec <= 7.5):
            continue

        f0, t_ax = pw.dio(trim, sr, frame_period=10.0, f0_floor=110.0, f0_ceil=780.0)
        f0 = pw.stonemask(trim, f0, t_ax, sr)
        ap = pw.d4c(trim, f0, t_ax, sr)
        voiced_mask = f0 > 95.0
        voiced_ratio = float(voiced_mask.mean())
        if voiced_ratio < 0.45:
            continue
        mean_ap = float(ap[voiced_mask].mean())
        if mean_ap > 0.67:
            continue

        midi_v = 69.0 + 12.0 * np.log2(f0[voiced_mask] / 440.0)
        src_root_pc, src_scale = _detect_key_krumhansl(midi_v)

        # Dominant 3 pitch classes per half (bar_a / bar_b) so backing chords lock to the real sung melody
        mid_f = len(f0) // 2
        half_pcs: list[list[int]] = []
        for fa, fb in ((0, mid_f), (mid_f, len(f0))):
            sub_f0 = f0[fa:fb]
            sub_v = sub_f0[sub_f0 > 95.0]
            if len(sub_v) > 0:
                sub_m = np.round(69.0 + 12.0 * np.log2(sub_v / 440.0)).astype(int) % 12
                top3 = [pc for pc, _ in Counter(sub_m.tolist()).most_common(3)]
            else:
                top3 = [src_root_pc]
            half_pcs.append(top3)

        # Sample-accurate voiced RMS normalization
        hop_samp = int(round(0.010 * sr))
        sample_voiced = np.repeat(voiced_mask, hop_samp)[: len(trim)]
        if len(sample_voiced) < len(trim):
            sample_voiced = np.pad(sample_voiced, (0, len(trim) - len(sample_voiced)))
        v_samples = trim[sample_voiced]
        if len(v_samples) < int(0.5 * sr):
            continue
        voiced_rms = float(np.sqrt(np.mean(v_samples ** 2)))
        if voiced_rms < 0.015:
            continue

        norm_t = torch.from_numpy((trim / voiced_rms * 0.185).astype(np.float32)).clamp(-0.93, 0.93)
        norm_t = _match_hf_brightness(norm_t, sr=sr)

        med_midi = float(np.median(midi_v))
        p90_midi = float(np.percentile(midi_v, 90))
        climax_score = 0.65 * p90_midi + 12.0 * min(0.35, voiced_rms)

        phrases.append(
            {
                "pcm": (norm_t * 32767.0).to(torch.int16),
                "dur_sec": round(dur_sec, 3),
                "src_root_pc": src_root_pc,
                "src_scale": src_scale,
                "med_midi": round(med_midi, 2),
                "p90_midi": round(p90_midi, 2),
                "climax_score": round(climax_score, 3),
                "half_pcs": half_pcs,
                "zh_text": zh_text,
            }
        )

    # Tag vocal register roles across climax distribution
    phrases.sort(key=lambda c: c["climax_score"])
    n_tot = len(phrases)
    role_counts = {"Verse": 0, "PreChorus": 0, "Chorus": 0}
    for idx, ph in enumerate(phrases):
        frac = idx / float(max(1, n_tot - 1))
        if frac >= 0.65:
            ph["role"] = "Chorus"
        elif frac >= 0.35:
            ph["role"] = "PreChorus"
        else:
            ph["role"] = "Verse"
        role_counts[ph["role"]] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    torch.save({"sr": sr, "phrases": phrases}, tmp)
    tmp.replace(out_path)

    stats = {"total_phrases": n_tot, **role_counts}
    print(f"[phrase_bank] Saved {out_path} -> {json.dumps(stats)}", flush=True)
    return stats


if __name__ == "__main__":
    st = build_continuous_phrase_bank()
    assert st["total_phrases"] >= 150, f"Too few continuous phrases: {st}"
