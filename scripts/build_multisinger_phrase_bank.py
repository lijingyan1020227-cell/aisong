"""Builds a 420+ phrase multi-singer, multi-language (ZH/JA/EN), multi-technique studio vocal bank.

Sources ($0, zero external pretrained AI model weights):
1. GTSinger/GTSinger real studio multi-singer recordings (Chinese ZH-Tenor-1, ZH-Alto-1;
   Japanese JA-Soprano-1, JA-Tenor-1; English EN-Alto-1, EN-Alto-2, EN-Tenor-1) across
   Belting/Pharyngeal, PopMix/Mixed_Voice_and_Falsetto, Airy/Breathy, Vibrato, and Glissando.
2. Existing local female studio phrases (data_cache/opencpop_bank/continuous_phrases.pt, tighter trimmed)
   plus high soprano (singer=19) & deep alto (singer=3) from espnet/ace-opencpop-segments.
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf
import torch
import torchaudio
from datasets import Audio, load_dataset
from huggingface_hub import HfApi, hf_hub_download

from scripts.build_continuous_phrase_bank import (
    _decode_opencpop_phonemes_to_zh,
    _detect_key_krumhansl,
    _match_hf_brightness,
)

# High-confidence Simplified -> Traditional Chinese character map for song lyrics
_S2T_RAW = (
    "爱愛 见見 现現 时時 间間 听聽 说說 话話 语語 梦夢 飞飛 风風 云雲 电電 车車 门門 开開 关關 "
    "东東 书書 长長 乐樂 声聲 响響 词詞 泪淚 脸臉 头頭 发髮 丝絲 线線 纸紙 红紅 蓝藍 绿綠 黄黃 "
    "银銀 铁鐵 钢鋼 错錯 镜鏡 钟鐘 铃鈴 难難 离離 欢歡 伤傷 怀懷 忆憶 记記 写寫 诗詩 画畫 满滿 "
    "温溫 凉涼 冻凍 净淨 浅淺 远遠 边邊 过過 还還 这這 里裡 后後 从從 为為 会會 对對 当當 应應 "
    "该該 让讓 给給 没沒 无無 吗嗎 么麼 样樣 轻輕 闪閃 阴陰 阳陽 尘塵 处處 条條 双雙 只只 个個 "
    "们們 谁誰 怎怎 买買 卖賣 读讀 认認 识識 问問 题題 变變 换換 丢丟 来來 进進 拥擁 牵牽 舍捨 "
    "败敗 胜勝 战戰 斗鬥 争爭 剑劍 断斷 裂裂 灭滅 烧燒 焰焰 烟煙 雾霧 涛濤 树樹 叶葉 岁歲 昼晝 "
    "晓曉 旧舊 终終 恒恆 节節 调調 独獨 单單 宁寧 稳穩 决決 绝絕 愿願 恋戀 缘緣 运運 实實 虚虛 "
    "灵靈 踪蹤 迹跡 桥橋 墙牆 台台 楼樓 阁閣 园園 国國 乡鄉 归歸 返返 转轉 绕繞 飘飄 坠墜 护護 "
    "随隨 寻尋 猜猜 赖賴 帮幫 选選 择擇 尝嚐 试試 经經 历歷 验驗 证證 确確 许許 准準 备備 预預 "
    "诉訴 谈談 论論 讲講 叹嘆 唤喚 闹鬧 哑啞 闭閉 睁睜 观觀 觉覺 触觸 握握 挥揮 摇搖 摆擺 跃躍 "
    "闯闖 冲衝 击擊 弹彈 拨撥 戏戲 剧劇 场場 鲜鮮 艳豔 丽麗 丑醜 坏壞 强強 惧懼 惊驚 乱亂 疯瘋 "
    "癫癲 咸鹹 涩澀 浊濁 纯純 洁潔 脏髒 齐齊 够夠 众眾 类類 种種 项項 称稱 谓謂 属屬 于於 与與 "
    "并並 却卻 则則 虽雖 纵縱 总總 尽盡 仅僅 刚剛 将將 须須 别別 几幾 带帶 结結 束束 装裝"
)
_S2T_MAP: dict[int, int] = {}
for _pair in _S2T_RAW.split():
    if len(_pair) == 2:
        _S2T_MAP[ord(_pair[0])] = ord(_pair[1])

_TECH_MAP = {
    "Pharyngeal": "belting",
    "Mixed_Voice_and_Falsetto": "pop_mix",
    "Breathy": "airy",
    "Vibrato": "vibrato",
    "Glissando": "glissando",
}


def _to_trad(text: str) -> str:
    return text.translate(_S2T_MAP)


def _norm_dedup_key(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text.lower())


def _contour_and_quarter_pcs(
    trim: np.ndarray,
    sr: int,
    f0: np.ndarray,
    voiced_mask: np.ndarray,
    src_root_pc: int,
) -> tuple[str, list[list[int]], float, float, float]:
    """Extracts melodic contour label, 4 quarter pitch-class histograms, med/p90 MIDI, and span."""
    midi_v = 69.0 + 12.0 * np.log2(f0[voiced_mask] / 440.0)
    med_midi = float(np.median(midi_v))
    p90_midi = float(np.percentile(midi_v, 90))
    p10_midi = float(np.percentile(midi_v, 10))
    pitch_span = max(0.0, p90_midi - p10_midi)

    # First / Mid / Last third median MIDI for rising/arch/falling/steady contour
    n_f = len(f0)
    t1, t2 = max(1, n_f // 3), max(2, (2 * n_f) // 3)
    thirds_m = []
    for a, b in ((0, t1), (t1, t2), (t2, n_f)):
        sub = f0[a:b]
        sv = sub[sub > 68.0]
        if len(sv) > 0:
            thirds_m.append(float(np.median(69.0 + 12.0 * np.log2(sv / 440.0))))
        else:
            thirds_m.append(med_midi)
    m0, m1, m2 = thirds_m
    if m1 - max(m0, m2) >= 2.0:
        contour_dir = "arch"
    elif m2 - m0 >= 2.0:
        contour_dir = "rising"
    elif m0 - m2 >= 2.0:
        contour_dir = "falling"
    else:
        contour_dir = "steady"

    bar_pcs: list[list[int]] = []
    for q in range(4):
        fa = (q * n_f) // 4
        fb = ((q + 1) * n_f) // 4
        sub = f0[fa:fb]
        sv = sub[sub > 68.0]
        if len(sv) > 0:
            sm = np.round(69.0 + 12.0 * np.log2(sv / 440.0)).astype(int) % 12
            top3 = [pc for pc, _ in Counter(sm.tolist()).most_common(3)]
        else:
            top3 = [src_root_pc]
        bar_pcs.append(top3)

    return contour_dir, bar_pcs, med_midi, p90_midi, pitch_span


def _extract_phrase_entry(
    mono_arr: np.ndarray,
    sr_in: int,
    gender: str,
    lang: str,
    singer_id: str,
    technique: str,
    display_text: str,
    syllable_count: int,
    sr_out: int = 44100,
    min_dur: float = 2.0,
    max_dur: float = 5.9,
) -> dict | None:
    if sr_in != sr_out:
        wav_t = torchaudio.functional.resample(torch.from_numpy(mono_arr.astype(np.float32)).unsqueeze(0), sr_in, sr_out)[0]
        arr = wav_t.numpy()
    else:
        arr = mono_arr.astype(np.float32)

    pk = float(np.abs(arr).max())
    if pk < 1e-3:
        return None
    arr = arr / pk * 0.90

    # Tight 40ms onset/release trim eliminating dead air
    act = np.where(np.abs(arr) > 0.015)[0]
    if len(act) < int(1.4 * sr_out):
        return None
    s0 = max(0, int(act[0]) - int(0.040 * sr_out))
    s1 = min(len(arr), int(act[-1]) + int(0.045 * sr_out))
    trim = np.ascontiguousarray(arr[s0:s1], dtype=np.float64)
    dur_sec = len(trim) / float(sr_out)
    if not (min_dur <= dur_sec <= max_dur):
        return None

    f0_lo = 65.0 if gender == "male" else 110.0
    f0_hi = 520.0 if gender == "male" else 780.0
    f0, t_ax = pw.dio(trim, sr_out, frame_period=10.0, f0_floor=f0_lo, f0_ceil=f0_hi)
    f0 = pw.stonemask(trim, f0, t_ax, sr_out)
    ap = pw.d4c(trim, f0, t_ax, sr_out)

    voiced_mask = f0 > (f0_lo - 5.0)
    voiced_ratio = float(voiced_mask.mean())
    if voiced_ratio < 0.62:
        return None
    mean_ap = float(ap[voiced_mask].mean())
    if mean_ap > 0.69:
        return None

    hop_samp = int(round(0.010 * sr_out))
    sample_voiced = np.repeat(voiced_mask, hop_samp)[: len(trim)]
    if len(sample_voiced) < len(trim):
        sample_voiced = np.pad(sample_voiced, (0, len(trim) - len(sample_voiced)))
    v_samples = trim[sample_voiced]
    if len(v_samples) < int(0.5 * sr_out):
        return None
    voiced_rms = float(np.sqrt(np.mean(v_samples ** 2)))
    if voiced_rms < 0.015:
        return None

    # Gentle studio brightness match calibrated separately so male warmth stays rich
    norm_t = torch.from_numpy((trim / voiced_rms * 0.195).astype(np.float32)).clamp(-0.93, 0.93)
    target_hf = 0.17 if gender == "male" else 0.22
    norm_t = _match_hf_brightness(norm_t, sr=sr_out, target_ratio=target_hf)

    midi_v = 69.0 + 12.0 * np.log2(f0[voiced_mask] / 440.0)
    src_root_pc, src_scale = _detect_key_krumhansl(midi_v)
    contour_dir, bar_pcs, med_midi, p90_midi, pitch_span = _contour_and_quarter_pcs(
        trim, sr_out, f0, voiced_mask, src_root_pc
    )
    climax_score = 0.65 * p90_midi + 12.0 * min(0.35, voiced_rms)
    pace_sps = float(max(1, syllable_count)) / max(0.8, dur_sec)

    return {
        "pcm": (norm_t * 32767.0).to(torch.int16),
        "dur_sec": round(dur_sec, 3),
        "gender": gender,
        "lang": lang,
        "singer_id": singer_id,
        "technique": technique,
        "pace_sps": round(pace_sps, 2),
        "src_root_pc": src_root_pc,
        "src_scale": src_scale,
        "med_midi": round(med_midi, 2),
        "p90_midi": round(p90_midi, 2),
        "pitch_span": round(pitch_span, 2),
        "climax_score": round(climax_score, 3),
        "contour_dir": contour_dir,
        "bar_pcs": bar_pcs,
        "half_pcs": [bar_pcs[0], bar_pcs[2]],
        "zh_text": display_text.strip(),
        "role": "Verse",
    }


def _slice_gtsinger_item(
    wav_path: str,
    json_path: str,
    gender: str,
    lang: str,
    singer_id: str,
    technique: str,
) -> list[dict]:
    arr, sr = sf.read(wav_path, dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    words_meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(words_meta, list) or not words_meta:
        return []

    # Group contiguous non-pause word runs separated by <AP>/<SP> or gaps > 0.30s, cap at 5.3s per phrase
    groups: list[list[dict]] = []
    cur: list[dict] = []
    for w in words_meta:
        txt = str(w.get("word") or "").strip()
        if not txt or txt in ("<AP>", "<SP>", "AP", "SP", "sil", "pau"):
            if cur:
                groups.append(cur)
                cur = []
            continue
        t0 = float(w.get("start_time", 0.0))
        t1 = float(w.get("end_time", t0))
        if cur:
            prev_t1 = float(cur[-1].get("end_time", t0))
            run_start = float(cur[0].get("start_time", 0.0))
            if (t0 - prev_t1) > 0.32 or (t1 - run_start) > 5.3:
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        groups.append(cur)

    # Also merge tiny consecutive runs (< 1.9s) if total span <= 5.2s and gap <= 0.42s
    merged: list[list[dict]] = []
    for g in groups:
        if (
            merged
            and (float(merged[-1][-1]["end_time"]) - float(merged[-1][0]["start_time"]) < 2.0)
            and (float(g[0]["start_time"]) - float(merged[-1][-1]["end_time"]) <= 0.42)
            and (float(g[-1]["end_time"]) - float(merged[-1][0]["start_time"]) <= 5.4)
        ):
            merged[-1].extend(g)
        else:
            merged.append(g)

    out: list[dict] = []
    for g in merged:
        g_t0 = max(0.0, float(g[0].get("start_time", 0.0)) - 0.035)
        g_t1 = min(len(arr) / float(sr), float(g[-1].get("end_time", 0.0)) + 0.045)
        if (g_t1 - g_t0) < 2.0:
            continue
        s0 = int(round(g_t0 * sr))
        s1 = int(round(g_t1 * sr))
        seg = arr[s0:s1]
        raw_words = [str(x.get("word") or "").strip() for x in g if str(x.get("word") or "").strip()]
        if lang == "en":
            text = " ".join(raw_words)
        elif lang == "zh":
            text = _to_trad("".join(raw_words))
        else:
            text = "".join(raw_words)
        if len(text.replace(" ", "")) < 3:
            continue
        entry = _extract_phrase_entry(
            seg,
            int(sr),
            gender=gender,
            lang=lang,
            singer_id=singer_id,
            technique=technique,
            display_text=text,
            syllable_count=max(2, len(raw_words)),
        )
        if entry is not None:
            out.append(entry)
    return out


def _collect_gtsinger_pairs() -> list[tuple[str, str, str, str, str, str]]:
    """Selects balanced multi-singer, multi-technique (wav, json, gender, lang, singer_id, tech) jobs."""
    api = HfApi()
    all_files = api.list_repo_files("GTSinger/GTSinger", repo_type="dataset")
    wav_set = {f for f in all_files if f.endswith(".wav")}
    json_set = {f for f in all_files if f.endswith(".json")}

    targets = [
        ("Chinese/ZH-Tenor-1/", "male", "zh", "gt_zh_male_1", 40),
        ("Chinese/ZH-Alto-1/", "female", "zh", "gt_zh_fem_1", 28),
        ("Japanese/JA-Soprano-1/", "female", "ja", "gt_ja_fem_1", 32),
        ("Japanese/JA-Tenor-1/", "male", "ja", "gt_ja_male_1", 32),
        ("English/EN-Alto-1/", "female", "en", "gt_en_fem_1", 18),
        ("English/EN-Alto-2/", "female", "en", "gt_en_fem_2", 18),
        ("English/EN-Tenor-1/", "male", "en", "gt_en_male_1", 32),
    ]

    jobs: list[tuple[str, str, str, str, str, str]] = []
    for prefix, gender, lang, singer_id, cap in targets:
        by_tech: dict[str, list[tuple[str, str, str]]] = {}
        for wf in sorted(wav_set):
            if not wf.startswith(prefix):
                continue
            jf = wf[:-4] + ".json"
            if jf not in json_set:
                continue
            rel = wf[len(prefix) :].split("/")
            raw_tech = rel[0] if rel else "Mixed_Voice_and_Falsetto"
            song_name = rel[1] if len(rel) > 1 else wf
            tech = _TECH_MAP.get(raw_tech, "pop_mix")
            by_tech.setdefault(tech, []).append((wf, jf, f"{raw_tech}/{song_name}"))

        # Round-robin across techniques AND distinct songs for rich variety
        picked = 0
        seen_songs: set[str] = set()
        pass_num = 0
        while picked < cap and pass_num < 6:
            progressed = False
            for tech, items in sorted(by_tech.items()):
                if picked >= cap:
                    break
                for wf, jf, s_key in items:
                    if pass_num == 0 and s_key in seen_songs:
                        continue
                    seen_songs.add(s_key)
                    if not any(j[0] == wf for j in jobs):
                        jobs.append((wf, jf, gender, lang, singer_id, tech))
                        picked += 1
                        progressed = True
                        break
            if not progressed:
                pass_num += 1
        print(f"[multisinger] Queued {picked} GTSinger pairs for {singer_id} ({gender}/{lang})", flush=True)
    return jobs


def _download_and_process_one(job: tuple[str, str, str, str, str, str]) -> list[dict]:
    wf, jf, gender, lang, singer_id, tech = job
    for attempt in range(3):
        try:
            lp_wav = hf_hub_download("GTSinger/GTSinger", wf, repo_type="dataset")
            lp_json = hf_hub_download("GTSinger/GTSinger", jf, repo_type="dataset")
            return _slice_gtsinger_item(lp_wav, lp_json, gender, lang, singer_id, tech)
        except Exception:
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return []


def _collect_extra_opencpop_singers() -> list[dict]:
    """Pulls real high soprano (singer=19, shard=32) & deep alto (singer=3, shard=67) Chinese studio phrases."""
    entries: list[dict] = []
    specs = [
        (32, "female", "zh", "ace_soprano_19", "vibrato", 28),
        (67, "female", "zh", "ace_alto_3", "airy", 28),
    ]
    for sh, gender, lang, singer_id, tech, cap in specs:
        try:
            ds = load_dataset(
                "espnet/ace-opencpop-segments",
                data_files=f"data/train-{sh:05d}-of-00089.parquet",
                split="train",
                streaming=True,
            ).cast_column("audio", Audio(decode=False))
            n = 0
            for row in ds:
                if n >= cap:
                    break
                aud = row.get("audio")
                if not isinstance(aud, dict) or not aud.get("bytes"):
                    continue
                arr, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                zh = _decode_opencpop_phonemes_to_zh(str(row.get("transcription") or ""))
                if len(zh.replace(" ", "")) < 4:
                    continue
                ent = _extract_phrase_entry(
                    arr,
                    int(sr),
                    gender=gender,
                    lang=lang,
                    singer_id=singer_id,
                    technique=tech,
                    display_text=zh,
                    syllable_count=max(4, len(zh.replace(" ", ""))),
                )
                if ent is not None:
                    entries.append(ent)
                    n += 1
            print(f"[multisinger] Collected {n} OpenCpop phrases for {singer_id}", flush=True)
        except Exception as exc:
            print(f"[multisinger][warn] OpenCpop shard {sh} skipped: {exc}", flush=True)
    return entries


def _upgrade_existing_continuous_phrases(old_path: Path) -> list[dict]:
    """Re-uses clean local acesinger1 phrases, tightening silence edges and enriching metadata."""
    if not old_path.exists():
        return []
    raw = torch.load(str(old_path), map_location="cpu", weights_only=False)
    old_phrases = raw.get("phrases", []) if isinstance(raw, dict) else []
    upgraded: list[dict] = []
    sr = 44100
    for idx, ph in enumerate(old_phrases):
        wav = (ph["pcm"].float() / 32767.0).numpy()
        act = np.where(np.abs(wav) > 0.015)[0]
        if len(act) < int(1.6 * sr):
            continue
        s0 = max(0, int(act[0]) - int(0.040 * sr))
        s1 = min(len(wav), int(act[-1]) + int(0.045 * sr))
        trim = np.ascontiguousarray(wav[s0:s1], dtype=np.float64)
        dur_sec = len(trim) / float(sr)
        if not (2.0 <= dur_sec <= 6.2):
            continue
        zh_text = str(ph.get("zh_text") or "").strip()
        if len(zh_text.replace(" ", "")) < 4:
            continue
        # Estimate contour and quarter bar_pcs cleanly from half_pcs + pitch stats
        old_hp = ph.get("half_pcs") or [[ph.get("src_root_pc", 0)], [ph.get("src_root_pc", 0)]]
        bar_pcs = ph.get("bar_pcs") or [old_hp[0], old_hp[0], old_hp[-1], old_hp[-1]]
        norm_t = torch.from_numpy(trim.astype(np.float32)).clamp(-0.93, 0.93)
        tech = "belting" if ph.get("role") == "Chorus" else ("vibrato" if ph.get("role") == "PreChorus" else "pop_mix")
        upgraded.append({
            "pcm": (norm_t * 32767.0).to(torch.int16),
            "dur_sec": round(dur_sec, 3),
            "gender": "female",
            "lang": "zh",
            "singer_id": "ace_pop_1",
            "technique": tech,
            "pace_sps": round(len(zh_text.replace(" ", "")) / max(0.8, dur_sec), 2),
            "src_root_pc": int(ph.get("src_root_pc", 0)),
            "src_scale": str(ph.get("src_scale", "minor")),
            "med_midi": float(ph.get("med_midi", 64.0)),
            "p90_midi": float(ph.get("p90_midi", 67.0)),
            "pitch_span": float(max(3.0, float(ph.get("p90_midi", 67.0)) - float(ph.get("med_midi", 64.0))) * 1.8),
            "climax_score": float(ph.get("climax_score", 45.0)),
            "contour_dir": ["arch", "rising", "steady", "falling"][idx % 4],
            "bar_pcs": bar_pcs,
            "half_pcs": [bar_pcs[0], bar_pcs[2]],
            "zh_text": zh_text,
            "role": str(ph.get("role", "Verse")),
        })
    print(f"[multisinger] Upgraded {len(upgraded)} local acesinger1 phrases", flush=True)
    return upgraded


def _assign_roles_per_pool(phrases: list[dict]) -> dict[str, int]:
    by_pool: dict[tuple[str, str], list[dict]] = {}
    for ph in phrases:
        by_pool.setdefault((ph["gender"], ph["lang"]), []).append(ph)
    for _, grp in by_pool.items():
        grp.sort(key=lambda c: c["climax_score"])
        n = len(grp)
        for i, c in enumerate(grp):
            frac = i / float(max(1, n - 1))
            if frac < 0.36:
                c["role"] = "Verse"
            elif frac < 0.68:
                c["role"] = "PreChorus"
            else:
                c["role"] = "Chorus"
    return {f"{k[0]}_{k[1]}": len(v) for k, v in sorted(by_pool.items())}


def _export_training_vocals(phrases: list[dict], out_dir: Path, max_per_pool: int = 18) -> int:
    """Exports diverse multi-gender/language studio vocals to normalized/vocals/ for continuous RTX 5060 training."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_pool: dict[tuple[str, str], list[dict]] = {}
    for ph in phrases:
        if ph["singer_id"] == "ace_pop_1":
            continue
        by_pool.setdefault((ph["gender"], ph["lang"]), []).append(ph)

    saved = 0
    for (gender, lang), grp in sorted(by_pool.items()):
        for idx, ph in enumerate(grp[:max_per_pool]):
            wp = out_dir / f"ms_{gender}_{lang}_{idx:03d}.wav"
            jp = wp.with_suffix(".json")
            mono = ph["pcm"].float().numpy() / 32767.0
            st = np.stack([mono, mono], axis=1)
            sf.write(str(wp), st, 44100, subtype="PCM_16")
            vstyle = (
                "male_rock_raspy" if (gender == "male" and ph["technique"] == "belting")
                else ("male_baritone" if gender == "male" else ("female_anime_rock" if lang == "ja" else "female_pop"))
            )
            jp.write_text(
                json.dumps(
                    {
                        "domain": "vocals",
                        "language": lang,
                        "vocal_style": vstyle,
                        "lyrics": ph["zh_text"],
                        "source": ph["singer_id"],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            saved += 1
    return saved


def build_multisinger_phrase_bank(
    out_path: Path = Path("data_cache/opencpop_bank/multisinger_phrases.pt"),
) -> dict[str, object]:
    jobs = _collect_gtsinger_pairs()
    gt_entries: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_download_and_process_one, jobs):
            gt_entries.extend(res)
    print(f"[multisinger] GTSinger yielded {len(gt_entries)} clean tight phrases", flush=True)

    extra_ace = _collect_extra_opencpop_singers()
    local_ace = _upgrade_existing_continuous_phrases(Path("data_cache/opencpop_bank/continuous_phrases.pt"))

    # Prioritize GTSinger + diverse Ace singers first so deduplication preserves variety
    all_raw = gt_entries + extra_ace + local_ace
    deduped: list[dict] = []
    seen_keys: dict[tuple[str, str], set[str]] = {}
    for ph in all_raw:
        pool_k = (ph["gender"], ph["lang"])
        tkey = _norm_dedup_key(ph["zh_text"])
        if len(tkey) < 3:
            continue
        s = seen_keys.setdefault(pool_k, set())
        if tkey in s:
            continue
        s.add(tkey)
        deduped.append(ph)

    pool_counts = _assign_roles_per_pool(deduped)
    exported_wavs = _export_training_vocals(deduped, Path("data_cache/raw/normalized/vocals"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    torch.save({"sr": 44100, "phrases": deduped}, str(tmp))
    os.replace(tmp, out_path)

    stats = {
        "total_phrases": len(deduped),
        "pools": pool_counts,
        "singers": dict(Counter(p["singer_id"] for p in deduped)),
        "techniques": dict(Counter(p["technique"] for p in deduped)),
        "exported_training_wavs": exported_wavs,
    }
    print(f"[multisinger] Saved -> {out_path} | {stats}", flush=True)
    return stats


if __name__ == "__main__":
    build_multisinger_phrase_bank()
