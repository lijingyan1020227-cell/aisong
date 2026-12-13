"""Zero-pretrained deterministic multilingual song title, style tags, and rhyming lyric writer."""

from __future__ import annotations

import hashlib
import random
import re

from omnisonic.conditioners_utils.prompt_parser import parse_one_line_prompt

_THEMES = {
    "battle_rock": {
        "titles": ["破曉之刃", "雷鳴斬夜", "紅蓮覺醒", "蒼穹逆刃", "風暴破陣"],
        "zh": [
            (
                "[Intro]\n風雷激盪 刀鋒出鞘\n\n"
                "[Verse 1]\n烏雲撕裂了寂靜的天際線\n雨水打濕掌心未曾冷卻的鐵\n鼓點撞擊胸口 像戰鼓在呼喚\n這一次不退縮 不向宿命低頭\n\n"
                "[PreChorus]\n聽見長風在耳邊呼嘯而過\n一道寒光劃破沉睡的夜色\n\n"
                "[Chorus]\n燃え上がれ 破曉之刃斬斷黑暗\n迎著狂風與暴雨 逆轉一切瞬間\n弦音與電火在雲端交會燃燒\n讓世界聽見我們不滅的心跳\n\n"
                "[Outro]\n雨歇雲散 餘音仍在山巔迴盪"
            ),
            (
                "[Intro]\n電火閃爍 暴雨傾盆\n\n"
                "[Verse 1]\n暗夜街道倒映著碎裂星光\n拔出長劍把所有猶豫全斬斷\n吉他嘶吼著穿過重重迷霧\n古箏與大提琴交織出最後的戰歌\n\n"
                "[PreChorus]\n倒數三秒 全力衝破這道封鎖\n\n"
                "[Chorus]\n疾走する光 在雷鳴之中徹底爆發\n不懼怕任何傷痕 照亮前方的路\n從零開始寫下屬於我們的傳說\n直到黎明升起 也不會停止歌唱\n\n"
                "[Outro]\n劍歸入鞘 星辰漸亮"
            ),
        ],
        "ja": [
            "[Intro]\n雷鳴が響く 刃を抜く瞬間\n\n[Verse 1]\n嵐の夜を駆け抜けていく\n胸の鼓動が止まらない\n\n[PreChorus]\n光と影が交差する今\n\n[Chorus]\n燃え上がれ 暁の刃で闇を裂け\n運命さえも超えていけ\n\n[Outro]\n静寂の中で 夢は続く"
        ],
        "en": [
            "[Intro]\nThunder rolls, steel awakens\n\n[Verse 1]\nStanding tall beneath the falling rain\nElectric fire running through my veins\n\n[PreChorus]\nHear the blade sing before the storm breaks\n\n[Chorus]\nRise through the lightning, shatter the night\nWe burn brighter than a thousand stars in flight\n\n[Outro]\nEchoes fade into the morning light"
        ],
    },
    "ancient_cn": {
        "titles": ["煙雨青石巷", "長安雪", "踏月聽箏", "江山如畫", "醉夢千年"],
        "zh": [
            (
                "[Intro]\n微風拂過竹林 風鈴輕響\n\n"
                "[Verse 1]\n青石巷口細雨落了整夜\n指尖撥動古箏 勾起舊時月色\n二胡拉長了思念的餘韻\n一盞燈火照亮誰的歸途\n\n"
                "[PreChorus]\n煙波浩渺 歲月如梭輕輕流轉\n\n"
                "[Chorus]\n踏月而行 聽一曲高山流水長\n任憑世事變幻 心仍守著那道光\n鼓聲起 萬里江山盡在指掌\n寫下千年不老的詩行\n\n"
                "[Outro]\n雨停風止 古箏餘韻猶長"
            ),
        ],
    },
    "ocean_ethereal": {
        "titles": ["深海星潮", "汐語吟", "潮汐彼端", "銀月海灣"],
        "zh": [
            (
                "[Intro]\n<vocalise:mm> 海浪拍打礁石 風鈴清脆\n\n"
                "[Verse 1]\n<vocalise:ah> 銀色月光灑在深藍海面\n潮水輕輕推開記憶的邊界\n\n"
                "[PreChorus]\n<vocalise:ee> 聽見遠方鯨群的呼喚\n\n"
                "[Chorus]\n<vocalise:oh> <vibrato> 化作海風飛過無盡彼岸\n鋼琴與大提琴在星海裡迴旋\n\n"
                "[Outro]\n<vocalise:ah> 潮聲漸遠 夜色溫柔"
            ),
        ],
    },
    "cyber_edm": {
        "titles": ["霓虹殘響 2099", "脈衝覺醒", "零號頻率", "超新星信號"],
        "zh": [
            (
                "[Intro]\n警笛穿過雨夜 系統連線啟動\n\n"
                "[Verse 1]\n霓虹在濕滑柏油路上閃爍\n808 重低音震碎沉睡的脈搏\n\n"
                "[PreChorus]\n頻率拉升 準備進入超頻模式\n\n"
                "[Chorus]\n點亮整座賽博城市的夜空\n電波與節奏引爆全場共鳴\n\n"
                "[Outro]\n信號留存 直到下個黎明"
            ),
        ],
    },
    "night_ballad": {
        "titles": ["雨夜琴聲", "霓虹倒影", "微光咖啡館", "晚安城市"],
        "zh": [
            (
                "[Intro]\n黑膠輕輕轉動 窗外細雨綿綿\n\n"
                "[Verse 1]\n鋼琴彈著城市微涼的夜色\n薩克斯風把孤單吹成溫柔的歌\n\n"
                "[PreChorus]\n舉杯敬這段不曾說出口的時光\n\n"
                "[Chorus]\n讓音樂停留在這一刻別走遠\n大提琴替我們記住所有的明天\n\n"
                "[Outro]\n夜深了 旋律還在耳邊"
            ),
        ],
    },
}


def generate_song_title_and_lyrics(
    prompt: str,
    language: str | None = None,
    instrumental: bool = False,
    seed: int | None = None,
) -> dict[str, str]:
    spec = parse_one_line_prompt(
        prompt or "流行搖滾音樂",
        explicit_lang="instrumental" if instrumental else language,
    )
    digest = int.from_bytes(hashlib.blake2b((prompt + str(seed or 0)).encode("utf-8"), digest_size=4).digest(), "little")
    rng = random.Random(digest)

    p = (prompt or "").lower()
    if any(k in p for k in ("古風", "中國風", "古箏", "二胡", "武俠", "國風")):
        theme_key = "ancient_cn"
    elif any(k in p for k in ("海浪", "空靈", "吟唱", "vocalise", "海洋", "史詩", "交響")):
        theme_key = "ocean_ethereal"
    elif any(k in p for k in ("電音", "賽博", "cyber", "edm", "808", "警笛", "雷射")):
        theme_key = "cyber_edm"
    elif any(k in p for k in ("爵士", "深夜", "抒情", "鋼琴", "薩克斯", "黑膠")):
        theme_key = "night_ballad"
    else:
        theme_key = "battle_rock"

    theme = _THEMES[theme_key]
    title = rng.choice(theme["titles"])
    inst_str = ", ".join(spec.instruments)
    sfx_str = ", ".join(e.sfx_name for e in spec.sfx_events)
    style_tags = f"{spec.language}, {spec.vocal_style}, {int(spec.bpm)}bpm, {inst_str}"
    if sfx_str:
        style_tags += f", sfx:{sfx_str}"

    if instrumental or spec.language == "instrumental":
        return {
            "title": f"{title} (純音樂版)",
            "style_tags": style_tags,
            "lyrics": "[Intro]\n(Instrumental Opening)\n\n[Verse]\n(Main Theme)\n\n[Chorus]\n(Full Ensemble Climax)\n\n[Outro]\n(Fade Out)",
            "language": "instrumental",
        }

    if spec.language == "vocalise" or theme_key == "ocean_ethereal":
        pool = _THEMES["ocean_ethereal"]["zh"]
    elif spec.language == "ja" and "ja" in theme:
        pool = theme["ja"]
    elif spec.language == "en" and "en" in theme:
        pool = theme["en"]
    else:
        pool = theme["zh"]

    lyrics = rng.choice(pool)
    return {
        "title": title,
        "style_tags": style_tags,
        "lyrics": lyrics,
        "language": spec.language,
    }
