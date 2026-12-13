"""Zero-pretrained compositional multilingual song title, style tags, and rhyming lyric writer."""

from __future__ import annotations

import hashlib
import random

from omnisonic.conditioners_utils.prompt_parser import parse_one_line_prompt

_THEMES = {
    "east_west_battle_rock": {
        "titles": ["破曉蒼刃", "逆風弦斬", "雷鳴古箏破", "星夜紅蓮斬", "蒼穹電弦"],
        "zh": [
            (
                "[Intro]\n{weather_cue}\n\n"
                "[Verse 1]\n烏雲壓低夜的輪廓\n{inst_cue}響徹雨夜星火\n指尖撥動無盡脈搏\n逆風奔跑不曾退縮\n\n"
                "[PreChorus]\n聽見長風在耳邊呼嘯\n下一秒電光即將引爆\n\n"
                "[Chorus]\n燃え上がれ 破曉蒼刃斬斷長夜\n迎風暴雨 逆轉這整個世界\n東西弦火 交織熾熱的光線\n讓吶喊迴盪 無盡星海之間\n\n"
                "[Outro]\n電火漸息 餘韻猶在天邊"
            ),
            (
                "[Intro]\n{weather_cue}\n\n"
                "[Verse 1]\n碎裂星光照亮街頭\n緊握節奏不再回頭\n吉他穿透雲層枷鎖\n{inst_cue}齊鳴最後的歌\n\n"
                "[PreChorus]\n倒數三秒 衝破這道封鎖\n心中火焰 已經徹底燒透\n\n"
                "[Chorus]\n疾走する光 在雷鳴中燃燒\n不懼怕傷痕 照亮前方軌道\n從零寫下 屬於我們的喧囂\n直到黎明 歌聲絕不停止狂飆\n\n"
                "[Outro]\n狂風停歇 星辰亮在雲端"
            ),
        ],
        "ja": [
            "[Intro]\n{weather_cue}\n\n[Verse 1]\n嵐の夜 駆け抜けていく\n胸の鼓動が 今鳴り響く\n雨に濡れた 刃を掲げて\n暗い空を 今切り裂いていく\n\n[PreChorus]\n光と影 交差する瞬間\n呼吸を止めて 空を見上げる\n\n[Chorus]\n燃え上がれ 暁の刃で\n暗い闇を ただ切り裂け\nこの世界の 運命さえも\n遥かな空 越えていけ\n\n[Outro]\n静寂の中 夢は続く"
        ],
        "en": [
            "[Intro]\n{weather_cue}\n\n[Verse 1]\nRunning fast in the rain\nStrings ignite through the night\nHeartbeat racing in flames\nChasing down morning light\n\n[PreChorus]\nHear the rising thunder call\nWatch the silver lightning fall\n\n[Chorus]\nRise through fire, break the night\nBurn like stars in endless flight\nStrings collide across the sky\nHold the flame, we never die\n\n[Outro]\nEchoes fade into morning light"
        ],
    },
    "battle_rock": {
        "titles": ["破曉之刃", "雷鳴斬夜", "紅蓮覺醒", "蒼穹逆刃", "風暴破陣"],
        "zh": [
            (
                "[Intro]\n{weather_cue}\n\n"
                "[Verse 1]\n烏雲撕裂寂靜天邊\n雨水打濕滾燙指尖\n鼓點撞擊狂熱心間\n不向命運低頭半點\n\n"
                "[PreChorus]\n聽見長風在耳邊呼嘯\n一道寒光劃破這黑夜\n\n"
                "[Chorus]\n燃え上がれ 破曉之刃斬斷黑暗\n迎風暴雨 逆轉所有瞬間\n{inst_cue}飛舞在雲端之間\n讓世界聽見 不滅的心願\n\n"
                "[Outro]\n雨歇雲散 餘音山巔迴盪"
            ),
            (
                "[Intro]\n{weather_cue}\n\n"
                "[Verse 1]\n暗夜街道閃爍星光\n拔出長劍斬斷迷惘\n吉他穿過重重風浪\n重鼓敲響前行方向\n\n"
                "[PreChorus]\n倒數三秒 衝破這道封鎖\n心跳加速 準備迎接光亮\n\n"
                "[Chorus]\n疾走する光 在雷鳴中爆發\n不懼怕傷痕 照亮前方路呀\n從零寫下 屬於我們的傳說\n直到黎明 也不會停止歌唱\n\n"
                "[Outro]\n風止星亮 餘韻留在心上"
            ),
        ],
        "ja": [
            "[Intro]\n{weather_cue}\n\n[Verse 1]\n嵐の夜 駆け抜けていく\n胸の鼓動が 止まらないまま\n迷いさえも 風に預けて\n明日へと向かう 光を探す\n\n[PreChorus]\n光と影 交差する今\n錆びた鎖 断ち切る時\n\n[Chorus]\n燃え上がれ 暁の刃よ\n暗い闇を 引き裂いていけ\n運命さえ 今超えていく\nこの歌声が 届くまで\n\n[Outro]\n静寂の中 夢は続く"
        ],
        "en": [
            "[Intro]\n{weather_cue}\n\n[Verse 1]\nStanding tall beneath the rain\nFire burning in my veins\nGuitar crying through the dark\nLighting up a lonely spark\n\n[PreChorus]\nHear the blade before the storm\nFeel the rising thunder roar\n\n[Chorus]\nRise through lightning, break the night\nWe burn brighter in our flight\nEvery scar becomes a crown\nNothing left can hold us down\n\n[Outro]\nEchoes fade into the light"
        ],
    },
    "ancient_cn": {
        "titles": ["煙雨青石巷", "長安雪", "踏月聽箏", "江山如畫", "醉夢千年"],
        "zh": [
            (
                "[Intro]\n{weather_cue}\n\n"
                "[Verse 1]\n青石巷口細雨落整夜\n指尖輕撥勾起舊月色\n山川長風拉長思念線\n一盞燈火照亮歸途遠\n\n"
                "[PreChorus]\n煙波浩渺 歲月輕流轉\n\n"
                "[Chorus]\n踏月而行 聽高山流水長\n世事變幻 心守著那道光\n鼓聲再起 江山盡在指掌\n寫下千年 不老的詩行\n\n"
                "[Outro]\n雨停風止 {inst_cue}餘韻猶長"
            ),
        ],
    },
    "ocean_ethereal": {
        "titles": ["深海星潮", "汐語吟", "潮汐彼端", "銀月海灣"],
        "zh": [
            (
                "[Intro]\n{weather_cue}\n\n"
                "[Verse 1]\n銀色月光灑落深海面\n潮水輕推記憶的邊界\n\n"
                "[PreChorus]\n聽見遠方海風在呼喚\n\n"
                "[Chorus]\n化作海風飛過那彼岸\n{inst_cue}在星海裡迴旋\n\n"
                "[Outro]\n潮聲漸遠 夜色真溫柔"
            ),
        ],
    },
    "cyber_edm": {
        "titles": ["霓虹殘響 2099", "脈衝覺醒", "零號頻率", "超新星信號"],
        "zh": [
            (
                "[Intro]\n{weather_cue}\n\n"
                "[Verse 1]\n霓虹在濕滑街口閃爍\n重低音震碎沉睡脈搏\n\n"
                "[PreChorus]\n頻率拉升 準備進入超頻\n\n"
                "[Chorus]\n點亮賽博城市的夜空\n{inst_cue}引爆全場共鳴\n\n"
                "[Outro]\n信號留存 直到下個黎明"
            ),
        ],
    },
    "night_ballad": {
        "titles": ["雨夜琴聲", "霓虹倒影", "微光咖啡館", "晚安城市"],
        "zh": [
            (
                "[Intro]\n{weather_cue}\n\n"
                "[Verse 1]\n{inst_cue}彈著微涼的夜色\n晚風吹散孤單的歌聲\n\n"
                "[PreChorus]\n舉杯敬這沉默的時光\n\n"
                "[Chorus]\n讓音樂停在這一刻吧\n繁星替我們記住明天\n\n"
                "[Outro]\n夜已經深 旋律還在耳邊"
            ),
        ],
    },
}

_INST_ZH = {
    "electric_guitar": "電弦",
    "guzheng": "箏弦",
    "koto": "琴弦",
    "cello": "提琴",
    "piano": "鋼琴",
    "grand_piano": "琴音",
    "erhu": "胡音",
    "dizi": "笛聲",
    "violin": "琴聲",
    "synth_lead": "脈衝",
    "rock_drums": "戰鼓",
    "taiko": "太鼓",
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
    is_rock = any(k in p for k in ("搖滾", "燃系", "燃", "rock", "metal", "金屬", "anime", "動漫", "日系", "拔刀"))
    is_edm = any(k in p for k in ("電音", "賽博", "cyber", "edm", "808", "警笛", "雷射"))
    is_asian = any(k in p for k in ("古風", "中國風", "古箏", "二胡", "武俠", "國風", "竹笛", "琵琶"))
    is_ethereal = any(k in p for k in ("海浪", "空靈", "吟唱", "vocalise", "海洋", "史詩", "交響"))
    is_ballad = any(k in p for k in ("爵士", "深夜", "抒情", "鋼琴", "薩克斯", "黑膠", "治癒"))

    # Prioritize primary genre energy & East-West fusion before pure ancient_cn!
    if is_rock and is_asian:
        theme_key = "east_west_battle_rock"
    elif is_rock:
        theme_key = "battle_rock"
    elif is_edm:
        theme_key = "cyber_edm"
    elif is_asian and not is_ballad:
        theme_key = "ancient_cn"
    elif is_ethereal:
        theme_key = "ocean_ethereal"
    elif is_ballad:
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

    first_inst = next((i for i in spec.instruments if i in _INST_ZH), "piano")
    inst_cue = _INST_ZH.get(first_inst, "琴弦")
    if any(k in p for k in ("雷", "暴雨", "暴風雨")):
        weather_cue = "雷雨交加"
    elif any(k in p for k in ("海", "浪")):
        weather_cue = "海浪奔湧"
    elif any(k in p for k in ("刀", "劍")):
        weather_cue = "寒鋒出鞘"
    else:
        weather_cue = "星火點亮"

    lyrics_tpl = rng.choice(pool)
    lyrics = lyrics_tpl.format(inst_cue=inst_cue, weather_cue=weather_cue)
    return {
        "title": title,
        "style_tags": style_tags,
        "lyrics": lyrics,
        "language": spec.language,
    }
