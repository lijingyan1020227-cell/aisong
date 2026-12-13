"""Unit tests for natural-language prompt parser and FastAPI /v1/generate RIFF WAV output."""

from __future__ import annotations

import io
import os
import wave

from fastapi.testclient import TestClient

from omnisonic.conditioners_utils.prompt_parser import parse_one_line_prompt


def test_parse_one_line_prompt_zh() -> None:
    spec = parse_one_line_prompt(
        "中日雙語燃系女聲搖滾，前奏雷雨和拔刀音效，電吉他配古箏與大提琴，副歌爆發",
        duration_sec=60.0,
    )
    assert spec.language == "mixed"
    assert spec.vocal_style != "none"
    assert {"electric_guitar", "guzheng", "cello"}.issubset(set(spec.instruments))
    sfx_names = {e.sfx_name for e in spec.sfx_events}
    assert "heavy_storm" in sfx_names
    assert "thunder" in sfx_names
    assert "sword_unsheathe" in sfx_names


def test_fastapi_generate_smoke(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OMNISONIC_CONFIG", "configs/tiny_ci.yaml")
    monkeypatch.setenv("OMNISONIC_CKPT_DIR", str(tmp_path / "empty_ckpt"))
    monkeypatch.setenv("ALLOW_UNTRAINED_SMOKE", "1")
    import omnisonic.serve.app as serve_app

    serve_app._ENGINE = None
    monkeypatch.setattr(serve_app, "_OUTPUTS_DIR", tmp_path / "outputs")
    client = TestClient(serve_app.app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["allow_untrained_smoke"] is True

    ui = client.get("/")
    assert ui.status_code == 200
    assert "OmniSonic" in ui.text

    wl = client.post("/v1/write_lyrics", json={"prompt": "燃系搖滾女聲"})
    assert wl.status_code == 200
    assert "[Chorus]" in wl.json()["lyrics"]

    sc = client.post(
        "/v1/studio/create",
        json={"ui_mode": "simple", "prompt": "空靈鋼琴大提琴", "duration": 8.0, "count": 2},
    )
    assert sc.status_code == 200
    tracks = sc.json()["tracks"]
    assert len(tracks) == 2
    assert len(tracks[0]["lyric_timeline"]) >= 1

    stem = client.get(f"/v1/stems/{tracks[0]['filename']}/instrumental")
    assert stem.status_code == 200
    assert stem.content[:4] == b"RIFF"

    resp = client.post(
        "/v1/generate",
        json={
            "prompt": "空靈吟唱搭配鋼琴與雨聲",
            "duration": 4.0,
            "steps": 2,
            "cfg_scale": 2.0,
            "seed": 123,
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/wav")
    assert resp.content[:4] == b"RIFF"
    assert resp.content[8:12] == b"WAVE"

    with wave.open(io.BytesIO(resp.content), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 44100
        assert wf.getnframes() > 44100 * 3
