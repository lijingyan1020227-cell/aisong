"""Cross-platform Python one-line CLI (`omnisonic-song`)."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path


def _resolve_endpoint(cli_endpoint: str | None) -> str:
    if cli_endpoint:
        return cli_endpoint.rstrip("/")
    env_url = os.environ.get("OMNISONIC_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    url_file = Path(".omnisonic_url")
    if url_file.exists():
        return url_file.read_text(encoding="utf-8").strip().rstrip("/")
    raise SystemExit("Error: specify --endpoint https://<cloud-run-url> or set OMNISONIC_URL / .omnisonic_url")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a stereo song in one command via OmniSonic GCP API")
    parser.add_argument("prompt", help="Song description prompt (zh/en/ja/vocalise, instruments, SFX)")
    parser.add_argument("-o", "--output", default="song.wav")
    parser.add_argument("--lyrics", default=None)
    parser.add_argument("--lang", default=None)
    parser.add_argument("--vocal", default=None)
    parser.add_argument("--inst", default=None, help="Comma-separated instruments")
    parser.add_argument("--sfx", default=None, help="Comma-separated timed SFX e.g. 0:02:thunder,0:10:sword_unsheathe")
    parser.add_argument("--duration", type=float, default=45.0)
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--cfg", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--endpoint", default=None)
    args = parser.parse_args()

    endpoint = _resolve_endpoint(args.endpoint)
    payload: dict = {
        "prompt": args.prompt,
        "duration": args.duration,
        "steps": args.steps,
        "cfg_scale": args.cfg,
    }
    if args.lyrics:
        payload["lyrics"] = args.lyrics
    if args.lang:
        payload["language"] = args.lang
    if args.vocal:
        payload["vocal_style"] = args.vocal
    if args.inst:
        payload["instruments"] = [x.strip() for x in args.inst.split(",") if x.strip()]
    if args.sfx:
        payload["sfx"] = [x.strip() for x in args.sfx.split(",") if x.strip()]
    if args.bpm is not None:
        payload["bpm"] = args.bpm
    if args.seed is not None:
        payload["seed"] = args.seed

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint}/v1/generate",
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        Path(args.output).write_bytes(resp.read())
        print(f"Saved -> {args.output}")
        print(f"  Lang={resp.headers.get('X-OmniSonic-Parsed-Lang')} Vocal={resp.headers.get('X-OmniSonic-Parsed-Vocal')}")
        print(f"  Inst={resp.headers.get('X-OmniSonic-Parsed-Inst')} SFX={resp.headers.get('X-OmniSonic-Parsed-SFX')}")


if __name__ == "__main__":
    main()
