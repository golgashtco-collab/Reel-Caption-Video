#!/usr/bin/env python3
"""Render one 1080x1920 caption video per transcript with ffmpeg.

Input:  out/<shortcode>.{json,ass}
Output: videos/<shortcode>.mp4
Persian text is burned in by libass (harfbuzz shaping), so it stays right-to-left.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
VIDEOS = ROOT / "videos"
FONTS = ROOT / "fonts"
BG = "0x0B0F14"
ACCENT = "0x2DD4BF"


def render(record: dict, ass: Path) -> Path:
    duration = max(2.0, float(record["duration"]) + 0.6)
    target = VIDEOS / f"{record['shortcode']}.mp4"

    ass_filter = f"ass={ass.name}:fontsdir={FONTS}" if FONTS.exists() else f"ass={ass.name}"
    vf = ",".join([
        "vignette=PI/6",
        ass_filter,
        # thin accent line under the title block
        f"drawbox=x=70:y=240:w=240:h=4:color={ACCENT}@0.9:t=fill",
    ])

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c={BG}:s=1080x1920:r=30:d={duration:.2f}",
        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
        "-t", f"{duration:.2f}",
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "96k", "-shortest",
        str(target),
    ]
    res = subprocess.run(cmd, cwd=OUT, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip()[:800])
    return target


def main() -> int:
    VIDEOS.mkdir(exist_ok=True)
    transcripts = sorted(OUT.glob("*.json"))
    if not transcripts:
        print("nothing in out/ — run scripts/transcribe.py first", file=sys.stderr)
        return 1

    failures = 0
    for path in transcripts:
        record = json.loads(path.read_text(encoding="utf-8"))
        ass = path.with_suffix(".ass")
        if not ass.exists():
            print(f"skip {path.stem}: no .ass", file=sys.stderr)
            failures += 1
            continue
        try:
            target = render(record, ass)
            print(f"rendered {target.relative_to(ROOT)}")
        except Exception as exc:  # noqa: BLE001
            print(f"render failed for {path.stem}: {exc}", file=sys.stderr)
            failures += 1

    return 1 if failures and failures == len(transcripts) else 0


if __name__ == "__main__":
    raise SystemExit(main())
