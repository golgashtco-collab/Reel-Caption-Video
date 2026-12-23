#!/usr/bin/env python3
"""Download Instagram reels with yt-dlp and transcribe them locally with faster-whisper.

Free: no API keys. Reads reels.txt, writes out/<shortcode>.{json,md,ass}.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
AUDIO = OUT / "audio"
MODEL = os.environ.get("WHISPER_MODEL", "small")
LANG = os.environ.get("WHISPER_LANG", "fa")

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,Noto Sans Arabic,58,&H00F2F2F2,&H000000FF,&H00101010,&H00000000,-1,0,0,0,100,100,0,0,1,3,2,8,70,70,150,1
Style: Cap,Noto Sans Arabic,74,&H00FFFFFF,&H000000FF,&H00141414,&H80000000,0,0,0,0,100,100,0,0,1,5,3,2,80,80,430,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    # ASS uses { } for overrides; strip them from source text.
    return text.replace("{", "(").replace("}", ")").replace("\n", " ")


def shortcode(url: str) -> str:
    parts = [p for p in url.split("?")[0].split("/") if p]
    return parts[-1] if parts else "reel"


def download(url: str, target: Path) -> dict:
    """Fetch audio only and return yt-dlp's info dict (JSON on stdout)."""
    cmd = [sys.executable, "-m", "yt_dlp"]
    if (ROOT / "cookies.txt").exists():
        cmd += ["--cookies", str(ROOT / "cookies.txt")]
    cmd += [
        "--no-playlist", "-f", "bestaudio/best",
        "--extract-audio", "--audio-format", "m4a",
        "-o", str(target.with_suffix(".%(ext)s")),
        "--print-json", "--no-simulate", "-q",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {res.stderr.strip()[:500]}")
    line = next((l for l in res.stdout.splitlines() if l.startswith("{")), None)
    return json.loads(line) if line else {}


def transcribe(audio: Path, model) -> list[dict]:
    segments, _info = model.transcribe(
        str(audio), language=LANG, vad_filter=True, beam_size=5,
        condition_on_previous_text=False,
    )
    out = []
    for seg in segments:
        text = clean(seg.text)
        if text:
            out.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": text})
    return out


def write_ass(path: Path, title: str, segments: list[dict], duration: float) -> None:
    lines = [ASS_HEADER]
    if title:
        lines.append(
            f"Dialogue: 0,{ass_time(0)},{ass_time(min(duration, 12))},Title,,0,0,0,,{clean(title)}\n"
        )
    for seg in segments:
        lines.append(
            f"Dialogue: 0,{ass_time(seg['start'])},{ass_time(seg['end'])},Cap,,0,0,0,,{seg['text']}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def main() -> int:
    OUT.mkdir(exist_ok=True)
    AUDIO.mkdir(exist_ok=True)

    urls = [
        line.strip() for line in (ROOT / "reels.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not urls:
        print("reels.txt is empty", file=sys.stderr)
        return 1

    from faster_whisper import WhisperModel  # imported late so --help style runs stay fast

    model = WhisperModel(MODEL, device="cpu", compute_type="int8")

    for url in urls:
        code = shortcode(url)
        print(f"== {code}")
        try:
            info = download(url, AUDIO / code)
        except Exception as exc:  # noqa: BLE001 - keep going with the other reels
            print(f"   download failed: {exc}", file=sys.stderr)
            continue

        audio = next(AUDIO.glob(f"{code}.*"), None)
        if audio is None:
            print("   no audio file produced", file=sys.stderr)
            continue

        segments = transcribe(audio, model)
        if not segments:
            print("   no speech detected", file=sys.stderr)
            continue

        duration = segments[-1]["end"]
        title = (info.get("description") or info.get("title") or "").split("\n")[0].strip()

        record = {
            "url": url,
            "shortcode": code,
            "title": title,
            "duration": duration,
            "segments": segments,
        }
        (OUT / f"{code}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

        body = "\n\n".join(s["text"] for s in segments)
        (OUT / f"{code}.md").write_text(f"# {code}\n\n{url}\n\n{body}\n", encoding="utf-8")

        write_ass(OUT / f"{code}.ass", title, segments, duration)
        print(f"   {len(segments)} segments, {duration:.0f}s")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
