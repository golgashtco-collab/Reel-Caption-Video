#!/usr/bin/env python3
"""Translate the Persian transcripts to English, offline, with a MarianMT model.

Model: PontifexMaximus/opus-mt-iir-en-finetuned-fa-to-en (Hugging Face, Apache-2.0,
runs on CPU). Free, no API key.
Input:  out/<shortcode>.json  (written by transcribe.py)
Output: out-en/<shortcode>.{json,md,ass} with the same segment timings.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
DEST = ROOT / "out-en"
EN_DIR = ROOT / "en"
MODEL = "PontifexMaximus/opus-mt-iir-en-finetuned-fa-to-en"


def spread(lines: list[str], duration: float, speech_end: float) -> list[dict]:
    """Lay lines out over the video by length, keeping each one inside the timeline."""
    weights = [len(line) + 12 for line in lines]
    total = sum(weights)
    span = max(duration, speech_end)
    out = []
    clock = 0.0
    for line, weight in zip(lines, weights):
        share = span * weight / total
        out.append({"start": round(clock, 2), "end": round(clock + share, 2), "text": line})
        clock += share
    return out


def main() -> int:
    transcripts = sorted(OUT.glob("*.json"))
    if not transcripts:
        print("nothing in out/ — run scripts/transcribe.py first", file=sys.stderr)
        return 1

    sys.path.insert(0, str(ROOT / "scripts"))
    from transcribe import write_ass  # noqa: PLC0415 - reuse the ASS writer

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)
    model.eval()

    def translate(texts: list[str]) -> list[str]:
        batch = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            generated = model.generate(**batch, max_new_tokens=256, num_beams=4)
        return [t.strip() for t in tokenizer.batch_decode(generated, skip_special_tokens=True)]

    DEST.mkdir(exist_ok=True)

    for path in transcripts:
        record = json.loads(path.read_text(encoding="utf-8"))
        segments = record["segments"]
        if not segments:
            continue

        code = record["shortcode"]
        script = EN_DIR / f"{code}.txt"

        if script.exists():
            # A hand-written translation wins: optional "TITLE: ..." header, then the
            # English lines in order. Segment counts move a little between runs (VAD),
            # so the lines are laid out over the same timeline by their length.
            raw = [line.strip() for line in script.read_text(encoding="utf-8").splitlines() if line.strip()]
            title = raw.pop(0)[len("TITLE:"):].strip() if raw and raw[0].upper().startswith("TITLE:") else ""
            lines = raw
        else:
            lines = []

        if lines:
            translated = spread(lines, record["duration"], segments[-1]["end"])
        else:
            lines = translate([s["text"] for s in segments])
            title = translate([record["title"]])[0] if record.get("title") else ""
            translated = [
                {"start": seg["start"], "end": seg["end"], "text": text}
                for seg, text in zip(segments, lines)
            ]

        new = {**record, "title": title, "language": "en", "segments": translated}
        (DEST / f"{code}.json").write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
        body = "\n\n".join(s["text"] for s in translated)
        (DEST / f"{code}.md").write_text(f"# {code} (English)\n\n{record['url']}\n\n{body}\n", encoding="utf-8")
        write_ass(DEST / f"{code}.ass", title, translated, record["duration"])
        print(f"translated {code}: {len(translated)} segments")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
