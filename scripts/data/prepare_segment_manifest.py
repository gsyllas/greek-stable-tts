#!/usr/bin/env python3
"""Convert WhisperX JSON into a clean segmentation manifest.

The output manifest is intentionally source-agnostic. It contains stable segment
ids, time boundaries, and text, but no private corpus or source-title names.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def midpoint_segments(raw_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for index, segment in enumerate(raw_segments):
        start = float(segment["start"])
        end = float(segment["end"])

        if index > 0:
            previous_end = float(raw_segments[index - 1]["end"])
            start = max(0.0, previous_end + (start - previous_end) / 2.0)
        if index + 1 < len(raw_segments):
            next_start = float(raw_segments[index + 1]["start"])
            end = end + (next_start - end) / 2.0

        output.append(
            {
                "id": f"segment_{index:06d}",
                "start": round(start, 3),
                "end": round(end, 3),
                "text": normalize_text(str(segment.get("text", ""))),
            }
        )
    return output


def filter_segments(
    segments: list[dict[str, Any]], min_duration: float, max_duration: float
) -> list[dict[str, Any]]:
    kept = []
    for segment in segments:
        duration = float(segment["end"]) - float(segment["start"])
        if duration < min_duration or duration > max_duration:
            continue
        if not segment["text"]:
            continue
        kept.append(segment)
    return kept


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("whisperx_json", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--min-duration", type=float, default=1.5)
    parser.add_argument("--max-duration", type=float, default=10.0)
    parser.add_argument(
        "--no-midpoints",
        action="store_true",
        help="Use WhisperX boundaries directly instead of midpoint boundaries.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = json.loads(args.whisperx_json.read_text(encoding="utf-8"))
    raw_segments = data.get("segments", [])
    segments = [
        {
            "id": f"segment_{i:06d}",
            "start": round(float(s["start"]), 3),
            "end": round(float(s["end"]), 3),
            "text": normalize_text(str(s.get("text", ""))),
        }
        for i, s in enumerate(raw_segments)
    ] if args.no_midpoints else midpoint_segments(raw_segments)
    segments = filter_segments(segments, args.min_duration, args.max_duration)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps({"segments": segments}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {len(segments)} segments to {args.output_json}")


if __name__ == "__main__":
    main()
