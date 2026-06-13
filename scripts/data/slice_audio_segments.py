#!/usr/bin/env python3
"""Slice a source-audio file using a generic segment manifest."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import soundfile as sf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Source WAV/FLAC file.")
    parser.add_argument("manifest", type=Path, help="JSON produced by prepare_segment_manifest.py.")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--prefix", default="segment")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = args.output_dir / "wavs"
    wav_dir.mkdir(exist_ok=True)

    audio, sample_rate = sf.read(args.audio)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    for index, segment in enumerate(manifest.get("segments", [])):
        start = float(segment["start"])
        end = float(segment["end"])
        if end <= start:
            continue

        start_sample = max(0, int(round(start * sample_rate)))
        end_sample = min(len(audio), int(round(end * sample_rate)))
        filename = f"{args.prefix}_{index:06d}.wav"
        sf.write(wav_dir / filename, audio[start_sample:end_sample], sample_rate)
        rows.append(
            {
                "filename": filename,
                "text": segment["text"],
                "start": f"{start:.3f}",
                "end": f"{end:.3f}",
                "duration": f"{end - start:.3f}",
            }
        )

    metadata_path = args.output_dir / "metadata.csv"
    with metadata_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "text", "start", "end", "duration"])
        writer.writeheader()
        writer.writerows(rows)

    jsonl_path = args.output_dir / "manifest.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} wavs to {wav_dir}")
    print(f"Wrote metadata to {metadata_path}")


if __name__ == "__main__":
    main()
