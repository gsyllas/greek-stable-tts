#!/usr/bin/env python3
"""Build a local Hugging Face audio dataset from private segment metadata.

No dataset is pushed unless `--push` and `--hub-repo-id` are provided. Use a
private repository for source-audio datasets unless you have redistribution
rights for every audio file.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from datasets import Audio, Dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata_csv", type=Path)
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("hf_dataset"))
    parser.add_argument("--hub-repo-id", default=None, help="Example: <org-or-user>/<private-repo>")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--public", action="store_true", help="Push as public. Default is private.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.metadata_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    records = []
    for row in rows:
        filename = row["filename"]
        audio_path = args.audio_dir / filename
        if not audio_path.exists():
            raise FileNotFoundError(audio_path)
        records.append(
            {
                "audio": str(audio_path),
                "text": row["text"],
                "filename": filename,
                "duration": float(row.get("duration", 0.0) or 0.0),
                "description": row.get("description", ""),
            }
        )

    dataset = Dataset.from_list(records).cast_column("audio", Audio())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(args.output_dir))
    print(f"Saved local dataset to {args.output_dir}")

    if args.push:
        if not args.hub_repo_id:
            raise SystemExit("--push requires --hub-repo-id")
        dataset.push_to_hub(args.hub_repo_id, private=not args.public)
        visibility = "public" if args.public else "private"
        print(f"Pushed {visibility} dataset to {args.hub_repo_id}")


if __name__ == "__main__":
    main()
