#!/usr/bin/env python3
"""Apply manual transcription corrections to segment metadata.

Corrections can be either:
- a CSV/TSV file with `filename,text`, or
- a plain text file with one corrected line per metadata row.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_metadata(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_named_corrections(path: Path) -> dict[str, str] | None:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        if "filename" not in sample or "text" not in sample:
            return None
        return {row["filename"]: row["text"].strip() for row in csv.DictReader(handle, delimiter=delimiter)}


def write_metadata(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = list(rows[0].keys()) if rows else ["filename", "text"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata_csv", type=Path)
    parser.add_argument("corrections", type=Path)
    parser.add_argument("output_csv", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_metadata(args.metadata_csv)
    named = read_named_corrections(args.corrections)

    if named is None:
        corrected_texts = [line.strip() for line in args.corrections.read_text(encoding="utf-8").splitlines()]
        if len(corrected_texts) != len(rows):
            raise SystemExit("Line-by-line corrections must match metadata row count.")
        for row, corrected in zip(rows, corrected_texts, strict=True):
            row["text_original"] = row.get("text", "")
            row["text"] = corrected
    else:
        for row in rows:
            filename = row.get("filename", "")
            if filename in named:
                row["text_original"] = row.get("text", "")
                row["text"] = named[filename]

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_metadata(args.output_csv, rows)
    print(f"Wrote corrected metadata to {args.output_csv}")


if __name__ == "__main__":
    main()
