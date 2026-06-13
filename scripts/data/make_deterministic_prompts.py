#!/usr/bin/env python3
"""Create deterministic prompt descriptions from acoustic attributes.

Input is a CSV with one row per utterance. The default column names are generic:
`filename`, `gender`, `speaking_rate`, `pitch_mean`, `snr`, and `c50`.
Missing optional columns are skipped.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

BIN_LABELS = ["very low", "low", "moderate", "high", "very high"]
ATTRIBUTE_LABELS = {
    "speaking_rate": "speed",
    "pitch_mean": "pitch",
    "snr": "clarity",
    "c50": "closeness",
}


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    weight = pos - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def bin_value(value: float, thresholds: list[float]) -> str:
    for index, threshold in enumerate(thresholds):
        if value <= threshold:
            return BIN_LABELS[index]
    return BIN_LABELS[-1]


def parse_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--prompt-column", default="description")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.input_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    thresholds: dict[str, list[float]] = {}
    for column in ATTRIBUTE_LABELS:
        values = [parsed for row in rows if (parsed := parse_float(row.get(column, ""))) is not None]
        if values:
            thresholds[column] = [percentile(values, q) for q in (0.2, 0.4, 0.6, 0.8)]

    for row in rows:
        parts = []
        gender = row.get("gender", "").strip()
        if gender:
            parts.append(gender)
        for column, label in ATTRIBUTE_LABELS.items():
            value = parse_float(row.get(column, ""))
            if value is None or column not in thresholds:
                continue
            parts.append(f"{bin_value(value, thresholds[column])} {label}")
        row[args.prompt_column] = ", ".join(parts)

    fieldnames = list(rows[0].keys()) if rows else [args.prompt_column]
    if args.prompt_column not in fieldnames:
        fieldnames.append(args.prompt_column)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote prompts to {args.output_csv}")


if __name__ == "__main__":
    main()
