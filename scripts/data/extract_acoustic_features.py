#!/usr/bin/env python3
"""Extract acoustic attributes from audio using Hugging Face dataspeech.

This script extracts scalar acoustic attributes used for deterministic prompt conditioning:
- pitch_mean (pitch in Hz via torch-penn)
- speaking_rate (phonemes/second)
- snr (Signal-to-Noise Ratio in dB via WADA-SNR)
- c50 (reverberation clarity index in dB)

Dependencies:
    pip install git+https://github.com/huggingface/dataspeech.git
    pip install penn pyroomacoustics

Reference:
    https://github.com/huggingface/dataspeech
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata_csv", type=Path, help="Input metadata CSV with 'filename' and 'text'.")
    parser.add_argument("audio_dir", type=Path, help="Directory containing utterance WAV files.")
    parser.add_argument("output_csv", type=Path, help="Output CSV with extracted acoustic attributes.")
    parser.add_argument("--gender", type=str, default="", help="Optional speaker gender ('male' or 'female').")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size for GPU feature extraction.")
    parser.add_argument("--cpu-workers", type=int, default=4, help="Number of CPU workers for speaking rate.")
    parser.add_argument("--penn-batch-size", type=int, default=2048, help="PENN pitch batch size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        import torch
        from datasets import Audio, Dataset
        from dataspeech import pitch_apply, rate_apply, snr_apply
    except ImportError as err:
        print(f"Error: Missing required package ({err}).")
        print("Please install dataspeech and its dependencies:")
        print("    pip install git+https://github.com/huggingface/dataspeech.git")
        print("    pip install penn pyroomacoustics")
        sys.exit(1)

    print(f"Reading input metadata from: {args.metadata_csv}")
    with args.metadata_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        print("Error: Input metadata CSV is empty.")
        sys.exit(1)

    records = []
    for row in rows:
        filename = row["filename"]
        audio_path = args.audio_dir / filename
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        records.append({
            "audio": str(audio_path),
            "filename": filename,
            "text": row.get("text", ""),
            "duration": float(row.get("duration", 0.0) or 0.0),
        })

    print(f"Loaded {len(records)} utterances. Building Dataset...")
    dataset = Dataset.from_list(records).cast_column("audio", Audio())

    device_count = torch.cuda.device_count()
    has_gpu = device_count > 0

    print("Step 1/3: Computing Pitch (using torch-penn)...")
    pitch_ds = dataset.cast_column("audio", Audio(sampling_rate=16000)).map(
        pitch_apply,
        batched=True,
        batch_size=args.batch_size,
        with_rank=has_gpu,
        num_proc=device_count if has_gpu else 1,
        remove_columns=["audio"],
        fn_kwargs={"audio_column_name": "audio", "penn_batch_size": args.penn_batch_size},
    )

    print("Step 2/3: Computing SNR and Reverberation (C50)...")
    snr_ds = dataset.map(
        snr_apply,
        batched=True,
        batch_size=args.batch_size,
        with_rank=has_gpu,
        num_proc=device_count if has_gpu else 1,
        remove_columns=["audio"],
        fn_kwargs={"audio_column_name": "audio"},
    )

    print("Step 3/3: Computing Speaking Rate...")
    rate_ds = dataset.map(
        rate_apply,
        with_rank=False,
        num_proc=args.cpu_workers,
        remove_columns=["audio"],
        fn_kwargs={"audio_column_name": "audio", "text_column_name": "text"},
    )

    print("Joining extracted attributes...")
    out_rows = []
    for idx, row in enumerate(rows):
        pitch_val = pitch_ds[idx].get("pitch")
        snr_val = snr_ds[idx].get("snr")
        c50_val = snr_ds[idx].get("c50")
        rate_val = rate_ds[idx].get("speaking_rate")

        entry = dict(row)
        if args.gender and "gender" not in entry:
            entry["gender"] = args.gender

        entry["pitch_mean"] = round(float(pitch_val), 2) if pitch_val is not None else ""
        entry["snr"] = round(float(snr_val), 2) if snr_val is not None else ""
        entry["c50"] = round(float(c50_val), 2) if c50_val is not None else ""
        entry["speaking_rate"] = round(float(rate_val), 2) if rate_val is not None else ""
        out_rows.append(entry)

    fieldnames = list(out_rows[0].keys())
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Extracted acoustic attributes written to: {args.output_csv}")


if __name__ == "__main__":
    main()
