#!/usr/bin/env python3
"""Evaluate intelligibility (WER and CER) for synthesized TTS audio.

Supports Whisper V3 (e.g. openai/whisper-large-v3, as used in the paper)
and wav2vec2 models (e.g. jonatasgrosman/wav2vec2-large-xlsr-53-greek).
Text is normalized (lowercased, punctuation stripped) before computing WER/CER.
"""

from __future__ import annotations

import argparse
import os
import re
import string
import sys
from pathlib import Path

# Greek punctuation marks in addition to standard ASCII punctuation
PUNCTUATION_TO_REMOVE = string.punctuation + ";·«»“”‘’—–…"
TRANSLATOR = str.maketrans("", "", PUNCTUATION_TO_REMOVE)


def normalize_text(text: str) -> str:
    """Normalize text by lowercasing, stripping punctuation, and collapsing whitespace."""
    cleaned = text.lower().translate(TRANSLATOR)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=Path("samples"),
        help="Path to the directory containing model subdirectories with audio WAVs.",
    )
    parser.add_argument(
        "--metadata-file",
        type=Path,
        default=Path("metadata.csv"),
        help="Path to metadata CSV mapping 'filename' to 'ground_truth_text'.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="openai/whisper-large-v3",
        help="Hugging Face model ID for ASR (default: openai/whisper-large-v3). "
             "Can also use jonatasgrosman/wav2vec2-large-xlsr-53-greek.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="greek",
        help="Language code or name for Whisper transcription (default: greek).",
    )
    parser.add_argument(
        "--target-sample-rate",
        type=int,
        default=16000,
        help="Sample rate required by the ASR model (default: 16000 Hz).",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=Path("evaluation_results_final.csv"),
        help="Path to output CSV file for detailed per-utterance results.",
    )
    parser.add_argument(
        "--chart-file",
        type=Path,
        default=Path("evaluation_summary_final.png"),
        help="Path to output PNG chart summarizing error rates per model.",
    )
    parser.add_argument(
        "--no-chart",
        action="store_true",
        help="Skip generating the summary visualization chart.",
    )
    return parser.parse_args()


def setup_asr_pipeline(model_id: str, language: str):
    """Initializes and returns the Hugging Face ASR pipeline."""
    import torch
    from transformers import pipeline

    print(f"Loading ASR model: {model_id}...")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using compute device: {device}")

    is_whisper = "whisper" in model_id.lower()
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    kwargs = {
        "task": "automatic-speech-recognition",
        "model": model_id,
        "device": device,
        "torch_dtype": torch_dtype,
    }

    asr_pipe = pipeline(**kwargs)
    print("ASR model pipeline initialized successfully.")
    return asr_pipe, is_whisper


def evaluate_models(args: argparse.Namespace):
    """Main evaluation loop over model subdirectories."""
    import jiwer
    import librosa
    import pandas as pd
    from tqdm import tqdm

    if not args.samples_dir.is_dir():
        print(f"\nFATAL ERROR: The samples directory '{args.samples_dir}' was not found.")
        sys.exit(1)

    if not args.metadata_file.is_file():
        print(f"\nFATAL ERROR: The metadata file '{args.metadata_file}' was not found.")
        sys.exit(1)

    print(f"Loading ground-truth references from '{args.metadata_file}'...")
    metadata_df = pd.read_csv(args.metadata_file)
    if "ground_truth_text" in metadata_df.columns:
        text_col = "ground_truth_text"
    elif "text" in metadata_df.columns:
        text_col = "text"
    else:
        raise ValueError(f"Metadata file must have 'ground_truth_text' or 'text' column. Found: {list(metadata_df.columns)}")

    ground_truth_map = pd.Series(metadata_df[text_col].values, index=metadata_df.filename).to_dict()
    print(f"[✓] Loaded {len(ground_truth_map)} reference text entries.")

    model_folders = sorted([d for d in args.samples_dir.iterdir() if d.is_dir()])
    if not model_folders:
        print(f"WARNING: No model subdirectories found inside '{args.samples_dir}'.")
        return None

    evaluation_tasks = []
    for model_dir in model_folders:
        for audio_path in sorted(model_dir.glob("*.wav")):
            evaluation_tasks.append((model_dir.name, audio_path.name, audio_path))

    if not evaluation_tasks:
        print("WARNING: No '.wav' files found inside model subdirectories.")
        return None

    print(f"\nFound {len(model_folders)} models: {', '.join(d.name for d in model_folders)}")
    print(f"Total audio files to evaluate: {len(evaluation_tasks)}")

    asr_pipe, is_whisper = setup_asr_pipeline(args.model_id, args.language)
    generate_kwargs = {"language": args.language, "task": "transcribe"} if is_whisper else {}

    results_list = []
    for model_name, filename, audio_path in tqdm(evaluation_tasks, desc="Transcribing & Scoring"):
        if filename not in ground_truth_map:
            tqdm.write(f"--> WARNING: Skipping '{filename}' ({model_name}): not found in {args.metadata_file}.")
            continue

        try:
            audio_array, _ = librosa.load(str(audio_path), sr=args.target_sample_rate)
        except Exception as exc:
            tqdm.write(f"--> ERROR loading {audio_path}: {exc}. Skipping.")
            continue

        try:
            if is_whisper:
                transcription_result = asr_pipe(audio_array, generate_kwargs=generate_kwargs)
            else:
                transcription_result = asr_pipe(audio_array)
            transcribed_text_raw = transcription_result.get("text", "") or ""
        except Exception as exc:
            tqdm.write(f"--> ERROR during transcription of {audio_path}: {exc}. Skipping.")
            continue

        ground_truth_raw = str(ground_truth_map[filename])
        ground_truth_normalized = normalize_text(ground_truth_raw)
        transcribed_text_normalized = normalize_text(transcribed_text_raw)

        # Word Error Rate and Character Error Rate
        wer = jiwer.wer(ground_truth_normalized, transcribed_text_normalized)
        cer = jiwer.cer(ground_truth_normalized, transcribed_text_normalized)

        results_list.append({
            "model": model_name,
            "filename": filename,
            "ground_truth": ground_truth_raw,
            "ground_truth_normalized": ground_truth_normalized,
            "transcribed_text": transcribed_text_raw,
            "transcribed_text_normalized": transcribed_text_normalized,
            "wer": wer,
            "cer": cer,
        })

    if not results_list:
        print("\nEvaluation completed, but no valid scored utterances were produced.")
        return None

    results_df = pd.DataFrame(results_list)
    args.results_file.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(args.results_file, index=False)
    print(f"\nDetailed per-utterance results saved to: {args.results_file}")

    return results_df


def create_summary_chart(df, chart_path: Path):
    """Calculates average scores per model and saves a summary bar chart."""
    if df is None or df.empty:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    summary_df = df.groupby("model")[["wer", "cer"]].mean().reset_index()
    print("\n--- Summary Error Rates per System ---")
    print(summary_df.to_string(index=False, formatters={"wer": "{:.3%}".format, "cer": "{:.3%}".format}))

    plot_df = summary_df.melt(id_vars="model", var_name="metric", value_name="score")

    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    bar_plot = sns.barplot(x="model", y="score", hue="metric", data=plot_df, palette="viridis")

    for p in bar_plot.patches:
        height = p.get_height()
        if height > 0:
            bar_plot.annotate(
                f"{height:.3f}",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="center",
                xytext=(0, 7),
                textcoords="offset points",
                fontsize=9,
            )

    plt.title("TTS Model Intelligibility Comparison (Normalized Text, Lower is Better)", fontsize=14)
    plt.xlabel("Model Configuration", fontsize=11)
    plt.ylabel("Error Rate (WER / CER)", fontsize=11)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    chart_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(chart_path, dpi=200)
    print(f"Summary visualization saved to: {chart_path}")


def main():
    args = parse_args()
    results_df = evaluate_models(args)
    if results_df is not None and not args.no_chart:
        create_summary_chart(results_df, args.chart_file)


if __name__ == "__main__":
    main()