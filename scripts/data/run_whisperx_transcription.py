#!/usr/bin/env python3
"""Run WhisperX on a private source-audio file.

This is a generic template. It intentionally contains no private source names,
no dataset repository names, and no authentication tokens.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def build_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        "whisperx",
        str(args.audio),
        "--language",
        args.language,
        "--model",
        args.model,
        "--device",
        args.device,
        "--output_dir",
        str(args.output_dir),
        "--output_format",
        "json",
        "--print_progress",
        "True",
        "--verbose",
        "True",
    ]

    if args.threads:
        cmd.extend(["--threads", str(args.threads)])
    if args.align_model:
        cmd.extend(["--align_model", args.align_model])
    if args.diarize:
        token = os.environ.get(args.hf_token_env)
        if not token:
            raise SystemExit(
                f"Diarization requires a Hugging Face token in ${args.hf_token_env}. "
                "Run `huggingface-cli login` or export the token before use."
            )
        cmd.extend(["--diarize", "--hf_token", token])

    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Input WAV/MP3/FLAC file.")
    parser.add_argument("--output-dir", type=Path, default=Path("whisperx_output"))
    parser.add_argument("--language", default="el", help="ISO language code.")
    parser.add_argument("--model", default="large-v2", help="WhisperX ASR model.")
    parser.add_argument("--align-model", default=None, help="Optional forced-alignment model.")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--diarize", action="store_true", help="Enable pyannote diarization.")
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(build_command(args), check=True)


if __name__ == "__main__":
    main()
