#!/usr/bin/env python3
"""Synthesize speech using Parler-TTS with deterministic prompting and optional LoRA.

Usage example:
    python3 scripts/inference/generate.py \
      --text "Ο ήλιος δύει πίσω από τα βουνά, βάφοντας τον ουρανό κόκκινο." \
      --prompt "male, slightly low pitch, moderate speed, very clear, very close-sounding" \
      --output output.wav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


CANONICAL_DETERMINISTIC_PROMPT = "male, slightly low pitch, moderate speed, very clear, very close-sounding"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text",
        type=str,
        default="Ο ήλιος δύει πίσω από τα βουνά, βάφοντας τον ουρανό κόκκινο.",
        help="Greek text transcript to synthesize.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=CANONICAL_DETERMINISTIC_PROMPT,
        help=f"Deterministic style prompt (default canonical: '{CANONICAL_DETERMINISTIC_PROMPT}').",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="parler-tts/parler-tts-mini-multilingual-v1.1",
        help="Hugging Face model ID or path to fine-tuned Parler-TTS model.",
    )
    parser.add_argument(
        "--lora-adapter",
        type=str,
        default=None,
        help="Optional path or Hugging Face ID for a single-speaker LoRA adapter.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output.wav"),
        help="Path to save output synthesized WAV audio (default: output.wav).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use ('cuda:0', 'cpu', or auto-detect if None).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        import soundfile as sf
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
    except ImportError as err:
        print(f"Error: Missing required dependency ({err}).")
        print("Please install the required packages:")
        print("    pip install git+https://github.com/huggingface/parler-tts.git")
        print("    pip install soundfile transformers torch")
        sys.exit(1)

    if args.device:
        device = args.device
    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print(f"Loading tokenizer from: {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    print(f"Loading Parler-TTS model from: {args.model_id}...")
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16 if "cuda" in device else torch.float32,
    ).to(device)

    if args.lora_adapter:
        try:
            from peft import PeftModel
            print(f"Loading LoRA adapter from: {args.lora_adapter}...")
            model = PeftModel.from_pretrained(model, args.lora_adapter)
        except ImportError:
            print("Error: 'peft' package is required to load a LoRA adapter.")
            print("    pip install peft")
            sys.exit(1)

    print(f"Input Text:   '{args.text}'")
    print(f"Style Prompt: '{args.prompt}'")

    input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
    prompt_input_ids = tokenizer(args.text, return_tensors="pt").input_ids.to(device)

    print("Synthesizing audio...")
    with torch.no_grad():
        generation = model.generate(
            input_ids=input_ids,
            prompt_input_ids=prompt_input_ids,
        )

    audio_arr = generation.cpu().numpy().squeeze()
    sampling_rate = model.config.sampling_rate

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), audio_arr, sampling_rate)
    print(f"[✓] Successfully generated audio: {args.output} ({sampling_rate} Hz)")


if __name__ == "__main__":
    main()
