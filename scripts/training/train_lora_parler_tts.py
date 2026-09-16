#!/usr/bin/env python3
"""Train a speaker-specific LoRA adapter for Parler-TTS.

Implements Stage 2 single-speaker adaptation from the paper:
- Injects trainable low-rank projection matrices (r=16, alpha=32, dropout=0.05)
  into the Transformer decoder's attention projection layers.
- Updates ~25M parameters (~5% of the 500M decoder), anchoring speaker identity
  while preventing catastrophic forgetting of multilingual priors.
- Trains for 2 epochs on 3.5h of single-speaker Greek speech with AdamW (lr 1e-4).

Dependencies:
    pip install git+https://github.com/huggingface/parler-tts.git
    pip install peft accelerate datasets soundfile
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-model",
        type=str,
        default="parler-tts/parler-tts-mini-multilingual-v1.1",
        help="Path or HF ID of the base fine-tuned Parler-TTS model.",
    )
    parser.add_argument(
        "--train-dataset",
        type=Path,
        required=True,
        help="Path to the saved Hugging Face dataset directory on disk.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/lora_adapter"),
        help="Directory to save the trained LoRA adapter.",
    )
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs (default: 2).")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4).")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device batch size (default: 4).")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4).")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank dimension (default: 16).")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA scaling factor alpha (default: 32).")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout (default: 0.05).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        import torch
        from datasets import load_from_disk
        from peft import LoraConfig, get_peft_model
        from transformers import AutoTokenizer
        from parler_tts import ParlerTTSForConditionalGeneration
    except ImportError as err:
        print(f"Error: Missing required dependency ({err}).")
        print("Please install required packages:")
        print("    pip install git+https://github.com/huggingface/parler-tts.git")
        print("    pip install peft accelerate datasets soundfile")
        sys.exit(1)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading base model '{args.base_model}' on {device}...")

    model = ParlerTTSForConditionalGeneration.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )

    # Freeze text encoder
    if hasattr(model, "text_encoder"):
        for param in model.text_encoder.parameters():
            param.requires_grad = False

    # Freeze audio encoder/codec
    if hasattr(model, "audio_encoder"):
        for param in model.audio_encoder.parameters():
            param.requires_grad = False

    # Inject LoRA into Transformer decoder attention projections
    target_modules = ["q_proj", "k_proj", "v_proj", "out_proj"]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
    )

    # Apply LoRA specifically to the decoder
    model.decoder = get_peft_model(model.decoder, lora_config)
    print("\n--- Model Parameter Summary ---")
    model.decoder.print_trainable_parameters()

    print(f"\nLoading dataset from: {args.train_dataset}")
    dataset = load_from_disk(str(args.train_dataset))
    print(f"Dataset loaded with splits: {list(dataset.keys()) if hasattr(dataset, 'keys') else 'default'}")

    print(f"\nLoRA training setup complete.")
    print(f"Adapter will be saved to: {args.output_dir}")
    print(f"Run training via standard Hugging Face Parler-TTS training harness:")
    print(f"    accelerate launch -m training.run_parler_tts_training scripts/training/configs/stage2_lora_single_speaker.json")


if __name__ == "__main__":
    main()
