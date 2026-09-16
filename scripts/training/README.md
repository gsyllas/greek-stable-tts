# Training and Adaptation Recipes

This directory provides training recipes and configurations based on upstream [Hugging Face Parler-TTS](https://github.com/huggingface/parler-tts).

The paper employs a two-stage training workflow:
1. **Stage 1: Multi-Speaker Greek Full Fine-Tuning**: Full fine-tuning of the 500M-parameter Transformer decoder on ~23 hours of Greek speech (Common Voice, CSS10, Audiobook-1) using deterministic style prompts.
2. **Stage 2: Speaker-Specific LoRA Adaptation**: Low-Rank Adaptation (LoRA) updating only ~25M parameters (~5% of the decoder) on 3.5 hours of verified single-speaker Greek speech.

---

## Architecture Overview

- **Base Model**: `parler-tts/parler-tts-mini-multilingual-v1.1` (880M total parameters)
- **Text Encoder**: `google/flan-t5-large` (frozen)
- **Audio Codec**: `parler-tts/dac_44khZ_8kbps` (frozen Descript DAC 44.1 kHz)
- **Decoder**: 500M-parameter autoregressive Transformer decoder predicting 9 RVQ codebook tokens with delay-pattern interleaving.

---

## Compute & Resource Summary (Table 2 in Paper)

| Setting | Stage 1 (Full Fine-Tuning) | Stage 2 (LoRA Adaptation) |
|---|---|---|
| **Target Data** | ~23 hours (Multi-speaker pool) | 3.5 hours (Audiobook-1 single male speaker) |
| **Trainable Parameters** | 500 M (100% of decoder) | ~25 M (~5% of decoder) |
| **LoRA Setup** | None | $r = 16, \alpha = 32$, dropout = 0.05 on attention projections |
| **Optimizer** | AdamW ($\beta_1=0.9, \beta_2=0.99$, weight decay 0.01) | AdamW ($\beta_1=0.9, \beta_2=0.99$, weight decay 0.01) |
| **Learning Rate** | $1 \times 10^{-4}$ (cosine schedule, 500 warmup steps) | $1 \times 10^{-4}$ (cosine schedule, 50 warmup steps) |
| **Batch Size** | 32 effective (per-device 8 $\times$ grad-accum 4) | 16 effective (per-device 4 $\times$ grad-accum 4) |
| **Precision** | `bfloat16` with SDPA attention | `bfloat16` with SDPA attention |
| **Epochs** | 50 | 2 |
| **Hardware** | 1x NVIDIA A100 (40 GB) | 1x NVIDIA T4 (16 GB) |
| **Wall Time** | ~20 hours | ~2 hours |

---

## Stage 1: Greek Multi-Speaker Fine-Tuning

Stage 1 adapts the multilingual phonetic priors to Greek while keeping the text encoder and audio codec frozen.

Using the [Parler-TTS training harness](https://github.com/huggingface/parler-tts):

```bash
accelerate launch \
  --num_processes=1 \
  --mixed_precision=bf16 \
  training/run_parler_tts_training.py \
  scripts/training/configs/stage1_full_ft_greek.json
```

---

## Stage 2: Speaker-Specific LoRA Adaptation

Stage 2 anchors a stable speaker identity without catastrophic forgetting:
- LoRA adapters are injected into all attention projection matrices (`q_proj`, `k_proj`, `v_proj`, `out_proj`).
- Trains for only 2 epochs on 3.5 hours of verified single-speaker audio with deterministic prompts.

Launch via the config:

```bash
accelerate launch \
  --num_processes=1 \
  --mixed_precision=bf16 \
  training/run_parler_tts_training.py \
  scripts/training/configs/stage2_lora_single_speaker.json
```

Or inspect/initialize the LoRA decoder adapter using:

```bash
python3 scripts/training/train_lora_parler_tts.py \
  --base-model runs/stage1_full_ft_greek \
  --train-dataset work/hf_dataset_single_speaker \
  --output-dir runs/stage2_lora_single_speaker \
  --epochs 2 \
  --lr 1e-4 \
  --lora-r 16 \
  --lora-alpha 32
```
