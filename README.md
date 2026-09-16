# Greek Stable TTS: Deterministic Prompting for Speaker-Stable Low-Resource Greek TTS

[![Paper](https://img.shields.io/badge/arXiv-2609.10022-b31b1b.svg)](https://arxiv.org/abs/2609.10022)
[![Conference](https://img.shields.io/badge/Interspeech-2026-blue.svg)](https://interspeech2026.org/)
[![Project Page](https://img.shields.io/badge/Web-Project%20Page%20%26%20Demos-informational.svg)](https://gsyllas.github.io/greek-stable-tts/)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space%20Demo-yellow.svg)](https://huggingface.co/spaces/gsyllas/greek-stable-tts)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Official repository accompanying the paper:  
**Deterministic Prompting for Speaker-Stable Low-Resource Greek TTS**  
*Interspeech 2026*

**Authors:** [Georgios Syllas](mailto:georgios.syllas@athenarc.gr)¹ · [Efthymios Georgiou](mailto:efthymios.georgiou@unibe.ch)²* · [Kosmas Kritsis](mailto:kosmas.kritsis@athenarc.gr)¹ · [Alexandros Potamianos](mailto:potam@central.ntua.gr)³  
¹ *Institute for Language and Speech Processing, Athena R.C., Greece*  
² *Department of Digital Medicine, University of Bern, Switzerland*  
³ *School of Electrical and Computer Engineering, National Technical University of Athens, Greece*  
*\*Work performed while at ILSP, Athena Research Center.*

---

## 📌 Overview

State-of-the-art neural text-to-speech (TTS) models achieve human-like naturalness in high-resource scenarios with abundant clean single-speaker data, but severely degrade when training data are scarce or heterogeneous. Modern Greek exemplifies this low-resource challenge, lacking large, curated public single-speaker speech corpora.

In this work, we present:
1. **Data Curation Pipeline**: A reusable semi-automated recipe combining WhisperX forced alignment, duration/quality filtering, and transcript correction to convert heterogeneous public recordings (Common Voice, CSS10) and audiobooks into high-quality TTS data.
2. **Deterministic Prompt Conditioning**: We identify a critical failure mode where stochastic, LLM-generated style descriptions cause severe *speaker identity drift* across utterances. Replacing them with **deterministic acoustic attribute prompts** (discretized into fixed quantile bins) eliminates conditioning variance and stabilizes speech synthesis.
3. **Speaker-Specific LoRA Adaptation**: A lightweight Low-Rank Adaptation (LoRA) stage trained on only **3.5 hours** of single-speaker data (~25M trainable parameters, ~5% of the 500M Parler-TTS decoder). This anchors speaker identity without catastrophic forgetting, lowering Word Error Rate (WER) to **10.7%** (only 2.9 pp from the human ASR floor) and matching near-human voice consistency (**MOS-C 4.24 vs. 4.30**).

---

## 🎧 Audio Samples & Demos

- **Interactive Hugging Face Space**: [gsyllas/greek-stable-tts](https://huggingface.co/spaces/gsyllas/greek-stable-tts)
- **Project Page & Listening Demonstrations**: [gsyllas.github.io/greek-stable-tts](https://gsyllas.github.io/greek-stable-tts/)

---

## 🤖 Model Checkpoints (Hugging Face)

The model checkpoints and LoRA adapters will be released on the Hugging Face Hub:

| Model | Base Architecture | Training Setup | Link / Status |
|---|---|---|---|
| **Parler-TTS Greek Multi-Speaker (Deterministic)** | `parler-tts-mini-multilingual-v1.1` (880M) | Full decoder fine-tuning (50 epochs) on ~23 h Greek speech with deterministic prompts | *To be released (Hugging Face)* |
| **Parler-TTS Greek Multi-Speaker (LLM)** | `parler-tts-mini-multilingual-v1.1` (880M) | Full decoder fine-tuning (50 epochs) on ~23 h Greek speech with LLM-generated prompts | *To be released (Hugging Face)* |
| **Parler-TTS Greek LoRA Single-Speaker (Deterministic) — [Best Model]** | Parler-TTS Greek Multi-Speaker | Single-speaker LoRA ($r=16, \alpha=32$, ~25M params) on 3.5 h Audiobook-1 with deterministic prompts | *To be released (Hugging Face)* |
| **Parler-TTS Greek LoRA Single-Speaker (LLM)** | Parler-TTS Greek Multi-Speaker | Single-speaker LoRA ($r=16, \alpha=32$, ~25M params) on 3.5 h Audiobook-1 with LLM prompts | *To be released (Hugging Face)* |

### Example Inference Snippet (Coming Soon)

```python
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer
import soundfile as sf

device = "cuda:0" if torch.cuda.is_available() else "cpu"

# 1. Load fine-tuned Parler-TTS checkpoint
model_id = "gsyllas/parler-tts-greek-det"  # To be released
model = ParlerTTSForConditionalGeneration.from_pretrained(model_id).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 2. (Optional) Load single-speaker LoRA adapter
# from peft import PeftModel
# lora_id = "gsyllas/parler-tts-greek-lora-det"  # To be released
# model = PeftModel.from_pretrained(model, lora_id)

# 3. Define transcript and canonical deterministic prompt
prompt = "Ο ήλιος δύει πίσω από τα βουνά, βάφοντας τον ουρανό κόκκινο."
description = "male, slightly low pitch, moderate speed, very clear, very close-sounding"

input_ids = tokenizer(description, return_tensors="pt").input_ids.to(device)
prompt_input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

generation = model.generate(input_ids=input_ids, prompt_input_ids=prompt_input_ids)
audio_arr = generation.cpu().numpy().squeeze()
sf.write("output.wav", audio_arr, model.config.sampling_rate)
```

---

## 📊 Summary of Experimental Results

### Objective Metrics (Table 3 in Paper)
Evaluated on 50 held-out Common Voice utterances (WER/CER via WhisperX v3) and 20 held-out single-speaker audiobook utterances (MCD and SIM-S via ECAPA-TDNN):

| System | Setup | WER ↓ (%) | CER ↓ (%) | MCD ↓ | SIM-S ↑ |
|---|---|:---:|:---:|:---:|:---:|
| *Ground Truth (Human Speech)* | Reference | 7.8% | 2.3% | – | – |
| Parler-TTS (LLM prompts) | Multi-Speaker (MS) | 15.2% | 6.2% | – | – |
| Parler-TTS (Deterministic prompts) | Multi-Speaker (MS) | 18.8% | 8.0% | – | – |
| LLM prompts + LoRA | Single-Speaker (SS) | 21.1% | 7.6% | **8.37** | 0.60 |
| **Deterministic prompts + LoRA** | **Single-Speaker (SS)** | **10.7%** | **3.7%** | 8.98 | **0.61** |

> **Key Takeaway**: Prompt choice interacts strongly with adaptation. While LLM prompts yield lower WER prior to LoRA, deterministic prompts exhibit tremendous synergy with LoRA speaker adaptation, slashing WER from 21.1% to **10.7%** (a 10.4 pp absolute improvement).

### Subjective Listening Study (Table 4 in Paper)
Evaluated by 29 native Greek speakers (Likert 1–5 scale; mean ± std):

| System | Setup | Naturalness (MOS-N) | Intelligibility (MOS-I) | Consistency (MOS-C) |
|---|---|:---:|:---:|:---:|
| *Ground Truth (Human Speech)* | Reference | 3.47 ± 1.26 | 4.36 ± 0.94 | 4.30 ± 0.79 |
| Parler-TTS (Deterministic prompts) | Multi-Speaker (MS) | **3.76 ± 1.14** | **4.11 ± 1.07** | – |
| Parler-TTS (LLM prompts) | Multi-Speaker (MS) | 3.49 ± 1.18 | 3.83 ± 1.29 | – |
| LLM prompts + LoRA | Single-Speaker (SS) | 3.60 ± 1.24 | 3.92 ± 1.27 | 3.56 ± 1.19 |
| **Deterministic prompts + LoRA** | **Single-Speaker (SS)** | 3.68 ± 0.90 | 4.00 ± 1.09 | **4.24 ± 0.78** |

---

## 🗂 Repository Structure

```text
├── README.md                      # Project overview, results, citation, model status
├── requirements.txt               # Dependencies for data preparation & evaluation
├── docs/                          # Static demo site (HTML/JS) and audio samples
│   ├── index.html                 # Interactive web player for sample comparison
│   └── samples/                   # Rendered audio clips across model configurations
├── examples/toy/                  # Mock fixture data for zero-dependency template testing
│   ├── whisperx.json              # Mock WhisperX alignment output
│   ├── attributes.csv             # Mock acoustic attributes
│   └── corrections.txt            # Mock transcript corrections
└── scripts/
    ├── data/                      # Data curation & preparation pipeline
    │   ├── README.md              # Detailed step-by-step data preparation guide
    │   ├── run_whisperx_transcription.py # WhisperX transcription & alignment wrapper
    │   ├── prepare_segment_manifest.py   # Duration filtering & boundary midpointing
    │   ├── slice_audio_segments.py       # Audio slicing to utterance WAVs
    │   ├── apply_text_corrections.py     # Manual transcript verification & correction
    │   ├── extract_acoustic_features.py  # dataspeech-based acoustic attribute extraction
    │   ├── make_deterministic_prompts.py # Quantile binning & prompt generation
    │   └── build_hf_dataset.py           # Hugging Face Audio Dataset export
    ├── training/                  # Model fine-tuning & LoRA adaptation recipes
    │   ├── README.md              # Guide for Parler-TTS Stage 1 & Stage 2 LoRA training
    │   ├── train_lora_parler_tts.py      # Speaker-specific LoRA training script
    │   └── configs/               # Hyperparameter configurations (Stage 1 FT & Stage 2 LoRA)
    ├── inference/                 # Inference & speech synthesis
    │   └── generate.py            # Standalone generation script with deterministic prompting
    └── evaluation/                # Objective evaluation helpers
        ├── README.md              # Detailed evaluation documentation & setups
        ├── evaluate_intelligibility.py    # WER and CER calculation (Whisper V3 & wav2vec2)
        ├── evaluate_mcd.py                # Mel-Cepstral Distortion (MCD)
        └── evaluate_speaker_similarity.py # ECAPA-TDNN speaker cosine similarity
```

---

## 🚀 Quickstart: Data Preparation Walkthrough

You can test the entire data preparation pipeline in 1 minute using standard library Python and our included toy examples:

```bash
# 1. Convert WhisperX JSON to duration-filtered segment manifest
python3 scripts/data/prepare_segment_manifest.py \
  examples/toy/whisperx.json work/toy/segments.json \
  --min-duration 1.5 --max-duration 10.0 --no-midpoints

# 2. Apply manual transcription corrections
python3 scripts/data/apply_text_corrections.py \
  examples/toy/attributes.csv examples/toy/corrections.txt \
  work/toy/metadata.corrected.csv

# 3. Generate deterministic prompt descriptions from acoustic attributes
python3 scripts/data/make_deterministic_prompts.py \
  work/toy/metadata.corrected.csv work/toy/metadata.with_prompts.csv
```

See [`scripts/data/README.md`](scripts/data/README.md) for full documentation on running with your own recordings.

---

## ⚖️ Data Policy & Privacy Notice

In accordance with institutional guidelines and licensing constraints:
- **Private source recordings** (audiobooks) and derived audio datasets are **not redistributed**.
- Publicly available corpora used in the paper include **Mozilla Common Voice (el)** and **CSS10 (Greek)**.
- This repository provides **clean, reusable pipeline templates and schemas** allowing researchers with access to their own audiobooks or long-form recordings to reproduce the curation and adaptation process.

---

## 📖 Citation

If you find this work, code, or models useful in your research, please cite our paper:

```bibtex
@misc{syllas2026deterministic,
  title={Deterministic Prompting for Speaker-Stable Low-Resource Greek TTS},
  author={Georgios Syllas and Efthymios Georgiou and Kosmas Kritsis and Alexandros Potamianos},
  year={2026},
  eprint={2609.10022},
  archivePrefix={arXiv},
  primaryClass={cs.SD},
  doi={10.48550/arXiv.2609.10022},
  url={https://arxiv.org/abs/2609.10022},
  note={Interspeech 2026}
}
```

---

## 🛡 Responsible AI & Ethical Considerations

High-quality single-speaker TTS architectures carry inherent misuse risks, including voice impersonation and non-consensual synthetic speech generation. All models and artifacts developed in this work are intended strictly for research purposes. We strongly encourage practitioners to pair such technologies with synthetic-speech watermarking, speaker-consent verification protocols, and ethical review.

---

## 🏛 Acknowledgments & Funding

This work received partial funding from:
- The **European High-Performance Computing Joint Undertaking (EuroHPC JU)** under Grant Agreement No. 101234269 for the **Pharos AI Factory** project.
- The **Greek Ministry of Digital Governance and Artificial Intelligence**.
- Supercomputing access awarded on **LEONARDO**, hosted by **CINECA (Italy)** and the LEONARDO consortium through EuroHPC Development Access (Project No. `EUHPC-D29-081`).

---

## 📬 Contact

For questions regarding experiment details, models, or data curation recipes, please contact **Georgios Syllas** at [`georgios.syllas@athenarc.gr`](mailto:georgios.syllas@athenarc.gr).
