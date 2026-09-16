# Evaluation helpers

These scripts provide objective-metric helpers for speech evaluation:
- `evaluate_intelligibility.py`: Computes Word Error Rate (WER) and Character Error Rate (CER) using Whisper V3 (e.g. `openai/whisper-large-v3`, matching the paper's ASR protocol) or wav2vec2 models.
- `evaluate_mcd.py`: Computes Mel-Cepstral Distortion (MCD) between matched reference and synthesized utterances.
- `evaluate_speaker_similarity.py`: Computes speaker embedding cosine similarity (SIM-S) using ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`).

## Scope relative to the paper

- `evaluate_intelligibility.py` defaults to `openai/whisper-large-v3` with normalized Greek text (lowercased, punctuation removed), matching the evaluation setup described in Section 4.1 of the paper. You can also pass `--model-id jonatasgrosman/wav2vec2-large-xlsr-53-greek` or any other Hugging Face ASR model.
- Audio folders on the demo site are illustrative. The repository does not establish a complete mapping from them to the paper's held-out splits/checkpoints.
- Private evaluation references and original MOS responses are not supplied as a complete reproduction dataset. These scripts do not calculate MOS or its significance tests.

## Expected working directory

Prepare your own matched audio and reference text, for example:

```text
work/evaluation/
  metadata.csv
  samples/
    baseline/                 reference WAVs
    lora_specific_speaker/    matched generated WAVs
    speaker_specific/         matched generated WAVs
```

Use the same filename for the same utterance across folders. These are the MCD/SIM helpers' default folder labels, not a verified mapping to the paper's systems. Edit `MODEL_1_NAME`, `MODEL_2_NAME`, and `BASELINE_DIR_NAME` when appropriate.

For WER/CER, `metadata.csv` requires `filename,ground_truth_text`. Each subdirectory of `samples/` is evaluated as a separate system. Missing text entries or invalid audio can be skipped, so inspect warnings and the number of scored utterances.

## Inputs, outputs, and dependencies

| Script | Inputs/configuration | Output files | Imported external packages |
|---|---|---|---|
| `evaluate_intelligibility.py` | `samples/`, `metadata.csv`; ASR model constant | `evaluation_results_final.csv`, `evaluation_summary_final.png` | pandas, torch, transformers, jiwer, matplotlib, seaborn, tqdm, librosa |
| `evaluate_mcd.py` | Three configured audio folders; matched filenames | `mcd_evaluation_results.csv` | pandas, librosa, pymcd, tqdm |
| `evaluate_speaker_similarity.py` | Three configured folders; ECAPA model constant | `similarity_evaluation_results.csv` | pandas, speechbrain, torch, torchaudio, tqdm |

No pinned evaluation environment is included. Install a mutually compatible environment for the helper you need and record the versions, model identifier/revision, configuration, reference set, and aggregation method with your results. ASR and speaker-model loading may download models on first use.

After preparing the directory and dependencies, run from the repository root:

```bash
cd work/evaluation
python3 ../../scripts/evaluation/evaluate_intelligibility.py
python3 ../../scripts/evaluation/evaluate_mcd.py
python3 ../../scripts/evaluation/evaluate_speaker_similarity.py
```

These commands are independent; run only the metric you need. In headless environments, use an appropriate noninteractive Matplotlib backend for the intelligibility helper, which calls `plt.show()`.

## Interpretation details

The intelligibility helper lowercases reference/hypothesis text, removes its configured punctuation characters, and loads audio at 16 kHz. Its CSV `wer` and `cer` fields are proportions: 0.107 corresponds to 10.7%. The summary uses a mean of per-utterance scores.

The MCD helper calls `Calculate_MCD(MCD_mode='dtw_sl')` with file paths. Although it defines `TARGET_SAMPLE_RATE = 22050`, that variable is not applied to these calls; actual resampling is handled by the installed library. Do not infer its effective sample rate solely from that constant. Lower MCD is better.

The similarity helper uses `speechbrain/spkrec-ecapa-voxceleb`. Higher cosine similarity indicates greater embedding similarity; it is distinct from subjective same-system voice consistency (MOS-C). A baseline-to-itself check is included for context, not as a generated-speech score.

Exact paper reproduction requires reconciling these helpers with the experiment records. Changing a model name alone is not sufficient to establish that equivalence.
