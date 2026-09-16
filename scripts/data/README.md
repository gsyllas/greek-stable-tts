# Data preparation: inputs, outputs, and missing steps

These are reusable templates. Private recordings, derived training datasets, source identities, and experiment-specific metadata are not included. Start with the [root README's standard-library walkthrough](../../README.md#five-minute-template-walkthrough) to check the interfaces without a GPU or audio files.

Run commands from the repository root. Replace example paths with local recordings you are authorized to use. Generated files go under `work/`; do not publish private content from that directory.

## Dependencies by step

| Step | Requirements |
|---|---|
| Manifest preparation, text corrections, prompt descriptions | Python 3.10+ standard library |
| Transcription wrapper | An installed, working `whisperx` executable and its model/audio dependencies; defaults to CUDA |
| Audio slicing | Python package `soundfile` and supported input audio |
| Dataset export | Python package `datasets`, with audio support appropriate to the installed version |

The repository has no pinned environment. The transcription wrapper delegates to your installed WhisperX version; verify it works separately with `whisperx --help`. The standard-library toy example is independently runnable. Optional diarization has separate model/authentication requirements; it is not needed for the basic walkthrough.

## 1. Transcribe and align a recording

```bash
python3 scripts/data/run_whisperx_transcription.py \
  /path/to/source.wav --output-dir work/whisperx \
  --language el --model large-v2 --device cuda
```

The wrapper invokes WhisperX and requests JSON output. Identify the generated JSON filename in `work/whisperx/` before the next command. `large-v2` is this wrapper's default, not a declaration of the paper's evaluation ASR setting. CPU compatibility and compute settings depend on the installed WhisperX environment.

## 2. Build a duration-filtered manifest

```bash
python3 scripts/data/prepare_segment_manifest.py \
  work/whisperx/source.json work/segments.json \
  --min-duration 1.5 --max-duration 10.0
```

Input JSON must have `segments`, each with `start`, `end`, and `text`. Output is `{"segments": [...]}` containing generated `id`, adjusted times, and normalized text. By default, the helper moves boundaries to adjacent-segment midpoints, then applies duration and empty-text filters. Use `--no-midpoints` to retain supplied boundaries.

This helper does **not** implement the paper's full confidence/SNR filtering pipeline. Check boundaries, transcription quality, and recording quality before treating the output as training data.

## 3. Slice utterances

```bash
python3 scripts/data/slice_audio_segments.py \
  /path/to/source.wav work/segments.json work/sliced
```

Outputs: `work/sliced/wavs/segment_000000.wav`, further numbered WAV files, `metadata.csv`, and `manifest.jsonl`. CSV columns are `filename,text,start,end,duration`. Inspect the manifest first: the slicer clamps sample indices to available audio but does not provide a complete boundary-quality audit. Use a unique `--prefix` when combining multiple sources to avoid filename collisions.

## 4. Verify transcripts and apply corrections

Create `work/corrections.txt` with exactly one corrected text line per metadata row, in the same order. Then run:

```bash
python3 scripts/data/apply_text_corrections.py \
  work/sliced/metadata.csv work/corrections.txt \
  work/sliced/metadata.corrected.csv
```

The output keeps `text_original` and replaces `text`. The script also accepts a CSV/TSV with `filename,text`, but the current implementation can produce inconsistent CSV columns when only a subset of rows is corrected. Prefer the complete line-by-line form above for this checkout. The script does not perform human verification itself.

## 5. Extract acoustic attributes and create deterministic descriptions

Acoustic attributes are extracted using Hugging Face [dataspeech](https://github.com/huggingface/dataspeech):
- `pitch_mean`: Mean F0 pitch via [torch-penn](https://github.com/interactiveaudiolab/penn)
- `speaking_rate`: Phoneme speech rate
- `snr`: Signal-to-Noise Ratio via WADA-SNR
- `c50`: Reverberation clarity index via pyroomacoustics

Run feature extraction directly on your sliced audio:

```bash
python3 scripts/data/extract_acoustic_features.py \
  work/sliced/metadata.corrected.csv \
  work/sliced/wavs \
  work/attributes.csv \
  --gender male
```

| Column | Use |
|---|---|
| `filename` | Must match the utterance WAV filename |
| `text` | The verified transcript; needed later for dataset export |
| `duration` | Utterance duration in seconds |
| `gender` | Speaker gender ('male' or 'female') |
| `speaking_rate` | Numeric speaking rate, rendered as `speed` |
| `pitch_mean` | Numeric mean pitch in Hz, rendered as `pitch` |
| `snr` | Numeric SNR in dB, rendered as `clarity` |
| `c50` | Numeric C50 reverberation in dB, rendered as `closeness` |

Then, generate the deterministic descriptions by quantizing the attributes into 5 quantile bins:

```bash
python3 scripts/data/make_deterministic_prompts.py \
  work/attributes.csv work/metadata.with_prompts.csv
```

Output preserves existing columns and adds `description`. The template computes 20th/40th/60th/80th percentile thresholds across the dataset. Its label ordering is gender, speed, pitch, clarity, closeness, with five discrete levels (`very low` through `very high`).

## 6. Build the local dataset from the prompted metadata

```bash
python3 scripts/data/build_hf_dataset.py \
  work/metadata.with_prompts.csv work/sliced/wavs \
  --output-dir work/hf_dataset
```

Use the file **with prompts** here, so the dataset retains descriptions. Required CSV fields are `filename,text`; optional `duration,description` are retained. Each filename must exist in the audio directory. Output columns are `audio,text,filename,duration,description`. `save_to_disk` produces a local dataset; it does not train a model or create a train/validation split.

No upload occurs without `--push`. The script additionally requires `--hub-repo-id` for uploads and defaults to a private destination unless `--public` is supplied. Authenticate separately only if you choose an upload. Do not hard-code credentials or publish restricted recordings.

## Checks before training elsewhere

Inspect a few WAV/transcript/description triples. Confirm file uniqueness, usable boundaries, verified text, consistent attribute definitions, and nonempty descriptions. Define held-out membership before fitting reusable quantiles. Preserve the configuration and split records locally. Training and model inference are not implemented by these preparation templates.
