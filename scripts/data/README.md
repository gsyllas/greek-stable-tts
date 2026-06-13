# Data Preparation Templates

These scripts document the private data-preparation workflow used for the Greek
Stable TTS experiments. They are released as reusable templates, not as a data
release. The private source recordings and any derived training datasets are not
included in this repository.

The public release is limited to:

- model resources through the linked Hugging Face Space,
- audio examples on the project page,
- generic scripts that show the processing recipe without private source names,
- evaluation helper scripts.

## Privacy Rules

The scripts intentionally use placeholders such as `<private-source-audio.wav>`
and `<org-or-user>/<private-repo>`. Do not replace these with private source
names in a public commit. If you push a processed audio dataset to Hugging Face,
keep it private unless every source recording can legally be redistributed.

Authentication is never hard-coded. Use one of:

```bash
huggingface-cli login
export HF_TOKEN=...
```


## Metadata Placeholders

The released repository does not include private training metadata, segment
boundary lists, filtering manifests, source identifiers, or dataset cards for
the private corpora. Where a metadata file is useful for documenting expected
format, use placeholders only:

```csv
filename,text,description,source_id
<sample_audio_filename.wav>,<sample text placeholder>,<prompt placeholder>,<private_source_placeholder>
```

For camera-ready reproducibility, this documents the schema without exposing
private source titles, dataset names, or unreleased segment lists.

## Suggested Workflow

1. Transcribe and align private source audio:

```bash
python scripts/data/run_whisperx_transcription.py \
  <private-source-audio.wav> \
  --output-dir work/whisperx \
  --language el \
  --model large-v2
```

2. Convert WhisperX JSON to a clean segment manifest:

```bash
python scripts/data/prepare_segment_manifest.py \
  work/whisperx/<whisperx-output.json> \
  work/segments.json \
  --min-duration 1.5 \
  --max-duration 10.0
```

3. Slice the source audio into utterance-level WAV files:

```bash
python scripts/data/slice_audio_segments.py \
  <private-source-audio.wav> \
  work/segments.json \
  work/sliced
```

4. Apply manual transcription corrections if needed:

```bash
python scripts/data/apply_text_corrections.py \
  work/sliced/metadata.csv \
  work/corrections.tsv \
  work/sliced/metadata.corrected.csv
```

5. Add deterministic prompt descriptions from acoustic attributes:

```bash
python scripts/data/make_deterministic_prompts.py \
  work/attributes.csv \
  work/metadata.with_prompts.csv
```

6. Build a local Hugging Face `datasets` object. Push only to a private repo when
redistribution rights are restricted:

```bash
python scripts/data/build_hf_dataset.py \
  work/sliced/metadata.corrected.csv \
  work/sliced/wavs \
  --output-dir work/hf_dataset
```

Optional private push:

```bash
python scripts/data/build_hf_dataset.py \
  work/sliced/metadata.corrected.csv \
  work/sliced/wavs \
  --push \
  --hub-repo-id <org-or-user>/<private-repo>
```

## Files

- `run_whisperx_transcription.py`: runs WhisperX without hard-coded source URLs
  or tokens.
- `prepare_segment_manifest.py`: converts WhisperX JSON to source-agnostic
  segment boundaries and filters by duration.
- `slice_audio_segments.py`: slices utterance WAVs and writes `metadata.csv` and
  `manifest.jsonl`.
- `apply_text_corrections.py`: applies manual text corrections by filename or by
  row order.
- `make_deterministic_prompts.py`: creates deterministic prompt descriptions
  from generic acoustic attributes.
- `build_hf_dataset.py`: creates a local Hugging Face audio dataset and can push
  privately when explicitly requested.
