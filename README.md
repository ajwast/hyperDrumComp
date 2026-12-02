# hyperDrumComp

Multi-label PyTorch neural network pipeline for identifying drum sounds in audio slices, including simultaneous overlapping hits (for example, kick + hi-hat).

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
```

(On CPU-only Linux machines, install PyTorch CPU wheels first if preferred:
`uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch`.)

## Pipeline Overview

1. **Manifest & Leakage-Free Split** (`drum_classifier.dataset`):
   - Scans a directory of one-shot drum samples (`.wav`, `.flac`, `.aif`, `.aiff`, `.ogg`) using filename/parent-folder keyword rules.
   - Splits source one-shots into `train` / `val` / `test` **before** synthetic mixing so the same sample never leaks across splits.
2. **Synthetic Multi-Label Mixing** (`SyntheticDrumMixDataset`):
   - Mixes `0` to `max_hits` distinct drum classes per fixed-length slice (`0.5s` mono @ `22050 Hz` by default) with random gain scaling, onset jitter, and optional background noise.
3. **Log-Mel CNN & Multi-Label Training** (`DrumMultiLabelCNN`, `drum_classifier.train`):
   - Converts waveforms to `[0, 1]`-scaled Log-Mel spectrograms using a fixed dB reference so silence remains distinguishable from drum transients.
   - Trains a 2D CNN with `BCEWithLogitsLoss`, evaluates micro/macro F1 and mAP, and tunes per-class probability thresholds on the validation split.
4. **Slice & Clip Inference** (`DrumPredictor`, `drum_classifier.infer`):
   - Accepts a file path, NumPy array, or PyTorch tensor for a single slice, or slices longer recordings via fixed sliding windows or onset detection.

## CLI Usage

```bash
# 1. (Optional) Build and inspect a one-shot sample manifest
.venv/bin/drum-build-manifest --data-dir /path/to/drum_oneshots --output data/manifest.csv

# 2. Train from a one-shot folder (auto-splits into data/splits/*.csv)
.venv/bin/drum-train --data-dir /path/to/drum_oneshots --checkpoint checkpoints/drum_cnn.pt

# 3. Evaluate on the held-out test split
.venv/bin/drum-eval --checkpoint checkpoints/drum_cnn.pt --manifest data/splits/test_manifest.csv

# 4. Run inference on an audio slice (or longer audio with --mode fixed|onset)
.venv/bin/drum-infer --checkpoint checkpoints/drum_cnn.pt --input /path/to/slice.wav
```

## Tests

```bash
.venv/bin/pytest
```
