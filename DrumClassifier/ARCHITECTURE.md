# Neural Network Architecture & Design Rationale

This document describes the PyTorch multi-label drum classifier implemented in `src/drum_classifier/` and explains the design choices made for detecting simultaneous drum sounds (for example, kick + hi-hat) inside audio slices.

---

## 1. Problem Framing

Given a short mono audio slice, the model predicts the independent probability that each target drum class (by default `kick`, `snare`, `hi-hat`, `clap`) is present in the slice, including:
- **Zero-hit slices** (silence or low-level background noise),
- **Single-hit slices** (isolated drum one-shot), and
- **Polyphonic / overlapping slices** (2 or more drums firing simultaneously or with slight timing offsets).

Because multiple classes can be active at once, the task is framed as **multi-label binary classification** rather than single-label multi-class classification.

---

## 2. Input Representation (`audio.py`, `config.py`)

### Preprocessing & Shape
`LogMelExtractor` (`src/drum_classifier/audio.py`) converts any supported audio input (`str | Path | np.ndarray | torch.Tensor`) into a fixed-shape tensor using `AudioConfig` defaults:

| Parameter | Default | Resulting Effect |
| --- | --- | --- |
| `sample_rate` | `22050` Hz | Mono resampled audio (Nyquist `11025` Hz) |
| `slice_duration` | `0.5` s | `11025` samples per slice (zero-padded or cropped) |
| `n_fft` | `1024` | ~`46.4 ms` STFT analysis window |
| `hop_length` | `256` | ~`11.6 ms` frame step (`44` frames per `0.5 s` slice) |
| `n_mels` | `64` | `64` mel-frequency bands (`20` Hz to `11025` Hz) |
| Output tensor | `(1, 64, 44)` | `(channels, mel_bins, time_frames)`, `float32` in `[0, 1]` |

### Why 2D Log-Mel Spectrograms Instead of Summary Statistics
The original prototype aggregated time-series descriptors (`mean`, `std`, `max` of spectral centroid, rolloff, bandwidth, flatness, ZCR, RMS, and 13 MFCCs) into a single 59-element vector per clip. While workable for isolated single hits, global aggregation destroys polyphonic cues:
- A kick + hi-hat mixture pulls spectral centroid and rolloff toward an artificial middle value, obscuring both instruments.
- Global averages wash out short transients when drums are slightly offset in time.

A 2D Log-Mel spectrogram preserves **both frequency separation and temporal structure**:
- **Kicks** concentrate energy in the lowest mel bands with a downward pitch sweep and longer low-frequency decay.
- **Snares & claps** span mid-to-high bands, with claps exhibiting multi-burst attack envelopes and snares combining pitched body with broadband noise.
- **Hi-hats** concentrate sharp transient energy in upper mel bands.

Because these signatures occupy mostly distinct regions of the `(mel, time)` plane, 2D convolutional filters can detect multiple drums simultaneously.

### Why Peak Normalization + Fixed dB Reference
`LogMelExtractor.waveform_to_log_mel` applies:
1. `normalize_peak(..., silence_peak_threshold=1e-4, target_peak=0.98)` — scales non-silent slices to a consistent peak amplitude while leaving true silence untouched.
2. `librosa.power_to_db(mel, ref=1.0, top_db=80.0)` scaled linearly to `[0.0, 1.0]`.

Unlike per-spectrogram z-score normalization (`(S - mean) / std`), which amplifies quiet background noise to full contrast and collapses true silence, a fixed reference (`ref=1.0`) keeps silent slices near `0.0` while peak normalization handles quiet one-shot recordings.

---

## 3. Model Architecture (`model.py`)

`DrumMultiLabelCNN` (`src/drum_classifier/model.py`) is a compact 2D CNN followed by dual global pooling and a multi-label classification head.

### Layer-by-Layer Data Flow (Default `channels=(32, 64, 128, 128)`)

```text
Input Log-Mel Tensor: (B, 1, 64, 44)
  │
  ├─► ConvBlock 0: 1  → 32  [3×3 Conv-BN-ReLU ×2, MaxPool2d(2)]               → (B, 32, 32, 22)
  ├─► ConvBlock 1: 32 → 64  [3×3 Conv-BN-ReLU ×2, MaxPool2d(2), Dropout2d]    → (B, 64, 16, 11)
  ├─► ConvBlock 2: 64 → 128 [3×3 Conv-BN-ReLU ×2, MaxPool2d(2), Dropout2d]    → (B, 128, 8, 5)
  └─► ConvBlock 3: 128→ 128 [3×3 Conv-BN-ReLU ×2, Dropout2d (no MaxPool)]     → (B, 128, 8, 5)
  │
  ├──► AdaptiveAvgPool2d(1) → (B, 128, 1, 1) ─┐
  └──► AdaptiveMaxPool2d(1) → (B, 128, 1, 1) ─┴─► Concat → (B, 256, 1, 1)
  │
  ▼  Classifier Head
Flatten → Dropout(0.25) → Linear(256, 128) → ReLU → Dropout(0.25) → Linear(128, num_classes)
  │
  ▼
Raw Logits: (B, num_classes)
```

### Design Justifications

1. **Stacked `3×3` Convolutions (`ConvBlock`)**
   - Each block contains two `3×3` `Conv2d` layers (`padding=1`, `bias=False`) with `BatchNorm2d` and `ReLU`.
   - Stacking two `3×3` kernels achieves a `5×5` effective receptive field per stage with fewer parameters and an extra non-linearity compared to a single `5×5` kernel.
   - Local `3×3` filters detect vertical transient edges (sharp drum attacks) and horizontal tonal/noise decays, while spatial translation equivariance handles small timing shifts (`max_onset_jitter_ms`) and pitch variations across drum kits.

2. **Unpooled Final Stage (`use_pool = idx < len(channels) - 1`)**
   - Downsampling stops after the 3rd block, keeping the final feature map at `8 × 5` (`mel × time`) instead of compressing further to `4 × 2`.
   - Keeping 8 frequency bins of spatial resolution before global pooling helps preserve separation between low-band (kick), mid-band (snare/clap), and high-band (hi-hat) features.

3. **Spatial Regularization (`Dropout2d`)**
   - Blocks 1–3 apply `Dropout2d(p = dropout * 0.5)` (`0.125` by default). Dropping entire feature channels discourages the network from relying on narrow single-sample artifacts when training from synthetic mixtures of one-shot libraries.

4. **Dual Global Pooling (`AdaptiveAvgPool2d(1)` + `AdaptiveMaxPool2d(1)`)**
   - **`AdaptiveMaxPool2d(1)`** captures brief, localized transients: a closed hi-hat may only span 3–5 frames (~35–60 ms) inside a `0.5 s` slice, which average pooling alone would dilute.
   - **`AdaptiveAvgPool2d(1)`** captures sustained body and decay density across the slice (kick sub-bass tail, snare/clap noise decay), complementing max pooling's peak sensitivity.
   - Concatenating both yields `2 × channels[-1]` (`256`) features and makes the architecture independent of exact `slice_duration` or `n_mels` changes.

5. **Raw Logits Output (No Softmax)**
   - The final linear layer emits unnormalized per-class logits `(B, num_classes)`.
   - Unlike Softmax—which enforces `sum(probs) == 1.0` and forces classes to compete—independent logits allow every class probability `sigmoid(logit_c)` to rise toward `1.0` simultaneously (e.g., `kick=0.95`, `hi-hat=0.91`) or fall toward `0.0` on silence.

---

## 4. Training Objective, Mixing Strategy & Threshold Calibration

### Loss Function (`train.py`)
- Uses `torch.nn.BCEWithLogitsLoss(pos_weight=...)`, combining sigmoid activation and binary cross-entropy in a numerically stable formulation.
- `estimate_pos_weight` computes per-class `neg / pos` ratios (clamped to `[0.5, 10.0]`) so sparse positive labels still receive strong gradient signal.
- Optimized with `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `CosineAnnealingLR`, and early stopping on validation `macro_f1`.

### Leakage-Free Synthetic Mixing (`dataset.py`)
- `split_manifest` performs a stratified `train / val / test` split **on the raw one-shot source files before any mixing**, ensuring no individual kick, snare, hat, or clap file appears in both training and evaluation mixtures.
- `SyntheticDrumMixDataset` synthesizes slices on the fly (and deterministically by index seed for validation/test) with:
  - `0` to `max_hits` distinct drum classes per slice (`silence_prob=0.05`),
  - Class-balanced sampling (`balance_classes=True`) to counter uneven one-shot sample counts across classes,
  - Per-hit peak normalization and random gain scaling (`-9.0` to `0.0 dB`) so quieter hi-hats remain learnable alongside loud kicks,
  - Random onset jitter (`0` to `40 ms`) and optional low-level Gaussian noise.

### Per-Class Threshold Tuning (`metrics.py`)
- After selecting the checkpoint with highest validation `macro_f1`, `tune_thresholds` sweeps `[0.15, 0.85]` in `0.05` steps independently for each class on the validation set to maximize per-class F1.
- Storing these calibrated thresholds inside the `.pt` checkpoint (`save_checkpoint`) accounts for differing masking and false-positive behavior across drum types.

---

## 5. Inference Modes (`infer.py`)

`DrumPredictor` loads the checkpoint (`model_state_dict`, `AudioConfig`, `ModelConfig`, and calibrated `thresholds`) and supports:
- **`predict_slice` / `mode="single"`**: Classifies a single pre-cut slice (file path, NumPy array, or PyTorch tensor).
- **`mode="fixed"`**: Splits a longer clip into overlapping sliding windows (`slice_audio(..., mode="fixed")`) and runs batched inference with `start_sec` timestamps.
- **`mode="onset"`**: Detects transients via `librosa.onset.onset_detect`, extracts `slice_duration` windows starting `15 ms` before each onset, and classifies each event.

---

## 6. Tradeoffs & Future Extensions

- **Current Scope**: Global pooling summarizes presence across the slice; it predicts **which drum types are present** in a window rather than sub-slice hit counts or exact intra-slice order.
- **Natural Extension**: If frame-level drum transcription over continuous multi-bar loops is needed later, keep `ConvBlock` frequency downsampling while preserving the time axis and replace global 2D pooling with a temporal sequence head (e.g., a bidirectional GRU or Transformer encoder over time frames).
