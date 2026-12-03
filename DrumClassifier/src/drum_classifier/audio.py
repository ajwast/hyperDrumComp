"""Audio loading, slicing, and Log-Mel spectrogram feature extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Union

import librosa
import numpy as np
import torch

from drum_classifier.config import AudioConfig

AudioSource = Union[str, Path, np.ndarray, torch.Tensor]


def to_mono(y: np.ndarray) -> np.ndarray:
    """Convert a 1D or 2D audio array to 1D mono float32."""
    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    # Support both (channels, samples) and (samples, channels)
    if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
        return np.mean(arr, axis=0, dtype=np.float32)
    return np.mean(arr, axis=1, dtype=np.float32)


def load_audio(
    source: AudioSource,
    target_sr: int,
    source_sr: int | None = None,
) -> np.ndarray:
    """Load an audio file path or in-memory waveform into mono float32 at target_sr."""
    if isinstance(source, (str, Path)):
        y, _ = librosa.load(str(source), sr=target_sr, mono=True)
        return np.asarray(y, dtype=np.float32)

    if isinstance(source, torch.Tensor):
        arr = source.detach().cpu().numpy()
    elif isinstance(source, np.ndarray):
        arr = source
    else:
        raise TypeError(f"Unsupported audio source type: {type(source)!r}")

    mono = to_mono(arr)
    if source_sr is not None and source_sr != target_sr and mono.size > 0:
        mono = librosa.resample(mono, orig_sr=source_sr, target_sr=target_sr)
    return np.asarray(mono, dtype=np.float32)


def trim_leading_silence(y: np.ndarray, top_db: float = 40.0) -> np.ndarray:
    """Trim leading silence from a one-shot hit while keeping its tail intact."""
    if y.size == 0:
        return y
    _, idx = librosa.effects.trim(y, top_db=top_db)
    start = int(idx[0])
    if start >= y.size:
        return y
    return y[start:]


def pad_or_crop(y: np.ndarray, num_samples: int) -> np.ndarray:
    """Pad with trailing zeros or crop a 1D waveform to exact length num_samples."""
    if y.shape[0] == num_samples:
        return y
    if y.shape[0] > num_samples:
        return y[:num_samples]
    return np.pad(y, (0, num_samples - y.shape[0]), mode="constant")


def normalize_peak(
    y: np.ndarray,
    silence_peak_threshold: float = 1e-4,
    target_peak: float = 0.98,
) -> np.ndarray:
    """Peak-normalize non-silent waveforms while leaving true silence near zero."""
    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if peak <= silence_peak_threshold:
        return y.astype(np.float32, copy=False)
    return (y * (target_peak / peak)).astype(np.float32)


def slice_audio(
    y: np.ndarray,
    sr: int,
    slice_duration: float,
    stride_duration: float | None = None,
    mode: Literal["fixed", "onset"] = "fixed",
    onset_pre_roll: float = 0.015,
) -> list[tuple[float, np.ndarray]]:
    """Split a longer mono waveform into fixed-length slices with start timestamps.

    Args:
        y: 1D mono waveform.
        sr: Sample rate of ``y``.
        slice_duration: Output duration of each slice in seconds.
        stride_duration: Step between windows for ``mode='fixed'`` (defaults to half slice).
        mode: ``'fixed'`` for sliding windows, ``'onset'`` for onset-aligned slices.
        onset_pre_roll: Seconds before each detected onset to include in ``'onset'`` mode.

    Returns:
        List of ``(start_seconds, slice_waveform)`` tuples.
    """
    num_samples = int(round(sr * slice_duration))
    if y.size == 0:
        return []

    if mode == "fixed":
        stride_sec = stride_duration if stride_duration is not None else slice_duration * 0.5
        stride_samples = max(1, int(round(sr * stride_sec)))
        if y.size <= num_samples:
            return [(0.0, pad_or_crop(y, num_samples))]

        slices: list[tuple[float, np.ndarray]] = []
        start = 0
        while start < y.size:
            chunk = pad_or_crop(y[start : start + num_samples], num_samples)
            slices.append((start / sr, chunk))
            if start + num_samples >= y.size:
                break
            start += stride_samples
        return slices

    if mode == "onset":
        hop = 256
        onset_frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop, units="frames")
        onset_samples = librosa.frames_to_samples(onset_frames, hop_length=hop)
        if onset_samples.size == 0:
            return [(0.0, pad_or_crop(y, num_samples))]
        pre_samples = int(round(sr * onset_pre_roll))
        slices = []
        for pos in onset_samples:
            start = max(0, int(pos) - pre_samples)
            chunk = pad_or_crop(y[start : start + num_samples], num_samples)
            slices.append((start / sr, chunk))
        return slices

    raise ValueError(f"Unknown slicing mode: {mode!r}. Expected 'fixed' or 'onset'.")


class LogMelExtractor:
    """Convert an audio slice (path or waveform) into a normalized Log-Mel tensor."""

    def __init__(self, config: AudioConfig | None = None) -> None:
        self.config = config or AudioConfig()

    def waveform_to_log_mel(self, y: np.ndarray, normalize: bool = True) -> torch.Tensor:
        """Transform a 1D mono waveform at config.sample_rate to shape (1, n_mels, frames)."""
        cfg = self.config
        fixed = pad_or_crop(np.asarray(y, dtype=np.float32), cfg.num_samples)
        if normalize:
            fixed = normalize_peak(fixed, silence_peak_threshold=cfg.silence_peak_threshold)

        mel = librosa.feature.melspectrogram(
            y=fixed,
            sr=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            fmin=cfg.f_min,
            fmax=cfg.f_max,
            power=2.0,
        )
        # Use fixed reference=1.0 so silent slices map to 0.0 after scaling instead
        # of amplifying background noise floor via max-ref normalization.
        mel_db = librosa.power_to_db(mel, ref=1.0, top_db=cfg.top_db)
        # Clip to [-top_db, 0] and scale linearly to [0, 1].
        scaled = np.clip((mel_db + cfg.top_db) / cfg.top_db, 0.0, 1.0).astype(np.float32)
        return torch.from_numpy(scaled).unsqueeze(0)

    def extract(
        self,
        source: AudioSource,
        source_sr: int | None = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Load audio from path/array/tensor and return its Log-Mel tensor (1, n_mels, frames)."""
        y = load_audio(source, target_sr=self.config.sample_rate, source_sr=source_sr)
        return self.waveform_to_log_mel(y, normalize=normalize)
