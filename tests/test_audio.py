"""Tests for audio loading, slicing, and Log-Mel spectrogram extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from drum_classifier.audio import LogMelExtractor, load_audio, slice_audio
from drum_classifier.config import AudioConfig


def test_load_audio_variants(tmp_path: Path) -> None:
    sr = 44100
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    sine = np.sin(2 * np.pi * 100.0 * t).astype(np.float32)

    wav_path = tmp_path / "test.wav"
    sf.write(wav_path, sine, sr)

    from_path = load_audio(wav_path, target_sr=22050)
    assert from_path.ndim == 1
    assert from_path.dtype == np.float32
    assert abs(len(from_path) - int(22050 * 0.25)) <= 5

    stereo_ch_first = np.stack([sine, sine * 0.5], axis=0)
    from_stereo = load_audio(stereo_ch_first, target_sr=22050, source_sr=sr)
    assert from_stereo.ndim == 1

    stereo_samples_first = stereo_ch_first.T
    from_stereo_t = load_audio(stereo_samples_first, target_sr=22050, source_sr=sr)
    assert from_stereo_t.shape == from_stereo.shape

    from_tensor = load_audio(torch.from_numpy(sine), target_sr=22050, source_sr=sr)
    assert from_tensor.ndim == 1


def test_log_mel_extractor_silence_vs_signal() -> None:
    cfg = AudioConfig(sample_rate=22050, slice_duration=0.5, n_mels=64, hop_length=256)
    extractor = LogMelExtractor(cfg)

    silence = np.zeros(cfg.num_samples, dtype=np.float32)
    mel_silence = extractor.waveform_to_log_mel(silence)
    assert mel_silence.shape == (1, 64, 44)
    assert mel_silence.dtype == torch.float32
    assert float(mel_silence.max()) == 0.0

    t = np.linspace(0, 0.5, cfg.num_samples, endpoint=False, dtype=np.float32)
    hit = 0.5 * np.sin(2 * np.pi * 120.0 * t) * np.exp(-t * 10.0)
    mel_hit = extractor.waveform_to_log_mel(hit)
    assert mel_hit.shape == (1, 64, 44)
    assert float(mel_hit.max()) > 0.5


def test_slice_audio_fixed_and_onset() -> None:
    sr = 22050
    y = np.zeros(int(sr * 1.2), dtype=np.float32)
    # Place two sharp transients at 0.1s and 0.7s.
    t = np.linspace(0, 0.15, int(sr * 0.15), endpoint=False, dtype=np.float32)
    pulse = np.sin(2 * np.pi * 100.0 * t) * np.exp(-t * 20.0)
    y[int(0.1 * sr) : int(0.1 * sr) + len(pulse)] = pulse
    y[int(0.7 * sr) : int(0.7 * sr) + len(pulse)] = pulse

    fixed_slices = slice_audio(y, sr=sr, slice_duration=0.5, stride_duration=0.5, mode="fixed")
    assert len(fixed_slices) == 3
    assert all(len(chunk) == int(sr * 0.5) for _, chunk in fixed_slices)

    onset_slices = slice_audio(y, sr=sr, slice_duration=0.5, mode="onset")
    assert len(onset_slices) >= 1
    assert all(len(chunk) == int(sr * 0.5) for _, chunk in onset_slices)
