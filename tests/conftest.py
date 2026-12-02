"""Shared fixtures synthesizing clean one-shot drum WAVs for tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def _make_kick(sr: int, duration: float, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    f0 = rng.uniform(110.0, 150.0)
    f1 = rng.uniform(45.0, 60.0)
    freq = f1 + (f0 - f1) * np.exp(-t * 25.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    env = np.exp(-t * 10.0)
    return (0.9 * np.sin(phase) * env).astype(np.float32)


def _make_snare(sr: int, duration: float, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    body = 0.5 * np.sin(2.0 * np.pi * rng.uniform(170.0, 210.0) * t) * np.exp(-t * 18.0)
    noise = 0.6 * rng.normal(0.0, 1.0, size=t.shape) * np.exp(-t * 14.0)
    return np.clip(body + noise, -0.95, 0.95).astype(np.float32)


def _make_hihat(sr: int, duration: float, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    noise = rng.normal(0.0, 1.0, size=t.shape)
    # Simple first-order difference emphasizes high frequencies.
    high = np.diff(noise, prepend=0.0)
    env = np.exp(-t * 35.0)
    sig = high * env
    sig /= np.max(np.abs(sig)) + 1e-9
    return (0.8 * sig).astype(np.float32)


def _make_clap(sr: int, duration: float, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    env = np.zeros_like(t)
    for offset in (0.0, 0.012, 0.025, 0.038):
        mask = t >= offset
        env[mask] += np.exp(-(t[mask] - offset) * 28.0)
    noise = rng.normal(0.0, 1.0, size=t.shape) * env
    noise /= np.max(np.abs(noise)) + 1e-9
    return (0.85 * noise).astype(np.float32)


@pytest.fixture
def sample_drum_dir(tmp_path: Path) -> Path:
    """Create a temporary directory of synthetic drum one-shots across 4 classes."""
    sr = 22050
    duration = 0.4
    rng = np.random.default_rng(123)
    makers = {
        "kick": _make_kick,
        "snare": _make_snare,
        "hi-hat": _make_hihat,
        "clap": _make_clap,
    }
    root = tmp_path / "drums"
    for cls_name, maker in makers.items():
        cls_dir = root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            audio = maker(sr, duration, rng)
            prefix = "bass_drum" if cls_name == "kick" and i == 0 else cls_name
            sf.write(cls_dir / f"{prefix}_{i:02d}.wav", audio, sr)

    # Also write an unrelated file that should be ignored by manifest builder.
    sf.write(root / "fx_riser.wav", np.zeros(sr // 4, dtype=np.float32), sr)
    return root
