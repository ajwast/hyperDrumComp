"""Tests for manifest building, leakage-free splitting, and synthetic mixing."""

from __future__ import annotations

from pathlib import Path

import torch

from drum_classifier.config import AudioConfig, MixerConfig
from drum_classifier.dataset import (
    SyntheticDrumMixDataset,
    build_manifest,
    infer_label,
    split_manifest,
)


def test_infer_label() -> None:
    assert infer_label("TR808_Bass Drum_01.wav") == "kick"
    assert infer_label("Snare_Crisp.wav") == "snare"
    assert infer_label("Closed_Hat_02.wav") == "hi-hat"
    assert infer_label("Claps/sample_01.wav") == "clap"
    assert infer_label("synth_pad.wav") is None


def test_build_manifest_and_split_no_leakage(sample_drum_dir: Path) -> None:
    df = build_manifest(sample_drum_dir)
    assert len(df) == 24  # 6 per class * 4 classes; fx_riser.wav ignored
    assert set(df["label"].unique()) == {"kick", "snare", "hi-hat", "clap"}

    train_df, val_df, test_df = split_manifest(df, val_ratio=0.2, test_ratio=0.2, seed=42)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert not train_df.empty and not val_df.empty and not test_df.empty

    train_files = set(train_df["filepath"])
    val_files = set(val_df["filepath"])
    test_files = set(test_df["filepath"])
    assert train_files.isdisjoint(val_files)
    assert train_files.isdisjoint(test_files)
    assert val_files.isdisjoint(test_files)


def test_synthetic_drum_mix_dataset_multilabel_and_deterministic(
    sample_drum_dir: Path,
) -> None:
    df = build_manifest(sample_drum_dir)
    classes = ("kick", "snare", "hi-hat", "clap")
    audio_cfg = AudioConfig(sample_rate=22050, slice_duration=0.5)
    mixer_cfg = MixerConfig(min_hits=1, max_hits=3, silence_prob=0.1)

    ds_a = SyntheticDrumMixDataset(
        df,
        classes=classes,
        audio_config=audio_cfg,
        mixer_config=mixer_cfg,
        num_samples=40,
        seed=99,
        deterministic=True,
    )
    ds_b = SyntheticDrumMixDataset(
        df,
        classes=classes,
        audio_config=audio_cfg,
        mixer_config=mixer_cfg,
        num_samples=40,
        seed=99,
        deterministic=True,
    )

    mel_a, tgt_a = ds_a[5]
    mel_b, tgt_b = ds_b[5]
    assert mel_a.shape == (1, 64, 44)
    assert tgt_a.shape == (4,)
    assert tgt_a.dtype == torch.float32
    assert torch.allclose(mel_a, mel_b)
    assert torch.equal(tgt_a, tgt_b)

    hit_counts = [int(ds_a[i][1].sum().item()) for i in range(len(ds_a))]
    assert any(c >= 2 for c in hit_counts)
    assert all(0 <= c <= 3 for c in hit_counts)
