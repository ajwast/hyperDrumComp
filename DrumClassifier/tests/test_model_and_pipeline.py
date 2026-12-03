"""End-to-end tests for DrumMultiLabelCNN, training, evaluation, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from drum_classifier.audio import load_audio
from drum_classifier.config import AudioConfig, MixerConfig, ModelConfig, TrainConfig
from drum_classifier.dataset import (
    SyntheticDrumMixDataset,
    build_manifest,
    main_build_manifest,
    split_manifest,
)
from drum_classifier.evaluate import evaluate_checkpoint, main as eval_main
from drum_classifier.infer import DrumPredictor, main as infer_main
from drum_classifier.metrics import compute_multilabel_metrics, tune_thresholds
from drum_classifier.model import DrumMultiLabelCNN, load_checkpoint, save_checkpoint
from drum_classifier.train import main as train_main, train_model


def test_model_forward_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    audio_cfg = AudioConfig()
    model_cfg = ModelConfig(classes=("kick", "snare", "hi-hat", "clap"))
    model = DrumMultiLabelCNN(model_cfg)
    model.eval()

    x = torch.randn(2, 1, 64, 44)
    logits = model(x)
    assert logits.shape == (2, 4)
    assert torch.isfinite(logits).all()

    ckpt_path = tmp_path / "model.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        audio_config=audio_cfg,
        model_config=model_cfg,
        thresholds=[0.4, 0.5, 0.6, 0.45],
    )
    loaded, loaded_audio_cfg, loaded_model_cfg, thresholds, _ = load_checkpoint(ckpt_path)
    assert loaded_audio_cfg == audio_cfg
    assert loaded_model_cfg == model_cfg
    assert thresholds == [0.4, 0.5, 0.6, 0.45]
    assert torch.allclose(loaded(x), logits)


def test_metrics_and_threshold_tuning() -> None:
    y_true = np.array([[1, 0, 1, 0], [0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1]])
    y_prob = np.array(
        [
            [0.9, 0.1, 0.8, 0.2],
            [0.1, 0.85, 0.2, 0.1],
            [0.75, 0.7, 0.1, 0.1],
            [0.05, 0.2, 0.9, 0.8],
        ]
    )
    thresholds = tune_thresholds(y_true, y_prob)
    metrics = compute_multilabel_metrics(
        y_true, y_prob, ("kick", "snare", "hi-hat", "clap"), thresholds=thresholds
    )
    assert metrics["exact_match"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["mAP"] == 1.0


def test_end_to_end_train_eval_infer_kick_plus_hihat(
    sample_drum_dir: Path, tmp_path: Path
) -> None:
    classes = ("kick", "snare", "hi-hat", "clap")
    df = build_manifest(sample_drum_dir, classes=classes)
    train_df, val_df, test_df = split_manifest(df, val_ratio=0.2, test_ratio=0.2, seed=7)

    audio_cfg = AudioConfig(sample_rate=22050, slice_duration=0.4)
    mixer_cfg = MixerConfig(min_hits=1, max_hits=3, silence_prob=0.05)
    model_cfg = ModelConfig(classes=classes, channels=(16, 32, 64))
    train_cfg = TrainConfig(
        epochs=6,
        batch_size=16,
        learning_rate=3e-3,
        train_samples_per_epoch=160,
        val_samples=48,
        seed=7,
        patience=6,
    )

    train_ds = SyntheticDrumMixDataset(
        train_df,
        classes=classes,
        audio_config=audio_cfg,
        mixer_config=mixer_cfg,
        num_samples=train_cfg.train_samples_per_epoch,
        seed=7,
        deterministic=False,
    )
    val_ds = SyntheticDrumMixDataset(
        val_df,
        classes=classes,
        audio_config=audio_cfg,
        mixer_config=mixer_cfg,
        num_samples=train_cfg.val_samples,
        seed=777,
        deterministic=True,
    )

    ckpt_path = tmp_path / "drum_cnn.pt"
    result = train_model(
        train_ds,
        val_ds,
        audio_config=audio_cfg,
        model_config=model_cfg,
        train_config=train_cfg,
        checkpoint_path=ckpt_path,
        device="cpu",
    )
    assert ckpt_path.exists()
    assert len(result["history"]) >= 1

    test_csv = tmp_path / "test_manifest.csv"
    test_df.to_csv(test_csv, index=False)
    eval_res = evaluate_checkpoint(
        ckpt_path, test_csv, num_samples=48, max_hits=3, seed=999
    )
    assert 0.0 <= eval_res["metrics"]["macro_f1"] <= 1.0

    # Mix an unseen test kick and test hi-hat together and run DrumPredictor.
    kick_path = test_df[test_df["label"] == "kick"]["filepath"].iloc[0]
    hat_path = test_df[test_df["label"] == "hi-hat"]["filepath"].iloc[0]
    kick_wav = load_audio(kick_path, target_sr=audio_cfg.sample_rate)
    hat_wav = load_audio(hat_path, target_sr=audio_cfg.sample_rate)
    n = min(len(kick_wav), len(hat_wav))
    combined = (kick_wav[:n] + hat_wav[:n]) * 0.5
    mix_path = tmp_path / "kick_plus_hat.wav"
    sf.write(mix_path, combined, audio_cfg.sample_rate)

    predictor = DrumPredictor.from_checkpoint(ckpt_path, device="cpu")
    pred = predictor.predict_slice(mix_path)
    assert set(pred["probabilities"].keys()) == set(classes)
    assert all(0.0 <= v <= 1.0 for v in pred["probabilities"].values())
    assert "kick" in pred["labels"] and "hi-hat" in pred["labels"]

    # Verify sliding-window multi-slice prediction on a longer waveform.
    longer = np.concatenate([combined, np.zeros_like(combined), combined])
    window_preds = predictor.predict_audio(
        longer, source_sr=audio_cfg.sample_rate, mode="fixed", stride_duration=0.4
    )
    assert len(window_preds) >= 2


def test_cli_entrypoints_smoke(sample_drum_dir: Path, tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.csv"
    main_build_manifest(["--data-dir", str(sample_drum_dir), "--output", str(manifest_path)])
    assert manifest_path.exists()

    ckpt = tmp_path / "cli_model.pt"
    splits_dir = tmp_path / "splits"
    train_main(
        [
            "--manifest",
            str(manifest_path),
            "--checkpoint",
            str(ckpt),
            "--splits-dir",
            str(splits_dir),
            "--epochs",
            "2",
            "--batch-size",
            "16",
            "--train-samples",
            "48",
            "--val-samples",
            "24",
            "--slice-duration",
            "0.4",
        ]
    )
    assert ckpt.exists()
    assert (splits_dir / "test_manifest.csv").exists()

    eval_main(
        [
            "--checkpoint",
            str(ckpt),
            "--manifest",
            str(splits_dir / "test_manifest.csv"),
            "--num-samples",
            "24",
        ]
    )

    any_wav = next((sample_drum_dir / "kick").glob("*.wav"))
    infer_main(["--checkpoint", str(ckpt), "--input", str(any_wav), "--json"])
