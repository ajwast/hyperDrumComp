"""Training loop and CLI for the multi-label PyTorch drum classifier."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from drum_classifier.config import (
    DEFAULT_CLASSES,
    AudioConfig,
    MixerConfig,
    ModelConfig,
    TrainConfig,
)
from drum_classifier.dataset import (
    SyntheticDrumMixDataset,
    build_manifest,
    split_manifest,
)
from drum_classifier.metrics import compute_multilabel_metrics, tune_thresholds
from drum_classifier.model import DrumMultiLabelCNN, save_checkpoint


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def estimate_pos_weight(
    dataset: Dataset,
    num_classes: int,
    max_samples: int = 512,
) -> torch.Tensor:
    """Estimate per-class ``neg / pos`` weights for ``BCEWithLogitsLoss``."""
    count = min(len(dataset), max_samples)
    if count == 0:
        return torch.ones(num_classes, dtype=torch.float32)

    pos = torch.zeros(num_classes, dtype=torch.float64)
    for idx in range(count):
        _, target = dataset[idx]
        pos += target.double()

    neg = count - pos
    weights = torch.where(pos > 0, neg / pos.clamp(min=1.0), torch.ones_like(pos))
    return weights.clamp(min=0.5, max=10.0).float()


@torch.no_grad()
def predict_dataset(
    model: DrumMultiLabelCNN,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run forward pass on ``loader`` and return ``(y_true, y_prob, mean_loss)``."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    total_loss = 0.0
    total_items = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        if criterion is not None:
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * x.size(0)
            total_items += x.size(0)
        probs = torch.sigmoid(logits)
        all_targets.append(y.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0) if all_targets else np.empty((0,))
    y_prob = np.concatenate(all_probs, axis=0) if all_probs else np.empty((0,))
    mean_loss = total_loss / total_items if total_items > 0 else 0.0
    return y_true, y_prob, mean_loss


def train_model(
    train_dataset: Dataset,
    val_dataset: Dataset,
    audio_config: AudioConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    checkpoint_path: str | Path = "checkpoints/drum_cnn.pt",
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Train ``DrumMultiLabelCNN`` and save the best checkpoint with tuned thresholds."""
    set_seed(train_config.seed)
    torch_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=train_config.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
    )

    model = DrumMultiLabelCNN(model_config).to(torch_device)
    pos_weight = (
        estimate_pos_weight(train_dataset, model_config.num_classes).to(torch_device)
        if train_config.use_pos_weight
        else None
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_config.epochs)
    )

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] = {}
    best_thresholds: list[float] = [0.5] * model_config.num_classes
    epochs_without_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, train_config.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for x, y in train_loader:
            x = x.to(torch_device)
            y = y.to(torch_device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * x.size(0)
            seen += x.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, seen)

        val_true, val_prob, val_loss = predict_dataset(
            model, val_loader, torch_device, criterion=criterion
        )
        val_metrics = compute_multilabel_metrics(
            val_true, val_prob, model_config.classes, thresholds=0.5
        )
        score = val_metrics["macro_f1"]

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val_metrics["macro_f1"],
                "val_micro_f1": val_metrics["micro_f1"],
                "val_mAP": val_metrics["mAP"],
            }
        )
        print(
            f"Epoch {epoch:02d}/{train_config.epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"macro_f1={val_metrics['macro_f1']:.4f} | mAP={val_metrics['mAP']:.4f}"
        )

        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_thresholds = tune_thresholds(val_true, val_prob)
            best_metrics = compute_multilabel_metrics(
                val_true, val_prob, model_config.classes, thresholds=best_thresholds
            )
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= train_config.patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    saved_path = save_checkpoint(
        checkpoint_path,
        model=model,
        audio_config=audio_config,
        model_config=model_config,
        thresholds=best_thresholds,
        metrics=best_metrics,
    )
    print(f"Saved best checkpoint to {saved_path}")
    print(f"Tuned thresholds: {dict(zip(model_config.classes, best_thresholds))}")

    return {
        "checkpoint_path": str(saved_path),
        "best_metrics": best_metrics,
        "thresholds": best_thresholds,
        "history": history,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point to train the multi-label PyTorch drum classifier."""
    parser = argparse.ArgumentParser(
        description="Train the multi-label PyTorch drum classifier from one-shot samples."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--data-dir", help="Root folder of one-shot drum audio files.")
    source_group.add_argument("--manifest", help="Pre-built manifest CSV (filepath,label).")

    parser.add_argument("--checkpoint", default="checkpoints/drum_cnn.pt")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--slice-duration", type=float, default=0.5)
    parser.add_argument("--train-samples", type=int, default=4000)
    parser.add_argument("--val-samples", type=int, default=800)
    parser.add_argument("--max-hits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.data_dir:
        manifest_df = build_manifest(args.data_dir, classes=args.classes)
    else:
        manifest_df = pd.read_csv(args.manifest)

    if manifest_df.empty:
        raise SystemExit("No matching drum samples found.")

    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        train_samples_per_epoch=args.train_samples,
        val_samples=args.val_samples,
        seed=args.seed,
    )
    audio_cfg = AudioConfig(slice_duration=args.slice_duration)
    mixer_cfg = MixerConfig(max_hits=args.max_hits)
    model_cfg = ModelConfig(classes=tuple(args.classes))

    train_df, val_df, test_df = split_manifest(
        manifest_df,
        val_ratio=train_cfg.val_ratio,
        test_ratio=train_cfg.test_ratio,
        seed=train_cfg.seed,
    )

    splits_path = Path(args.splits_dir)
    splits_path.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_path / "train_manifest.csv", index=False)
    val_df.to_csv(splits_path / "val_manifest.csv", index=False)
    test_df.to_csv(splits_path / "test_manifest.csv", index=False)

    train_ds = SyntheticDrumMixDataset(
        train_df,
        classes=model_cfg.classes,
        audio_config=audio_cfg,
        mixer_config=mixer_cfg,
        num_samples=train_cfg.train_samples_per_epoch,
        seed=train_cfg.seed,
        deterministic=False,
    )
    eval_source = val_df if not val_df.empty else train_df
    val_ds = SyntheticDrumMixDataset(
        eval_source,
        classes=model_cfg.classes,
        audio_config=audio_cfg,
        mixer_config=mixer_cfg,
        num_samples=train_cfg.val_samples,
        seed=train_cfg.seed + 10_000,
        deterministic=True,
    )

    train_model(
        train_ds,
        val_ds,
        audio_config=audio_cfg,
        model_config=model_cfg,
        train_config=train_cfg,
        checkpoint_path=args.checkpoint,
    )
