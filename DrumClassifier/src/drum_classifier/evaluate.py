"""Evaluation script and metrics reporting on held-out multi-label drum mixes."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from drum_classifier.config import MixerConfig
from drum_classifier.dataset import (
    MultiLabelManifestDataset,
    SyntheticDrumMixDataset,
)
from drum_classifier.metrics import apply_thresholds, compute_multilabel_metrics
from drum_classifier.model import load_checkpoint
from drum_classifier.train import predict_dataset


def format_metrics_report(
    metrics: dict[str, Any],
    thresholds: Sequence[float],
    class_names: Sequence[str],
) -> str:
    """Format multi-label evaluation metrics into a readable text report."""
    lines = [
        f"Exact Match: {metrics['exact_match']:.4f}",
        f"Micro F1:    {metrics['micro_f1']:.4f}",
        f"Macro F1:    {metrics['macro_f1']:.4f}",
        f"Samples F1:  {metrics['samples_f1']:.4f}",
        f"mAP:         {metrics['mAP']:.4f}",
        "",
        f"{'Class':<12} {'Thresh':>6} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AP':>7} {'Supp':>6}",
        "-" * 58,
    ]
    for cls_name, thresh in zip(class_names, thresholds):
        row = metrics["per_class"][cls_name]
        lines.append(
            f"{cls_name:<12} {thresh:>6.2f} {row['precision']:>7.4f} "
            f"{row['recall']:>7.4f} {row['f1']:>7.4f} {row['ap']:>7.4f} {row['support']:>6d}"
        )
    return "\n".join(lines)


def summarize_label_pairs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    top_k: int = 8,
) -> list[tuple[tuple[str, ...], tuple[str, ...], int]]:
    """Count the most frequent ``(true_combo, pred_combo)`` label-set pairs."""
    counter: Counter[tuple[tuple[str, ...], tuple[str, ...]]] = Counter()
    for yt, yp in zip(y_true, y_pred):
        true_set = tuple(c for c, v in zip(class_names, yt) if v == 1)
        pred_set = tuple(c for c, v in zip(class_names, yp) if v == 1)
        counter[(true_set, pred_set)] += 1
    return [(t, p, count) for (t, p), count in counter.most_common(top_k)]


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    manifest_csv: str | Path,
    synthetic: bool = True,
    num_samples: int = 800,
    max_hits: int = 3,
    batch_size: int = 32,
    seed: int = 12345,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate a trained checkpoint against either synthetic mixes or a multi-label CSV."""
    model, audio_cfg, model_cfg, thresholds, _ = load_checkpoint(
        checkpoint_path, map_location=device
    )
    df = pd.read_csv(manifest_csv)
    if df.empty:
        raise ValueError(f"Evaluation manifest is empty: {manifest_csv}")

    if synthetic:
        dataset = SyntheticDrumMixDataset(
            df,
            classes=model_cfg.classes,
            audio_config=audio_cfg,
            mixer_config=MixerConfig(max_hits=max_hits),
            num_samples=num_samples,
            seed=seed,
            deterministic=True,
        )
    else:
        dataset = MultiLabelManifestDataset(
            df, classes=model_cfg.classes, audio_config=audio_cfg
        )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    y_true, y_prob, _ = predict_dataset(model, loader, torch.device(device))
    metrics = compute_multilabel_metrics(
        y_true, y_prob, model_cfg.classes, thresholds=thresholds
    )
    y_pred = apply_thresholds(y_prob, thresholds=thresholds)
    top_combos = summarize_label_pairs(y_true.astype(int), y_pred, model_cfg.classes)

    return {
        "metrics": metrics,
        "thresholds": thresholds,
        "classes": list(model_cfg.classes),
        "top_combos": top_combos,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for evaluating a trained drum classifier checkpoint."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained multi-label drum classifier checkpoint."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint.")
    parser.add_argument(
        "--manifest",
        default="data/splits/test_manifest.csv",
        help="Path to test manifest CSV.",
    )
    parser.add_argument(
        "--real-multilabel",
        action="store_true",
        help="Treat manifest as pre-labeled multi-label slices instead of one-shots to mix.",
    )
    parser.add_argument("--num-samples", type=int, default=800)
    parser.add_argument("--max-hits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args(argv)

    result = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        manifest_csv=args.manifest,
        synthetic=not args.real_multilabel,
        num_samples=args.num_samples,
        max_hits=args.max_hits,
        seed=args.seed,
    )
    print(
        format_metrics_report(
            result["metrics"], result["thresholds"], result["classes"]
        )
    )
    print("\nTop (true -> predicted) combinations:")
    for true_set, pred_set, count in result["top_combos"]:
        print(f"  {list(true_set)} -> {list(pred_set)}: {count}")
