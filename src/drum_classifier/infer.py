"""Multi-label drum inference pipeline for audio slices and longer recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal, Sequence

import torch

from drum_classifier.audio import AudioSource, LogMelExtractor, load_audio, slice_audio
from drum_classifier.config import AudioConfig, ModelConfig
from drum_classifier.model import DrumMultiLabelCNN, load_checkpoint


class DrumPredictor:
    """Run multi-label drum inference on an audio slice or sliced longer clip."""

    def __init__(
        self,
        model: DrumMultiLabelCNN,
        audio_config: AudioConfig,
        model_config: ModelConfig,
        thresholds: Sequence[float] | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.audio_config = audio_config
        self.model_config = model_config
        self.classes = model_config.classes
        self.thresholds = (
            [float(t) for t in thresholds]
            if thresholds is not None
            else [0.5] * len(self.classes)
        )
        self.extractor = LogMelExtractor(audio_config)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        thresholds: Sequence[float] | None = None,
    ) -> DrumPredictor:
        """Instantiate a ``DrumPredictor`` from a saved ``.pt`` checkpoint."""
        target_device = (
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        model, audio_cfg, model_cfg, ckpt_thresholds, _ = load_checkpoint(
            checkpoint_path, map_location=target_device
        )
        return cls(
            model=model,
            audio_config=audio_cfg,
            model_config=model_cfg,
            thresholds=thresholds if thresholds is not None else ckpt_thresholds,
            device=target_device,
        )

    def _resolve_thresholds(
        self, override: Sequence[float] | float | None
    ) -> list[float]:
        if override is None:
            return self.thresholds
        if isinstance(override, (int, float)):
            return [float(override)] * len(self.classes)
        vals = [float(v) for v in override]
        if len(vals) != len(self.classes):
            raise ValueError(
                f"Expected {len(self.classes)} thresholds, got {len(vals)}."
            )
        return vals

    def _format_prediction(
        self, probs: torch.Tensor, thresholds: Sequence[float]
    ) -> dict[str, Any]:
        prob_list = [float(p) for p in probs.tolist()]
        labels = [
            cls_name
            for cls_name, p, thr in zip(self.classes, prob_list, thresholds)
            if p >= thr
        ]
        return {
            "labels": labels,
            "probabilities": dict(zip(self.classes, prob_list)),
            "thresholds": dict(zip(self.classes, thresholds)),
        }

    @torch.no_grad()
    def predict_slice(
        self,
        source: AudioSource,
        source_sr: int | None = None,
        thresholds: Sequence[float] | float | None = None,
    ) -> dict[str, Any]:
        """Predict active drum sounds for a single audio slice (path, ndarray, or tensor)."""
        thr = self._resolve_thresholds(thresholds)
        mel = self.extractor.extract(source, source_sr=source_sr).unsqueeze(0).to(
            self.device
        )
        probs = torch.sigmoid(self.model(mel)).squeeze(0).cpu()
        return self._format_prediction(probs, thr)

    @torch.no_grad()
    def predict_audio(
        self,
        source: AudioSource,
        source_sr: int | None = None,
        mode: Literal["single", "fixed", "onset"] = "single",
        stride_duration: float | None = None,
        thresholds: Sequence[float] | float | None = None,
    ) -> list[dict[str, Any]]:
        """Predict drum sounds for a single slice or a longer clip split into slices."""
        thr = self._resolve_thresholds(thresholds)
        if mode == "single":
            return [{"start_sec": 0.0, **self.predict_slice(source, source_sr, thr)}]

        y = load_audio(
            source, target_sr=self.audio_config.sample_rate, source_sr=source_sr
        )
        slices = slice_audio(
            y,
            sr=self.audio_config.sample_rate,
            slice_duration=self.audio_config.slice_duration,
            stride_duration=stride_duration,
            mode=mode,
        )
        if not slices:
            return []

        batch = torch.stack(
            [self.extractor.waveform_to_log_mel(chunk, normalize=True) for _, chunk in slices],
            dim=0,
        ).to(self.device)
        probs_batch = torch.sigmoid(self.model(batch)).cpu()

        results: list[dict[str, Any]] = []
        for (start_sec, _), probs in zip(slices, probs_batch):
            results.append({"start_sec": float(start_sec), **self._format_prediction(probs, thr)})
        return results


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for multi-label drum inference on an audio file."""
    parser = argparse.ArgumentParser(
        description="Identify drum sounds present in an audio slice or clip."
    )
    parser.add_argument("--checkpoint", required=True, help="Trained .pt checkpoint path.")
    parser.add_argument("--input", required=True, help="Path to audio file.")
    parser.add_argument(
        "--mode",
        choices=["single", "fixed", "onset"],
        default="single",
        help="Analyze as a single slice, sliding fixed windows, or onset-aligned slices.",
    )
    parser.add_argument(
        "--stride",
        type=float,
        default=None,
        help="Window stride in seconds when --mode=fixed.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional probability threshold override applied to all classes.",
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON.")
    args = parser.parse_args(argv)

    predictor = DrumPredictor.from_checkpoint(args.checkpoint)
    results = predictor.predict_audio(
        args.input,
        mode=args.mode,
        stride_duration=args.stride,
        thresholds=args.threshold,
    )

    if args.json:
        print(json.dumps(results, indent=2))
        return

    for item in results:
        probs_str = ", ".join(
            f"{cls}={prob:.2f}" for cls, prob in item["probabilities"].items()
        )
        detected = ", ".join(item["labels"]) if item["labels"] else "none"
        print(f"[{item['start_sec']:.3f}s] detected=[{detected}] | {probs_str}")
