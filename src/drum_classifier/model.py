"""Multi-label PyTorch CNN architecture and checkpoint serialization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from drum_classifier.config import AudioConfig, ModelConfig


class ConvBlock(nn.Module):
    """Two 3x3 Conv-BN-ReLU layers with optional 2x2 max pooling and spatial dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2))
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DrumMultiLabelCNN(nn.Module):
    """2D CNN over Log-Mel spectrograms outputting per-class logits for multi-label drums."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        channels = self.config.channels
        if not channels:
            raise ValueError("ModelConfig.channels must be non-empty.")

        blocks: list[nn.Module] = []
        in_ch = 1
        for idx, out_ch in enumerate(channels):
            # Keep final stage unpooled so adaptive avg+max pooling sees fine features.
            use_pool = idx < len(channels) - 1
            stage_drop = self.config.dropout * 0.5 if idx >= 1 else 0.0
            blocks.append(
                ConvBlock(in_ch, out_ch, pool=use_pool, dropout=stage_drop)
            )
            in_ch = out_ch

        self.features = nn.Sequential(*blocks)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        pooled_dim = channels[-1] * 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(pooled_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(128, self.config.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw multi-label logits of shape ``(batch, num_classes)``."""
        feat = self.features(x)
        pooled = torch.cat([self.avg_pool(feat), self.max_pool(feat)], dim=1)
        return self.classifier(pooled)


def save_checkpoint(
    path: str | Path,
    model: DrumMultiLabelCNN,
    audio_config: AudioConfig,
    model_config: ModelConfig,
    thresholds: Sequence[float] | None = None,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Save model weights together with configs and calibrated per-class thresholds."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    thresh_list = (
        [float(t) for t in thresholds]
        if thresholds is not None
        else [0.5] * model_config.num_classes
    )
    payload = {
        "model_state_dict": model.state_dict(),
        "audio_config": audio_config.to_dict(),
        "model_config": model_config.to_dict(),
        "thresholds": thresh_list,
        "metrics": metrics or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[DrumMultiLabelCNN, AudioConfig, ModelConfig, list[float], dict[str, Any]]:
    """Load a saved multi-label drum checkpoint and reconstruct the model in eval mode."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    audio_config = AudioConfig.from_dict(payload["audio_config"])
    model_config = ModelConfig.from_dict(payload["model_config"])
    model = DrumMultiLabelCNN(model_config)
    model.load_state_dict(payload["model_state_dict"])
    model.to(map_location)
    model.eval()
    thresholds = [float(t) for t in payload.get("thresholds", [0.5] * model_config.num_classes)]
    metrics = payload.get("metrics", {})
    return model, audio_config, model_config, thresholds, metrics
