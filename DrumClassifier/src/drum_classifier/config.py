"""Central configuration dataclasses and defaults for drum classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

DEFAULT_CLASSES: tuple[str, ...] = ("kick", "snare", "hi-hat", "clap")

# Ordered from more specific phrases to shorter tokens so substring matching
# avoids ambiguous hits where possible.
DEFAULT_LABEL_KEYWORDS: dict[str, str] = {
    "bass drum": "kick",
    "bassdrum": "kick",
    "kick": "kick",
    "snare": "snare",
    "snr": "snare",
    "clap": "clap",
    "hi-hat": "hi-hat",
    "hihat": "hi-hat",
    "hat": "hi-hat",
}


@dataclass(frozen=True)
class AudioConfig:
    """Parameters controlling audio loading, slicing, and Log-Mel extraction."""

    sample_rate: int = 22050
    slice_duration: float = 0.5
    n_fft: int = 1024
    hop_length: int = 256
    n_mels: int = 64
    f_min: float = 20.0
    f_max: float | None = 11025.0
    top_db: float = 80.0
    silence_peak_threshold: float = 1e-4

    @property
    def num_samples(self) -> int:
        return int(round(self.sample_rate * self.slice_duration))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioConfig:
        return cls(**data)


@dataclass(frozen=True)
class MixerConfig:
    """Parameters controlling synthetic multi-label drum slice generation."""

    min_hits: int = 1
    max_hits: int = 3
    silence_prob: float = 0.05
    min_gain_db: float = -9.0
    max_gain_db: float = 0.0
    max_onset_jitter_ms: float = 40.0
    noise_prob: float = 0.3
    max_noise_std: float = 0.008
    trim_one_shots: bool = True
    trim_top_db: float = 40.0
    balance_classes: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MixerConfig:
        return cls(**data)


@dataclass(frozen=True)
class ModelConfig:
    """Architecture configuration for the multi-label drum CNN."""

    classes: tuple[str, ...] = DEFAULT_CLASSES
    channels: tuple[int, ...] = (32, 64, 128, 128)
    dropout: float = 0.25

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["classes"] = list(self.classes)
        data["channels"] = list(self.channels)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        return cls(
            classes=tuple(data["classes"]),
            channels=tuple(data["channels"]),
            dropout=float(data.get("dropout", 0.25)),
        )


@dataclass
class TrainConfig:
    """Hyperparameters for training and splitting datasets."""

    epochs: int = 25
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    train_samples_per_epoch: int = 4000
    val_samples: int = 800
    test_samples: int = 800
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    num_workers: int = 0
    use_pos_weight: bool = True
    patience: int = 7
    label_keywords: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_LABEL_KEYWORDS)
    )
