"""Dataset manifest building, source-level splitting, and synthetic multi-label mixing."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from drum_classifier.audio import (
    LogMelExtractor,
    load_audio,
    normalize_peak,
    trim_leading_silence,
)
from drum_classifier.config import (
    DEFAULT_CLASSES,
    DEFAULT_LABEL_KEYWORDS,
    AudioConfig,
    MixerConfig,
)

AUDIO_EXTENSIONS = (".wav", ".flac", ".aif", ".aiff", ".ogg")


def infer_label(
    path: str | Path,
    label_keywords: dict[str, str] | None = None,
    match_parent: bool = True,
) -> str | None:
    """Infer a canonical drum label from filename (and optionally parent folder name)."""
    keywords = label_keywords or DEFAULT_LABEL_KEYWORDS
    # Match longer/more specific keywords first.
    ordered = sorted(keywords.items(), key=lambda kv: len(kv[0]), reverse=True)

    p = Path(path)
    filename = p.name.lower()
    for kw, label in ordered:
        if kw.lower() in filename:
            return label

    if match_parent and p.parent.name:
        parent = p.parent.name.lower()
        for kw, label in ordered:
            if kw.lower() in parent:
                return label

    return None


def build_manifest(
    root_dir: str | Path,
    classes: Sequence[str] = DEFAULT_CLASSES,
    label_keywords: dict[str, str] | None = None,
    extensions: tuple[str, ...] = AUDIO_EXTENSIONS,
    match_parent: bool = True,
) -> pd.DataFrame:
    """Scan ``root_dir`` for single-hit audio files and return a manifest DataFrame."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Sample directory does not exist: {root}")

    allowed = set(classes)
    rows: list[dict[str, str]] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        label = infer_label(path, label_keywords=label_keywords, match_parent=match_parent)
        if label is None or label not in allowed:
            continue
        rows.append({"filepath": str(path.resolve()), "label": label})

    return pd.DataFrame(rows, columns=["filepath", "label"])


def split_manifest(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split raw one-shot manifest into train/val/test BEFORE mixing to prevent leakage."""
    if df.empty:
        raise ValueError("Cannot split an empty manifest DataFrame.")
    if val_ratio < 0 or test_ratio < 0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError("val_ratio + test_ratio must be in [0, 1).")

    def _safe_split(
        frame: pd.DataFrame, holdout_size: float, split_seed: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if holdout_size <= 0 or len(frame) < 2:
            return frame.reset_index(drop=True), frame.iloc[0:0].copy()
        counts = frame["label"].value_counts()
        can_stratify = (
            len(counts) > 1
            and int(counts.min()) >= 2
            and int(round(len(frame) * holdout_size)) >= len(counts)
        )
        strat = frame["label"] if can_stratify else None
        left, right = train_test_split(
            frame, test_size=holdout_size, stratify=strat, random_state=split_seed
        )
        return left.reset_index(drop=True), right.reset_index(drop=True)

    holdout = val_ratio + test_ratio
    train_df, temp_df = _safe_split(df, holdout, seed)
    if temp_df.empty or test_ratio == 0:
        return train_df, temp_df, df.iloc[0:0].copy()
    if val_ratio == 0:
        return train_df, df.iloc[0:0].copy(), temp_df

    rel_test = test_ratio / holdout
    val_df, test_df = _safe_split(temp_df, rel_test, seed + 1)
    return train_df, val_df, test_df


class SyntheticDrumMixDataset(Dataset):
    """PyTorch Dataset synthesizing multi-label drum slices from one-shot recordings."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        classes: Sequence[str] = DEFAULT_CLASSES,
        audio_config: AudioConfig | None = None,
        mixer_config: MixerConfig | None = None,
        num_samples: int = 2000,
        seed: int = 42,
        deterministic: bool = False,
        preload: bool = True,
    ) -> None:
        if manifest_df.empty:
            raise ValueError("manifest_df cannot be empty.")

        self.classes = tuple(classes)
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.audio_config = audio_config or AudioConfig()
        self.mixer_config = mixer_config or MixerConfig()
        self.extractor = LogMelExtractor(self.audio_config)
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.deterministic = deterministic
        self.preload = preload
        self._rng = np.random.default_rng(self.seed)

        self.pools: dict[str, list[str]] = {c: [] for c in self.classes}
        for row in manifest_df.itertuples(index=False):
            if row.label in self.pools:
                self.pools[row.label].append(str(row.filepath))

        self.available_classes = [c for c, files in self.pools.items() if files]
        if not self.available_classes:
            raise ValueError(
                f"No files in manifest matched target classes {self.classes}."
            )

        self._cache: dict[str, np.ndarray] = {}
        if self.preload:
            for cls_name in self.available_classes:
                for path in self.pools[cls_name]:
                    self._cache[path] = self._load_one_shot(path)

    def _load_one_shot(self, filepath: str) -> np.ndarray:
        if filepath in self._cache:
            return self._cache[filepath]
        y = load_audio(filepath, target_sr=self.audio_config.sample_rate)
        if self.mixer_config.trim_one_shots:
            y = trim_leading_silence(y, top_db=self.mixer_config.trim_top_db)
        y = normalize_peak(
            y, silence_peak_threshold=self.audio_config.silence_peak_threshold
        )
        if self.preload:
            self._cache[filepath] = y
        return y

    def __len__(self) -> int:
        return self.num_samples

    def _get_rng(self, idx: int) -> np.random.Generator:
        if self.deterministic:
            return np.random.default_rng(self.seed + idx * 1009)
        return self._rng

    def synthesize_slice(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(waveform, multi_hot_labels)`` for a single synthetic drum slice."""
        rng = self._get_rng(idx)
        mcfg = self.mixer_config
        acfg = self.audio_config
        slice_len = acfg.num_samples

        target = np.zeros(len(self.classes), dtype=np.float32)
        mix = np.zeros(slice_len, dtype=np.float32)

        # Decide how many simultaneous drum hits appear in this slice.
        if rng.random() < mcfg.silence_prob:
            n_hits = 0
        else:
            hi = min(mcfg.max_hits, len(self.available_classes))
            lo = min(mcfg.min_hits, hi)
            n_hits = int(rng.integers(lo, hi + 1))

        if n_hits > 0:
            if mcfg.balance_classes:
                chosen_classes = rng.choice(
                    self.available_classes, size=n_hits, replace=False
                )
            else:
                weights = np.array(
                    [len(self.pools[c]) for c in self.available_classes], dtype=np.float64
                )
                weights /= weights.sum()
                chosen_classes = rng.choice(
                    self.available_classes, size=n_hits, replace=False, p=weights
                )

            max_jitter = int(
                round((mcfg.max_onset_jitter_ms / 1000.0) * acfg.sample_rate)
            )
            max_jitter = max(0, min(max_jitter, slice_len // 2))

            for cls_name in chosen_classes:
                files = self.pools[str(cls_name)]
                chosen_path = files[int(rng.integers(0, len(files)))]
                hit = self._load_one_shot(chosen_path)

                gain_db = float(rng.uniform(mcfg.min_gain_db, mcfg.max_gain_db))
                gain = 10.0 ** (gain_db / 20.0)
                offset = int(rng.integers(0, max_jitter + 1)) if max_jitter > 0 else 0

                shifted = np.zeros(slice_len, dtype=np.float32)
                avail = slice_len - offset
                take = min(len(hit), avail)
                if take > 0:
                    shifted[offset : offset + take] = hit[:take] * gain
                mix += shifted
                target[self.class_to_idx[str(cls_name)]] = 1.0

        if rng.random() < mcfg.noise_prob and mcfg.max_noise_std > 0:
            noise_std = float(rng.uniform(1e-4, mcfg.max_noise_std))
            mix += rng.normal(0.0, noise_std, size=slice_len).astype(np.float32)

        peak = float(np.max(np.abs(mix)))
        if peak > 0.99:
            mix = (mix * (0.99 / peak)).astype(np.float32)

        return mix, target

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        mix, target = self.synthesize_slice(idx)
        mel = self.extractor.waveform_to_log_mel(mix, normalize=True)
        return mel, torch.from_numpy(target)


class MultiLabelManifestDataset(Dataset):
    """Dataset for pre-labeled multi-label audio clips listed in a CSV manifest.

    Expected CSV columns: ``filepath`` plus one binary (0/1) column per class name.
    """

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        classes: Sequence[str] = DEFAULT_CLASSES,
        audio_config: AudioConfig | None = None,
    ) -> None:
        self.classes = tuple(classes)
        missing = [c for c in ["filepath", *self.classes] if c not in manifest_df.columns]
        if missing:
            raise ValueError(f"Manifest is missing required columns: {missing}")

        self.df = manifest_df.reset_index(drop=True)
        self.extractor = LogMelExtractor(audio_config or AudioConfig())

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        mel = self.extractor.extract(str(row["filepath"]))
        labels = torch.tensor(
            [float(row[c]) for c in self.classes], dtype=torch.float32
        )
        return mel, labels


def main_build_manifest(argv: Sequence[str] | None = None) -> None:
    """CLI entry point to scan a folder of one-shot drum samples into a manifest CSV."""
    parser = argparse.ArgumentParser(
        description="Build a single-hit drum sample manifest CSV from a folder of audio files."
    )
    parser.add_argument("--data-dir", required=True, help="Root folder containing drum one-shots.")
    parser.add_argument(
        "--output", default="data/manifest.csv", help="Output CSV path."
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=list(DEFAULT_CLASSES),
        help="Target drum classes to include.",
    )
    args = parser.parse_args(argv)

    df = build_manifest(args.data_dir, classes=args.classes)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"Saved {len(df)} samples to {out}")
    if not df.empty:
        print(df["label"].value_counts().to_string())
