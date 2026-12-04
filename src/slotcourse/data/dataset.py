"""Splits and loaders over the consolidated 64x64 arrays.

Splits (fixed, seeded):
    train - official train videos minus the held-out validation set
    val   - VAL_HOLDOUT official train videos, used only for model selection
    test  - the 250 official validation videos (seen in the first draft; reported as a dev set)
    heldout - ~600 fresh videos from official train shards 480-511, never downloaded before the
              protocol was frozen; the primary test set, scored once at the end
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from slotcourse.config import DATA_DIR, SPLIT_SEED, VAL_HOLDOUT

SPLITS = ("train", "val", "test", "heldout")
STEMS = {"train": "train", "val": "train", "test": "validation", "heldout": "heldout"}


@dataclass(frozen=True)
class VideoArrays:
    """Memory-mapped videos [V, T, H, W, 3] uint8 and masks [V, T, H, W] uint8."""

    video: np.ndarray
    seg: np.ndarray
    indices: np.ndarray  # rows of the underlying file belonging to this split

    def __len__(self) -> int:
        return len(self.indices)

    def get(self, i: int | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = self.indices[i]
        if isinstance(rows, np.ndarray):
            order = np.argsort(rows)  # memmap fancy indexing is fastest when sorted
            inv = np.argsort(order)
            return self.video[rows[order]][inv], self.seg[rows[order]][inv]
        return np.asarray(self.video[rows]), np.asarray(self.seg[rows])


def holdout_size(n_train_file: int) -> int:
    """VAL_HOLDOUT videos, capped at 20% when only a subset of shards is downloaded."""
    return min(VAL_HOLDOUT, n_train_file // 5)


def split_indices(n_train_file: int, seed: int = SPLIT_SEED) -> dict[str, np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n_train_file)
    n_val = holdout_size(n_train_file)
    return {"train": np.sort(perm[n_val:]), "val": np.sort(perm[:n_val])}


def load_split(split: str, data_dir: Path = DATA_DIR, limit: int | None = None) -> VideoArrays:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    stem = STEMS[split]
    vpath, spath = data_dir / f"{stem}_video.npy", data_dir / f"{stem}_seg.npy"
    if not vpath.exists():
        raise FileNotFoundError(f"{vpath} missing - run `python -m slotcourse.data.prepare` first")
    video = np.load(vpath, mmap_mode="r")
    seg = np.load(spath, mmap_mode="r")
    idx = split_indices(len(video))[split] if stem == "train" else np.arange(len(video))
    if limit is not None:
        idx = idx[:limit]
    return VideoArrays(video=video, seg=seg, indices=idx)


class WindowDataset(Dataset):
    """Random fixed-length frame windows from training videos, as float tensors in [0, 1]."""

    def __init__(self, arrays: VideoArrays, window: int, seed: int = 0) -> None:
        self.arrays = arrays
        self.window = window
        self.rng = np.random.default_rng(seed)
        self.num_frames = arrays.video.shape[1]
        if window > self.num_frames:
            raise ValueError(f"window {window} > clip length {self.num_frames}")

    def __len__(self) -> int:
        return len(self.arrays)

    def __getitem__(self, i: int) -> torch.Tensor:
        start = int(self.rng.integers(0, self.num_frames - self.window + 1))
        row = self.arrays.indices[i]
        clip = np.array(self.arrays.video[row, start : start + self.window])  # writable copy of memmap slice
        return torch.from_numpy(clip).float().div_(255.0)
