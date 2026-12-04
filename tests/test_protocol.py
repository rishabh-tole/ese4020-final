"""Held-out split, its access guard, and the oracle relabeling."""

from __future__ import annotations

import argparse

import numpy as np
import pytest

from slotcourse.data import dataset
from slotcourse.evaluate import _guard_heldout
from slotcourse.metrics import mbo_v
from slotcourse.oracle import relabel_video


def _write_split(tmp_path, stem: str, n: int) -> None:
    np.save(tmp_path / f"{stem}_video.npy", np.zeros((n, 2, 4, 4, 3), np.uint8))
    np.save(tmp_path / f"{stem}_seg.npy", np.zeros((n, 2, 4, 4), np.uint8))


def test_heldout_split_reads_its_own_file(tmp_path):
    _write_split(tmp_path, "train", 20)
    _write_split(tmp_path, "heldout", 7)
    held = dataset.load_split("heldout", data_dir=tmp_path)
    assert len(held) == 7
    assert held.video.shape[0] == 7


def test_train_val_split_disjoint_and_unchanged(tmp_path):
    _write_split(tmp_path, "train", 20)
    train = dataset.load_split("train", data_dir=tmp_path)
    val = dataset.load_split("val", data_dir=tmp_path)
    assert set(train.indices).isdisjoint(val.indices)
    assert len(train) + len(val) == 20


def _args(**kw) -> argparse.Namespace:
    base = {"final": False, "limit": None, "name": None, "run_dir": None, "method": "C1", "seed": 0, "overrides": []}
    return argparse.Namespace(**{**base, **kw})


def test_heldout_guard_requires_final():
    with pytest.raises(SystemExit):
        _guard_heldout(_args())


def test_heldout_guard_rejects_partial_runs():
    with pytest.raises(SystemExit):
        _guard_heldout(_args(final=True, limit=10))


def test_heldout_guard_logs_access(tmp_path, monkeypatch):
    import slotcourse.evaluate as ev

    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    _guard_heldout(_args(final=True))
    lines = (tmp_path / "heldout_access.log").read_text().splitlines()
    assert len(lines) == 1 and "\tC1\tseed0\t" in lines[0]
    with pytest.raises(SystemExit):  # the same rung and seed can never be scored twice
        _guard_heldout(_args(final=True))
    _guard_heldout(_args(final=True, seed=1))  # another seed is a different run


def test_oracle_links_permuted_perfect_segments():
    rng = np.random.default_rng(0)
    gt = rng.integers(0, 4, size=(5, 8, 8))
    gt[:, 0, 0] = 0  # make sure background is present
    perm_pred = np.stack([rng.permutation(10)[g] for g in gt])  # right segments, ids shuffled per frame
    assert mbo_v(gt, perm_pred) < 1.0
    assert mbo_v(gt, relabel_video(gt, perm_pred)) == pytest.approx(1.0)
