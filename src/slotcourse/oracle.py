"""Oracle relabeling: the ceiling that linking frames alone can reach (reference row C1R).

C1 clusters each frame on its own, so its segment ids are arbitrary from frame to frame. Here
every frame's segments are matched one-to-one to the ground-truth ids of that frame (background
included) by the Hungarian algorithm on IoU, and each matched segment takes its object's id.
Unmatched segments get a fresh id that no other frame uses. The per-frame segments are unchanged,
so FG-ARI and mBO-F equal C1's; only the ids across frames change. Any linking method that keeps
C1's per-frame segments and gives each track at most one segment per frame scores at most this.

Uses ground truth, so it is a reference row, never a competing method.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def relabel_frame(gt: np.ndarray, pred: np.ndarray, fresh_start: int) -> tuple[np.ndarray, int]:
    """Return relabeled pred for one frame and the next unused fresh id."""
    g = gt.astype(np.int64).ravel()
    p = pred.astype(np.int64).ravel()
    gt_ids, g_inv = np.unique(g, return_inverse=True)
    pr_ids, p_inv = np.unique(p, return_inverse=True)
    inter = np.zeros((len(gt_ids), len(pr_ids)), dtype=np.int64)
    np.add.at(inter, (g_inv, p_inv), 1)
    union = inter.sum(1, keepdims=True) + inter.sum(0, keepdims=True) - inter
    iou = inter / np.maximum(union, 1)
    rows, cols = linear_sum_assignment(-iou)
    mapping = np.full(len(pr_ids), -1, dtype=np.int64)
    for r, c in zip(rows, cols):
        if iou[r, c] > 0:
            mapping[c] = gt_ids[r]
    for c in np.nonzero(mapping < 0)[0]:
        mapping[c] = fresh_start
        fresh_start += 1
    return mapping[p_inv].reshape(pred.shape), fresh_start


def relabel_video(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """gt, pred: [T, H, W] -> pred with ids linked across frames by the oracle."""
    fresh = int(gt.max()) + 1
    out = np.empty(pred.shape, dtype=np.int32)
    for t in range(len(pred)):
        out[t], fresh = relabel_frame(gt[t], pred[t], fresh)
    return out
