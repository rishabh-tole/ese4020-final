# Frozen protocol for the final run

Committed **before** the fresh held-out test set is scored. The commit hash of this file is
recorded in `results/heldout_access.log` by every held-out evaluation and cited in the paper.

## Question

On MOVi-A, does a course-built version of Slot-BERT's three ideas, a learned clustering bottleneck
(L1), slots carried across frames (L2), and masked bidirectional reasoning over time (L3, plus
the slot penalty in L4), raise video-level mean best overlap (**mBO-V**, 24 frames) above K-means,
the course baseline (C1)? Each idea counts as helping only if its rung raises test mBO-V over the
rung it builds on **and** the paired 95% bootstrap interval of that difference excludes zero.

## Primary and secondary comparisons (all paired, same videos, b − a)

- Primary: **L4 − C1** (course Slot-BERT vs course baseline) and **L4 − C3** (vs K-means with
  the same frame-to-frame linking idea, no learning).
- Per idea: L1 − C1 (learning), L2 − L1 (recurrence), L3 − L2 (masked BiGRU), L4 − L3 (penalty).
- Context: C3 − C1, C2 − C1, C3 − C1R (vs oracle linking), L2 − C3; every rung − C1.
- Secondary metrics: FG-ARI, mBO-F, FG-ARI-V. mBO-V vs evaluation length 6/12/24.

## Data

- train: 971 videos, val: 242 videos (official train shards 0–63, split by video, seed 4020).
- **heldout (primary test):** official train shards 480–511 (~600 videos), first downloaded
  for this run, never used for any choice. Scored once by `scripts/final.sh`.
- test (dev set): the 250 official validation videos. Seen in the first draft, so reported
  only as a secondary check.

## Settings fixed before scoring

- Every rung uses **K = 11** segments (at most 10 objects + background), fixed a priori.
- C1–C3 share features. PCA size *p* and position weight *w* are chosen by 5-fold CV inside
  the 971 training videos (scaler and PCA fitted on four folds, scored on the fifth), by C3's
  mean CV mBO-V. **Chosen: p = 3, w = 0.5** (C3 CV mBO-V 34.5 ± 0.5 over 5 folds; defaults p = 6,
  w = 1: 32.4 ± 0.3). Written to `configs/default.yaml` and `results/tuning/chosen.json`.
- K sensitivity (K ∈ {6, 8, 14} at the chosen p, w) is measured by the same CV inside the training
  videos only, never on a test set.
- Learned rungs (L1–L4): the configuration in `configs/default.yaml` (slot dim 32, Adam lr 1e-4,
  batch 8, 6-frame windows, 2,000 steps; L3/L4 mask ratio 0.3; L4 penalty λ = 0.1). Mask ratio
  and λ are fixed a priori, not tuned (compute budget); stated as a limitation.
- 2,000 steps was chosen earlier from an 8,000-step L2 run on the validation videos.

## Uncertainty

- 3 seeds for every rung (C2 is deterministic given its features; 1 run). Per-video scores are
  averaged over seeds; 95% percentile bootstrap over videos (1,000 resamples); paired bootstrap
  for differences. Per-seed mBO-V and its SD reported for every seeded rung.
- CV results reported as mean ± SD over the 5 folds.
