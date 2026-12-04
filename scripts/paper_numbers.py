"""Write LaTeX macros and tables for the paper straight from the score files (no hand-copied numbers).

    uv run python scripts/paper_numbers.py            # heldout (primary) + test (dev) + CV macros

Outputs in paper/: numbers_<split>.tex (macros), table_<split>.tex (results + differences), cv.tex.
Macro names: \\R{split}{method}{metric} interval, \\M{split}{method}{metric} mean,
\\D{split}{a}{b}{metric} paired difference b - a, \\S{split}{method} per-seed mBO-V and SD.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from slotcourse.bootstrap import bootstrap_ci, paired_diff_ci
from slotcourse.config import RESULTS_DIR
from slotcourse.report import RUNGS, load_scores

OUT = Path(__file__).resolve().parents[1] / "paper"
METRICS = ("fg_ari", "mbo_f", "mbo_v", "fg_ari_v")
ROWS = [("C1", "C1 K-means (baseline)"), ("C1R", "C1R oracle-linked C1$^\\dagger$"), ("C2", "C2 Ward"),
        ("C3", "C3 Temporal K-means"), ("L1", "L1 Slot AE"), ("L2", "L2 + recurrence"),
        ("L3", "L3 + masked BiGRU"), ("L4", "L4 + slot penalty")]
SPLIT_TEXT = {"heldout": "fresh held-out test set", "test": "dev set (official validation, seen in the first draft)"}


def tex(s: str) -> str:
    return s.replace("-", "$-$")


def define(name: str, value: str) -> str:
    return f"\\expandafter\\def\\csname {name}\\endcsname{{{value}}}"


def split_macros(split: str, scores: dict, metas: dict) -> list[str]:
    lines = [define(f"n@{split}", str(len(next(iter(scores.values())) ["mbo_v_L24"])))]
    for m in scores:
        for k in METRICS:
            ci = bootstrap_ci(scores[m][f"{k}_L24"])
            lines.append(define(f"r@{split}@{m}@{k}", tex(ci.fmt())))
            lines.append(define(f"m@{split}@{m}@{k}", f"{100 * ci.mean:.1f}"))
        seeds = sorted(100 * r["means"]["mbo_v_L24"] for r in metas[m])
        if len(seeds) > 1:
            lines.append(define(f"s@{split}@{m}", f"{', '.join(f'{v:.1f}' for v in seeds)} (SD {np.std(seeds, ddof=1):.1f})"))
            lines.append(define(f"sd@{split}@{m}", f"{np.std(seeds, ddof=1):.1f}"))
    for a, b in RUNGS:
        if a in scores and b in scores:
            for k in METRICS:
                ci = paired_diff_ci(scores[a][f"{k}_L24"], scores[b][f"{k}_L24"])
                lines.append(define(f"d@{split}@{a}@{b}@{k}", tex(ci.fmt())))
                lines.append(define(f"x@{split}@{a}@{b}@{k}", "yes" if ci.excludes_zero() else "no"))
    return lines


def split_table(split: str, scores: dict, metas: dict) -> str:
    n = len(next(iter(scores.values()))["mbo_v_L24"])
    body = []
    for m, label in ROWS:
        if m not in scores:
            continue
        runs = metas[m]
        cells = [tex(bootstrap_ci(scores[m][f"{k}_L24"]).fmt()) for k in METRICS]
        params = runs[0].get("params", 0)
        minutes = np.mean([r.get("train_minutes", 0) + r["eval_minutes"] for r in runs])
        cost = f"{params / 1000:.0f}k / {minutes:.1f}" if params else f"0 / {minutes:.1f}"
        body.append(f"{label} & " + " & ".join(cells) + f" & {cost} \\\\")
    diffs = []
    for a, b in RUNGS:
        if a in scores and b in scores:
            cells = []
            for k in METRICS:
                ci = paired_diff_ci(scores[a][f"{k}_L24"], scores[b][f"{k}_L24"])
                cells.append(tex(ci.fmt()) + ("$^*$" if ci.excludes_zero() else ""))
            if (a, b) == ("C3", "L2"):
                diffs.append("\\midrule")
            diffs.append(f"{b} $-$ {a} & " + " & ".join(cells) + " \\\\")
    return rf"""\begin{{table}}[t]
\caption{{Results on the {SPLIT_TEXT[split]} ({n} MOVi-A videos, 24 frames). Scores $\times100$, mean [95\% bootstrap
interval over videos, 1,000 resamples]; every rung is run with 3 seeds and per-video scores are averaged over seeds
(C2 is deterministic given the features). All rungs use $K{{=}}11$ segments. $^\dagger$Reference row that uses ground
truth to link frames. Cost: parameters / minutes per run (train + evaluation).}}
\label{{tab:results-{split}}}
\centering\footnotesize\setlength{{\tabcolsep}}{{3.3pt}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
Method & FG-ARI & mBO-F & \textbf{{mBO-V}} & FG-ARI-V & Cost \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\vspace{{6pt}}
\caption{{Paired bootstrap differences on the same {SPLIT_TEXT[split]} videos ($b - a$). Top block: every rung against
the C1 baseline; bottom blocks: each rung against the one it builds on, and the learned temporal rungs against C3.
$^*$: 95\% interval excludes zero.}}
\label{{tab:diffs-{split}}}
\resizebox{{\linewidth}}{{!}}{{\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
Difference & FG-ARI & mBO-F & \textbf{{mBO-V}} & FG-ARI-V \\
\midrule
{chr(10).join(diffs)}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""


def cv_macros() -> list[str]:
    paths = [RESULTS_DIR / "tuning" / f for f in ("clustering_cv_folds_k11.csv", "clustering_cv_folds_ksens.csv")]
    paths = [p for p in paths if p.exists()]
    if not paths:
        return []
    folds = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates(["fold", "method", "k", "pca", "pos_weight"])
    lines = []
    c3 = folds[folds.method == "C3"].groupby(["k", "pca", "pos_weight"])["mbo_v_L24"].agg(["mean", "std", "count"])
    for (k, pca, w), row in c3.iterrows():
        key = f"cv@{k}@{pca}@{w:g}"
        lines.append(define(key, f"{100 * row['mean']:.1f} $\\pm$ {100 * row['std']:.1f}"))
    return lines


def devcheck_macros() -> list[str]:
    """L4 trained on MPS vs on CPU (same seed), and L3, on the validation videos: rules out a device effect."""
    d = RESULTS_DIR / "scores" / "val"
    names = {"mps": "L4-mpscheck_seed0", "cpu": "L4-cpu_seed0", "l3": "L3-mps_seed0"}
    if not all((d / f"{n}.npz").exists() for n in names.values()):
        return []
    v = {k: np.load(d / f"{n}.npz")["mbo_v_L24"] for k, n in names.items()}
    lines = [define(f"dev@{k}", tex(bootstrap_ci(x).fmt())) for k, x in v.items()]
    lines.append(define("dev@n", str(len(v["mps"]))))
    lines.append(define("dev@mps@cpu", tex(paired_diff_ci(v["cpu"], v["mps"]).fmt())))
    lines.append(define("dev@l3@mps", tex(paired_diff_ci(v["l3"], v["mps"]).fmt())))
    return lines


def main() -> None:
    all_lines: list[str] = []
    for split in ("heldout", "test"):
        score_dir = RESULTS_DIR / "scores" / split
        if not score_dir.exists():
            continue
        scores, metas = load_scores(score_dir)
        if not scores:
            continue
        all_lines += split_macros(split, scores, metas)
        (OUT / f"table_{split}.tex").write_text(split_table(split, scores, metas))
    all_lines += cv_macros()
    all_lines += devcheck_macros()
    chosen = RESULTS_DIR / "tuning" / "chosen.json"
    if chosen.exists():
        for k, v in json.loads(chosen.read_text()).items():
            all_lines.append(define(f"chosen@{k}", str(v)))
    (OUT / "numbers.tex").write_text("\n".join(all_lines) + "\n")
    print(f"wrote {len(all_lines)} macros to {OUT / 'numbers.tex'}")  # noqa: T201


if __name__ == "__main__":
    main()
