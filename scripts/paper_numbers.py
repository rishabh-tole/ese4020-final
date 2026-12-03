"""Write paper/numbers.tex and paper/table.tex from results/scores/test."""

from pathlib import Path

import numpy as np

from slotcourse.bootstrap import bootstrap_ci, paired_diff_ci
from slotcourse.config import RESULTS_DIR
from slotcourse.report import load_scores

OUT = Path(__file__).resolve().parents[1] / "paper"
METRICS = ("fg_ari", "mbo_f", "mbo_v", "fg_ari_v")
ROWS = [("C1", "C1 K-means (baseline)"), ("C1R", "C1R oracle-linked C1$^\\dagger$"), ("C2", "C2 Ward"),
        ("C3", "C3 Temporal K-means"), ("L1", "L1 Slot AE"), ("L2", "L2 + recurrence")]
DIFFS = [("C1", "C2"), ("C1", "C3"), ("C3", "C1R"), ("C1", "L1"), ("L1", "L2"), ("C3", "L2")]


def tex(s: str) -> str:
    return s.replace("-", "$-$")


scores, metas = load_scores(RESULTS_DIR / "scores" / "test")
lines = []
for m in scores:
    for k in METRICS:
        ci = bootstrap_ci(scores[m][f"{k}_L24"])
        lines.append(f"\\expandafter\\def\\csname r@{m}@{k}\\endcsname{{{tex(ci.fmt())}}}")
        lines.append(f"\\expandafter\\def\\csname m@{m}@{k}\\endcsname{{{100 * ci.mean:.1f}}}")
    if len(metas[m]) > 1:
        seeds = sorted(100 * r["means"]["mbo_v_L24"] for r in metas[m])
        lines.append(f"\\expandafter\\def\\csname s@{m}\\endcsname{{{', '.join(f'{v:.1f}' for v in seeds)} "
                     f"(SD {np.std(seeds, ddof=1):.1f})}}")
for a, b in DIFFS:
    if a in scores and b in scores:
        for k in METRICS:
            ci = paired_diff_ci(scores[a][f"{k}_L24"], scores[b][f"{k}_L24"])
            star = "" if ci.excludes_zero() else " (tie)"
            lines.append(f"\\expandafter\\def\\csname d@{a}@{b}@{k}\\endcsname{{{tex(ci.fmt(digits=1))}{star}}}")
(OUT / "numbers.tex").write_text("\n".join(lines) + "\n")

body = []
for m, label in ROWS:
    if m not in scores:
        continue
    runs = metas[m]
    cells = [tex(bootstrap_ci(scores[m][f"{k}_L24"]).fmt()) for k in METRICS]
    params = runs[0].get("params", 0)
    minutes = np.mean([r.get("train_minutes", 0) + r["eval_minutes"] for r in runs])
    cost = f"{params / 1000:.0f}k / {minutes:.1f}" if params else f"0 / {minutes:.1f}"
    seeds = f" ({len(runs)})" if m.startswith("L") else ""
    body.append(f"{label}{seeds} & " + " & ".join(cells) + f" & {cost} \\\\")
diff_rows = []
for a, b in DIFFS:
    if a in scores and b in scores:
        cells = []
        for k in METRICS:
            ci = paired_diff_ci(scores[a][f"{k}_L24"], scores[b][f"{k}_L24"])
            cells.append(tex(ci.fmt()) + ("$^*$" if ci.excludes_zero() else ""))
        diff_rows.append(f"{b} $-$ {a} & " + " & ".join(cells) + " \\\\")

table = r"""\begin{table}[t]
\caption{Test results (250 MOVi-A videos, 24 frames). Scores $\times100$, mean [95\%% bootstrap interval over videos,
1,000 resamples]. Learned rungs: per-video scores averaged over the number of seeds in parentheses. C1--C3 use the
CV-tuned setting ($K{=}14$, 3 PCA components, position weight 0.5); L1, L2 use $K{=}11$, 2,000 steps.
$^\dagger$Reference row that uses ground truth to link frames. Cost: parameters / minutes per run (train + eval).}
\label{tab:results}
\centering\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
Method & FG-ARI & mBO-F & \textbf{mBO-V} & FG-ARI-V & Cost \\
\midrule
%s
\bottomrule
\end{tabular}
\vspace{6pt}
\caption{Paired bootstrap differences (row method minus the method it builds on) on the same test videos.
$^*$: 95\%% interval excludes zero.}
\label{tab:diffs}
\begin{tabular}{@{}lcccc@{}}
\toprule
Difference & FG-ARI & mBO-F & \textbf{mBO-V} & FG-ARI-V \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % ("\n".join(body), "\n".join(diff_rows))
(OUT / "table.tex").write_text(table)
print((OUT / "table.tex").read_text())
