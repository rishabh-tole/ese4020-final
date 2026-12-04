"""Appendix figure: validation mBO-V of the 8,000-step L2 run (the evidence for 2,000 training steps)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
log = pd.read_csv(ROOT / "results/runs/L2-curve_seed0/log.csv").dropna(subset=["val_mbo_v"])
fig, ax = plt.subplots(figsize=(5, 2.8))
ax.plot(log["step"], 100 * log["val_mbo_v"], marker="o", color="#2B5FA8")
ax.axvline(2000, color="#B5531A", linestyle="--", linewidth=1)
ax.text(2100, 100 * log["val_mbo_v"].min() + 1, "2,000 steps (used)", color="#B5531A", fontsize=9)
ax.set_xlabel("training step", fontsize=11)
ax.set_ylabel("validation mBO-V ×100", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "paper/fig_curve.png", dpi=200)
