"""One-dot-per-participant strip of the G2 primary outcome (Dice gain per minute, with - without heatmap).

Made 2026-11-24 for the presentation slide from the locked n = 4 results; same numbers as
results/study_kits/study_participants.csv. Wide and short (3.24 x 0.72 in) so it fits under a slide bullet.

Usage: uv run python scripts/plot_study_diff_strip.py
       [--participants results/study_kits/study_participants.csv]
       [--out results/study_kits/figures/study_gain_per_min_diff_strip.png]
"""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participants", type=Path, default=Path("results/study_kits/study_participants.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/study_kits/figures/study_gain_per_min_diff_strip.png"))
    args = parser.parse_args()
    d = pd.read_csv(args.participants).gain_per_min_diff.to_numpy()
    fig, ax = plt.subplots(figsize=(3.24, 0.72), dpi=400)
    ax.axvline(0, color="0.55", lw=0.8, zorder=1)
    ax.scatter(d, [0] * len(d), s=22, color="#3d5a98", zorder=3, clip_on=False)
    ax.set_xlim(-0.018, 0.006 if d.max() < 0.006 else d.max() + 0.002)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", labelsize=5.5, length=2, pad=1)
    if d.max() < 0.006:
        ax.set_xticks([-0.015, -0.01, -0.005, 0, 0.005])
        ax.set_xticklabels(["−0.015", "−0.010", "−0.005", "0", "+0.005"])
    ax.set_xlabel(f"Dice gain/min, with − without heatmap (one dot per participant, n = {len(d)})",
                  fontsize=5.5, labelpad=1.5)
    ax.text(0.0002, 0.32, "better with heatmap →", fontsize=5, color="0.35", ha="left", va="center")
    ax.text(-0.0002, 0.32, "← worse with heatmap", fontsize=5, color="0.35", ha="right", va="center")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.42)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=400)
    print(args.out, d.round(4))


if __name__ == "__main__":
    main()
