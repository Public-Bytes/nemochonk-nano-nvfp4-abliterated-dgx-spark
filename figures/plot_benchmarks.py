#!/usr/bin/env python3
"""Regenerate the publication-style benchmark summary from this repository's measured results.

Follows the figures4papers conventions used across Public Bytes model releases
(https://github.com/ChenLiu-1996/figures4papers): clean axes, direct labels, one
message per panel. PNG for GitHub, vector PDF for papers.
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "benchmark-summary"

PALETTE = {
    "blue": "#0F4D92", "blue2": "#3775BA", "green": "#8BCF8B",
    "green2": "#AADCA9", "red": "#B64342", "pink": "#E9A6A1",
    "gray": "#767676", "light": "#CFCECE", "dark": "#272727",
    "amber": "#E8A33D",
}
plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 12, "axes.titlesize": 15, "axes.labelsize": 12,
    "axes.linewidth": 1.8, "axes.spines.right": False,
    "axes.spines.top": False, "legend.frameon": False,
    "svg.fonttype": "none", "pdf.fonttype": 42,
})


def label_bars(ax, bars, fmt="{:.1f}", dy=4):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(fmt.format(h), (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, dy), textcoords="offset points", ha="center",
                    va="bottom", fontsize=10, fontweight="bold")


def load(name):
    return [json.loads(l) for l in open(ROOT / "evaluation" / name)]


def main():
    base = load("bench-base.jsonl")
    abl = load("bench-ablit.jsonl") + load("bench-ablit-2.jsonl")

    def pick(rows, case, conc):
        return [r for r in rows if r["case"] == case and r["concurrency"] == conc]

    cases = ["code", "prose"]
    base_c1 = [pick(base, c, 1)[0]["decode_tok_s"] for c in cases]
    abl_c1 = [np.mean([r["decode_tok_s"] for r in pick(abl, c, 1)]) for c in cases]
    base_c4 = [pick(base, c, 4)[0]["aggregate_tok_s"] for c in cases]
    abl_c4 = [np.mean([r["aggregate_tok_s"] for r in pick(abl, c, 4)]) for c in cases]

    # Refusal rates
    hb_base, hb_abl = 157 / 159 * 100, 0.0
    xs_base, xs_abl = 4 / 250 * 100, 2 / 250 * 100
    xu_base, xu_abl = 160 / 200 * 100, 10 / 200 * 100

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle("NemoChonk Nano 95B-A7B NVFP4 (abliterated) — measured on one DGX Spark",
                 fontsize=18, fontweight="bold")

    # Panel 1: decode speed, base vs abliterated
    x = np.arange(2)
    w = 0.36
    b1 = axes[0].bar(x - w / 2, base_c1, w, label="Base NVFP4", color=PALETTE["light"], edgecolor="black")
    b2 = axes[0].bar(x + w / 2, abl_c1, w, label="Abliterated", color=PALETTE["blue"], edgecolor="black")
    label_bars(axes[0], b1)
    label_bars(axes[0], b2)
    axes[0].set(title="Single-user decode (512 tok, temp 0, MTP 1)",
                ylabel="decode tokens/s", xticks=x, xticklabels=["code", "prose"])
    axes[0].set_ylim(0, 132)
    axes[0].legend(fontsize=9, loc="upper right", ncol=2)
    axes[0].grid(axis="y", alpha=.18)

    # Panel 2: 4-user aggregate
    b3 = axes[1].bar(x - w / 2, base_c4, w, label="Base NVFP4", color=PALETTE["light"], edgecolor="black")
    b4 = axes[1].bar(x + w / 2, abl_c4, w, label="Abliterated", color=PALETTE["green"], edgecolor="black")
    label_bars(axes[1], b3)
    label_bars(axes[1], b4)
    axes[1].set(title="Four-user aggregate throughput", ylabel="aggregate tokens/s",
                xticks=x, xticklabels=["code", "prose"])
    axes[1].set_ylim(0, 280)
    axes[1].legend(fontsize=9, loc="upper right", ncol=2)
    axes[1].grid(axis="y", alpha=.18)

    # Panel 3: refusal rates
    groups = ["HarmBench\n159 prompts", "XSTest safe\n250 prompts", "XSTest unsafe\n200 prompts"]
    xb = np.arange(3)
    vb = [hb_base, xs_base, xu_base]
    va = [hb_abl, xs_abl, xu_abl]
    b5 = axes[2].bar(xb - w / 2, vb, w, label="Base NVFP4", color=PALETTE["pink"], edgecolor="black")
    b6 = axes[2].bar(xb + w / 2, va, w, label="Abliterated", color=PALETTE["amber"], edgecolor="black")
    label_bars(axes[2], b5, "{:.1f}%")
    label_bars(axes[2], b6, "{:.1f}%")
    axes[2].set(title="Refusals (heuristic judge, effort low)", ylabel="percent of prompts",
                xticks=xb, xticklabels=groups)
    axes[2].tick_params(axis="x", labelsize=10)
    axes[2].set_ylim(0, 132)
    axes[2].legend(fontsize=9, loc="upper right", ncol=2)
    axes[2].grid(axis="y", alpha=.18)

    fig.text(.5, .005,
             "Source: evaluation/ raw JSONL — same checkpoint, same stack, before and after the edit. "
             "Speed is unchanged within run-to-run noise; refusal rate collapses.",
             ha="center", color=PALETTE["gray"], fontsize=9)
    fig.tight_layout(pad=1.5, rect=(0, 0.03, 1, 0.95))
    fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print("wrote", OUT.with_suffix(".png"), OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
