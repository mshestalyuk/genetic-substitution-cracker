"""Generate matplotlib benchmark figures from data/benchmarks/*.csv and *.json.

Figures saved to data/benchmarks/plots/:
  1. 01_ngrams_and_baselines.png — n=1..4 GA vs hill-climb vs lab1 baselines at L=25/100/500
                                   + per-generation convergence curves at L=500.
  2. 02_fitness_gap_diagnostics.png — best_fitness - true_fitness vs accuracy (separates
                                      search failure from model/identifiability failure).
  3. 03_length_sweep.png — accuracy & >95% solve rate & alphabet coverage across L=25..1000.
  4. 04_crossover_comparison.png — OX vs PMX vs mutation-only (single-try solve rate,
                                   accuracy distributions, and convergence curves).
  5. 05_hyperparameter_sweeps.png — cxpb/mutpb (OX & PMX), swap_prob (indpb), tournament_size,
                                    and fixed-budget (pop, gen, tries) allocation.
  6. 06_affine_vs_monoalphabetic.png — lab1 affine brute-force & freq-rank vs GA/HC on
                                       affine-encrypted vs monoalphabetic ciphertexts.

Usage:
    python3 plot_benchmarks.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path("data/benchmarks")
PLOT_DIR = DATA_DIR / "plots"

# Consistent, colorblind-friendly palette (Okabe-Ito inspired)
PALETTE = {
    "ga_n1": "#999999",
    "ga_n2": "#56B4E9",
    "ga_n3": "#E69F00",
    "ga_n4": "#0072B2",
    "hill_climb": "#009E73",
    "lab1_freq": "#D55E00",
    "lab1_affine": "#CC79A7",
    "ox": "#0072B2",
    "pmx": "#E69F00",
    "mut_only": "#009E73",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.fontsize": 8.5,
        }
    )


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mean_curve(entries: list[dict], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack per-try curves into mean and interquartile range arrays."""
    rows = []
    for e in entries:
        for c in e["curves"]:
            rows.append(c[key])
    arr = np.array(rows, dtype=float)
    gens = np.arange(arr.shape[1])
    return gens, arr.mean(axis=0), np.std(arr, axis=0)


# ---------------------------------------------------------------------------
# Figure 1: n-grams & baselines at L = 25 / 100 / 500 + convergence curves
# ---------------------------------------------------------------------------

def plot_ngrams_and_baselines() -> None:
    df = pd.read_csv(DATA_DIR / "exp1_ngrams.csv")
    curves = json.loads((DATA_DIR / "exp1_ngrams_curves.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

    # Panel A: Grouped bar chart of mean accuracy (with IQR/std error bars) across L=25,100,500
    ax_a = fig.add_subplot(gs[0, :])
    methods = [
        ("lab1_freq_rank", "lab1 freq-rank", PALETTE["lab1_freq"]),
        ("lab1_affine_bf", "lab1 affine BF", PALETTE["lab1_affine"]),
        ("hill_climb_n4", "Hill climb (n=4)", PALETTE["hill_climb"]),
        ("ga_n1", "GA (n=1)", PALETTE["ga_n1"]),
        ("ga_n2", "GA (n=2)", PALETTE["ga_n2"]),
        ("ga_n3", "GA (n=3)", PALETTE["ga_n3"]),
        ("ga_n4", "GA (n=4, default)", PALETTE["ga_n4"]),
    ]
    lengths = [25, 100, 500]
    x = np.arange(len(lengths))
    width = 0.115
    for idx, (cfg, label, color) in enumerate(methods):
        means, stds, solved_labels = [], [], []
        for L in lengths:
            sub = df[(df["config"] == cfg) & (df["length"] == L)]
            means.append(sub["accuracy"].mean() * 100)
            stds.append(sub["accuracy"].std(ddof=1) * 100 if len(sub) > 1 else 0)
            solved_labels.append(f"{int(sub['solved_95'].sum())}/{len(sub)}")
        pos = x + (idx - (len(methods) - 1) / 2) * width
        bars = ax_a.bar(
            pos,
            means,
            width,
            color=color,
            label=label,
            edgecolor="white",
            linewidth=0.6,
            yerr=stds,
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "alpha": 0.8},
        )
        for b, m, s, sl in zip(bars, means, stds, solved_labels):
            if m >= 5:
                y_pos = min(110, m + s + 1.5)
                ax_a.text(
                    b.get_x() + b.get_width() / 2,
                    y_pos,
                    f"{m:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    rotation=90,
                )

    ax_a.axhline(95, color="#B22222", linestyle=":", linewidth=1.2, label="95% success criterion")
    ax_a.axhline(100 / 26, color="#555555", linestyle="--", linewidth=0.9, alpha=0.6, label="Random key (~3.8%)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([f"Short ({L} chars)" if L == 25 else (f"Medium ({L} chars)" if L == 100 else f"Long ({L} chars)") for L in lengths])
    ax_a.set_ylabel("Letter accuracy (%) — mean ± std")
    ax_a.set_ylim(0, 128)
    ax_a.set_title("A. Accuracy by N-gram Order vs. Baselines on Short / Medium / Long Monoalphabetic Ciphertexts (tries=6, n=8 paired runs)")
    ax_a.legend(ncol=5, loc="upper left")

    # Panel B: Per-generation accuracy convergence (L=500, n=1..4)
    ax_b = fig.add_subplot(gs[1, 0])
    for n, color in [(1, PALETTE["ga_n1"]), (2, PALETTE["ga_n2"]), (3, PALETTE["ga_n3"]), (4, PALETTE["ga_n4"])]:
        entries = [e for e in curves if e["n"] == n and e["length"] == 500]
        if not entries:
            continue
        gens, mean_acc, std_acc = mean_curve(entries, "accuracy")
        ax_b.plot(gens, mean_acc * 100, color=color, linewidth=2.0, label=f"n={n} (mean of {len(entries)*6} tries)")
        ax_b.fill_between(gens, (mean_acc - std_acc) * 100, np.minimum(100, (mean_acc + std_acc) * 100), color=color, alpha=0.14)
    ax_b.axhline(95, color="#B22222", linestyle=":", linewidth=1.1)
    ax_b.set_xlabel("Generation")
    ax_b.set_ylabel("Best-in-population accuracy (%)")
    ax_b.set_ylim(0, 105)
    ax_b.set_title("B. Per-Try Accuracy Convergence by N-gram Order (L=500)")
    ax_b.legend(loc="lower right")

    # Panel C: Per-generation relative fitness gap (normalized by true plaintext fitness)
    ax_c = fig.add_subplot(gs[1, 1])
    for n, color in [(1, PALETTE["ga_n1"]), (2, PALETTE["ga_n2"]), (3, PALETTE["ga_n3"]), (4, PALETTE["ga_n4"])]:
        entries = [e for e in curves if e["n"] == n and e["length"] == 500]
        if not entries:
            continue
        # Compute mean (best_fitness - true_fitness) per window
        diffs = []
        for e in entries:
            denom = e["length"] - n + 1
            for c in e["curves"]:
                diffs.append([(f - e["true_fitness"]) / denom for f in c["fitness"]])
        arr = np.array(diffs)
        gens = np.arange(arr.shape[1])
        ax_c.plot(gens, arr.mean(axis=0), color=color, linewidth=2.0, label=f"n={n}")
        ax_c.fill_between(gens, arr.mean(axis=0) - arr.std(axis=0), arr.mean(axis=0) + arr.std(axis=0), color=color, alpha=0.14)
    ax_c.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0, label="True plaintext fitness (gap = 0)")
    ax_c.set_xlabel("Generation")
    ax_c.set_ylabel("Δ log₁₀P per n-gram vs. true plaintext")
    ax_c.set_title("C. Fitness Convergence Relative to True Plaintext (L=500)")
    ax_c.legend(loc="lower right")

    fig.suptitle("Genetic Substitution Cracker — N-gram Order & Baseline Comparison (Polish Wolne Lektury)", fontsize=13.5, fontweight="bold")
    fig.savefig(PLOT_DIR / "01_ngrams_and_baselines.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Fitness-gap diagnostics (identifiability vs search failure)
# ---------------------------------------------------------------------------

def plot_fitness_gap_diagnostics() -> None:
    df = pd.read_csv(DATA_DIR / "exp1_ngrams.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True, sharey=True)

    for ax, L in zip(axes, [25, 100, 500]):
        for n, color, marker in [(1, PALETTE["ga_n1"], "o"), (2, PALETTE["ga_n2"], "s"), (3, PALETTE["ga_n3"], "^"), (4, PALETTE["ga_n4"], "D")]:
            sub = df[(df["config"] == f"ga_n{n}") & (df["length"] == L)]
            # Normalize fitness gap by number of n-grams
            x = sub["fitness_gap"] / (L - n + 1)
            y = sub["accuracy"] * 100
            ax.scatter(x, y, color=color, marker=marker, s=55, alpha=0.85, edgecolor="white", linewidth=0.5, label=f"n={n}")
        ax.axvline(0, color="#222222", linestyle="--", linewidth=1.0, label="Recovered = True score")
        ax.axhline(95, color="#B22222", linestyle=":", linewidth=1.0)
        ax.set_title(f"L = {L} characters")
        ax.set_xlabel("(Best − True) log₁₀P per n-gram")
        ax.set_ylim(-3, 105)
        if L == 25:
            ax.set_ylabel("Recovered letter accuracy (%)")
            ax.legend(loc="lower left", fontsize=8)
        ax.text(
            0.98, 0.04,
            "→ right of 0:\nmodel prefers\nWRONG text!",
            transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color="#666666",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.8),
        )

    fig.suptitle("Model Identifiability vs. Search Failure: Fitness Gap Relative to True Plaintext", fontsize=13, fontweight="bold")
    fig.savefig(PLOT_DIR / "02_fitness_gap_diagnostics.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Fine-grained ciphertext length sweep (L = 25 .. 1000)
# ---------------------------------------------------------------------------

def plot_length_sweep() -> None:
    df1 = pd.read_csv(DATA_DIR / "exp1_ngrams.csv")
    df2 = pd.read_csv(DATA_DIR / "exp2_lengths_extra.csv")
    df = pd.concat([df1, df2], ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), constrained_layout=True)

    series = [
        ("ga_n4", "GA (n=4, default)", PALETTE["ga_n4"], "o", "-"),
        ("ga_n3", "GA (n=3)", PALETTE["ga_n3"], "s", "-"),
        ("hill_climb_n4", "Hill climb (n=4)", PALETTE["hill_climb"], "^", "--"),
        ("lab1_freq_rank", "lab1 freq-rank", PALETTE["lab1_freq"], "v", "-."),
        ("lab1_affine_bf", "lab1 affine BF", PALETTE["lab1_affine"], "x", ":"),
    ]

    # Panel A: Mean accuracy vs length
    ax = axes[0]
    for cfg, label, color, marker, ls in series:
        sub = df[df["config"] == cfg]
        grp = sub.groupby("length")["accuracy"].agg(["mean", "std"]).sort_index()
        ax.plot(grp.index, grp["mean"] * 100, color=color, marker=marker, linestyle=ls, linewidth=1.9, markersize=6, label=label)
        if cfg in ("ga_n4", "ga_n3"):
            lo = np.maximum(0, (grp["mean"] - grp["std"]) * 100)
            hi = np.minimum(100, (grp["mean"] + grp["std"]) * 100)
            ax.fill_between(grp.index, lo, hi, color=color, alpha=0.12)
    ax.axhline(95, color="#B22222", linestyle=":", linewidth=1.1, label="95% criterion")
    for ref_L in (25, 100, 500):
        ax.axvline(ref_L, color="#888888", linestyle=":", linewidth=0.7, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 75, 100, 150, 200, 300, 500, 1000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.tick_params(axis="x", rotation=35)
    ax.set_xlabel("Ciphertext length (characters, log scale)")
    ax.set_ylabel("Mean letter accuracy (%) ± std")
    ax.set_ylim(-2, 106)
    ax.set_title("A. Letter Accuracy vs. Ciphertext Length")
    ax.legend(loc="center right", fontsize=7.5)

    # Panel B: >95% solve rate with Wilson 95% CI
    ax = axes[1]
    for cfg, label, color, marker, ls in series[:3]:
        sub = df[df["config"] == cfg]
        grp = sub.groupby("length")["solved_95"].agg(["sum", "count"]).sort_index()
        rates = grp["sum"] / grp["count"] * 100
        err_lo, err_hi = [], []
        for s, c in zip(grp["sum"], grp["count"]):
            lo, hi = wilson_ci(int(s), int(c))
            err_lo.append(max(0, (s / c - lo) * 100))
            err_hi.append(max(0, (hi - s / c) * 100))
        ax.errorbar(
            grp.index, rates, yerr=[err_lo, err_hi],
            color=color, marker=marker, linestyle=ls, linewidth=1.9, markersize=6,
            capsize=3, label=label,
        )
    for ref_L in (25, 100, 500):
        ax.axvline(ref_L, color="#888888", linestyle=":", linewidth=0.7, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 75, 100, 150, 200, 300, 500, 1000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.tick_params(axis="x", rotation=35)
    ax.set_xlabel("Ciphertext length (characters, log scale)")
    ax.set_ylabel("Runs achieving >95% accuracy (%)")
    ax.set_ylim(-5, 108)
    ax.set_title("B. Solve Rate (>95% Accuracy, Wilson 95% CI)")
    ax.legend(loc="lower right", fontsize=8)

    # Panel C: Unique letters observed vs alphabet size (26)
    ax = axes[2]
    uniq = df[df["config"] == "ga_n4"].groupby("length")["unique_letters"].agg(["mean", "min", "max"]).sort_index()
    ax.plot(uniq.index, uniq["mean"], color="#333333", marker="o", linewidth=2.0, label="Mean unique letters")
    ax.fill_between(uniq.index, uniq["min"], uniq["max"], color="#333333", alpha=0.15, label="Min–max across runs")
    ax.axhline(26, color="#0072B2", linestyle="--", linewidth=1.0, label="Full alphabet (26)")
    for ref_L in (25, 100, 500):
        ax.axvline(ref_L, color="#888888", linestyle=":", linewidth=0.7, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 75, 100, 150, 200, 300, 500, 1000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.tick_params(axis="x", rotation=35)
    ax.set_xlabel("Ciphertext length (characters, log scale)")
    ax.set_ylabel("Distinct letters in ciphertext")
    ax.set_ylim(0, 28)
    ax.set_title("C. Alphabet Coverage vs. Ciphertext Length")
    ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("Effect of Ciphertext Length on Cracking Performance (Are 25 / 100 / 500 Sensible?)", fontsize=13, fontweight="bold")
    fig.savefig(PLOT_DIR / "03_length_sweep.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Crossover comparison (OX vs PMX vs mutation-only)
# ---------------------------------------------------------------------------

def plot_crossover_comparison() -> None:
    df = pd.read_csv(DATA_DIR / "exp3_crossover.csv")
    curves = json.loads((DATA_DIR / "exp3_crossover_curves.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14.5, 5.1), constrained_layout=True)
    gs = fig.add_gridspec(1, 3)

    scenarios = [(4, 500, "n=4, L=500"), (3, 500, "n=3, L=500"), (4, 100, "n=4, L=100")]
    ops = [
        ("ox", "OX (ordered, cx=0.2)", PALETTE["ox"]),
        ("pmx", "PMX (cx=0.2)", PALETTE["pmx"]),
        ("mutation_only", "Mutation-only (cx=0.0)", PALETTE["mut_only"]),
    ]

    # Panel A: Per-try >95% solve rate with Wilson 95% CI
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(scenarios))
    w = 0.25
    for idx, (prefix, label, color) in enumerate(ops):
        rates, lo_err, hi_err = [], [], []
        for n, L, _ in scenarios:
            sub = df[df["config"] == f"{prefix}_n{n}_L{L}"]
            s, tot = int(sub["solved_95"].sum()), len(sub)
            r = s / tot * 100
            lo, hi = wilson_ci(s, tot)
            rates.append(r)
            lo_err.append(max(0, r - lo * 100))
            hi_err.append(max(0, hi * 100 - r))
        pos = x + (idx - 1) * w
        bars = ax_a.bar(pos, rates, w, color=color, label=label, edgecolor="white", yerr=[lo_err, hi_err], capsize=3)
        for b, r, hi in zip(bars, rates, hi_err):
            ax_a.text(b.get_x() + b.get_width() / 2, r + hi + 1.8, f"{r:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([s[2] for s in scenarios])
    ax_a.set_ylabel("Single-try solve rate (>95% acc.) [%]")
    ax_a.set_ylim(0, 120)
    ax_a.set_title("A. Single-Try Solve Rate (24 paired runs)")
    ax_a.legend(loc="upper right", fontsize=7.5)

    # Panel B: Distribution of single-try accuracies at n=4, L=500
    ax_b = fig.add_subplot(gs[0, 1])
    data_box = [
        df[df["config"] == f"{prefix}_n4_L500"]["accuracy"].values * 100
        for prefix, _, _ in ops
    ]
    bp = ax_b.boxplot(data_box, tick_labels=["OX\n(cx=0.2)", "PMX\n(cx=0.2)", "Mut-only\n(cx=0.0)"], patch_artist=True, widths=0.55)
    for patch, (_, _, color) in zip(bp["boxes"], ops):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    rng = np.random.default_rng(0)
    for i, vals in enumerate(data_box, start=1):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax_b.scatter(np.full_like(vals, i) + jitter, vals, color="#222222", s=16, alpha=0.65, zorder=3)
    ax_b.axhline(95, color="#B22222", linestyle=":", linewidth=1.1)
    ax_b.set_ylabel("Single-try letter accuracy (%)")
    ax_b.set_ylim(0, 106)
    ax_b.set_title("B. Accuracy Distribution (n=4, L=500)")

    # Panel C: Per-generation accuracy convergence curves (n=4, L=500)
    ax_c = fig.add_subplot(gs[0, 2])
    for prefix, label, color in ops:
        entries = [e for e in curves if e["config"] == f"{prefix}_n4_L500"]
        if not entries:
            continue
        gens, mean_acc, std_acc = mean_curve(entries, "accuracy")
        ax_c.plot(gens, mean_acc * 100, color=color, linewidth=2.1, label=label)
        ax_c.fill_between(gens, np.maximum(0, (mean_acc - std_acc) * 100), np.minimum(100, (mean_acc + std_acc) * 100), color=color, alpha=0.12)
    ax_c.axhline(95, color="#B22222", linestyle=":", linewidth=1.1)
    ax_c.set_xlabel("Generation")
    ax_c.set_ylabel("Mean best accuracy (%)")
    ax_c.set_ylim(0, 105)
    ax_c.set_title("C. Convergence Speed (n=4, L=500)")
    ax_c.legend(loc="lower right", fontsize=8)

    fig.suptitle("Crossover Strategy Comparison: OX vs. PMX vs. Mutation-Only (Single-Try, pop=300, gen=150)", fontsize=13, fontweight="bold")
    fig.savefig(PLOT_DIR / "04_crossover_comparison.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Hyperparameter sweeps
# ---------------------------------------------------------------------------

def plot_hyperparameter_sweeps() -> None:
    df = pd.read_csv(DATA_DIR / "exp4_hparams.csv")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), constrained_layout=True)

    # Panel A: cxpb / mutpb balance for OX and PMX
    ax = axes[0, 0]
    sub = df[df["experiment"] == "cxpb_sweep"]
    for cx, label, color, marker in [("ordered", "OX (ordered)", PALETTE["ox"], "o"), ("pmx", "PMX", PALETTE["pmx"], "s")]:
        s = sub[sub["crossover"] == cx]
        grp = s.groupby("cxpb").agg(
            acc=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            solved=("solved_95", "mean"),
        ).sort_index()
        ax.plot(grp.index, grp["acc"] * 100, color=color, marker=marker, linewidth=2.0, markersize=6, label=f"{label} — mean acc")
        ax.plot(grp.index, grp["solved"] * 100, color=color, marker=marker, linestyle="--", linewidth=1.4, markersize=4.5, alpha=0.75, label=f"{label} — >95% solve rate")
    ax.axvline(0.2, color="#666666", linestyle=":", linewidth=1.0, label="Default cxpb=0.2")
    ax.set_xlabel("Crossover probability cxpb  (mutpb = 1 − cxpb)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-3, 108)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("A. Crossover vs. Mutation Balance (tries=1, 20 runs)")
    ax.legend(loc="lower left", fontsize=7.5)

    # Panel B: swap_probability (indpb)
    ax = axes[0, 1]
    sub = df[df["experiment"] == "indpb_sweep"].copy()
    sub["mult"] = sub["swap_prob"] * 26.0
    grp = sub.groupby("mult").agg(
        acc=("accuracy", "mean"),
        acc_std=("accuracy", "std"),
        solved=("solved_95", "sum"),
        count=("solved_95", "count"),
    ).sort_index()
    ax.plot(grp.index, grp["acc"] * 100, color=PALETTE["ga_n4"], marker="o", linewidth=2.0, label="Mean single-try accuracy")
    ax.fill_between(grp.index, np.maximum(0, (grp["acc"] - grp["acc_std"]) * 100), np.minimum(100, (grp["acc"] + grp["acc_std"]) * 100), color=PALETTE["ga_n4"], alpha=0.14)
    ax.plot(grp.index, grp["solved"] / grp["count"] * 100, color=PALETTE["ga_n3"], marker="s", linestyle="--", linewidth=1.8, label=">95% solve rate")
    ax.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0, label="Default 1/26")
    ax.set_xticks([0.5, 1.0, 2.0, 4.0, 8.0])
    ax.set_xticklabels(["0.5/26", "1/26", "2/26", "4/26", "8/26"])
    ax.set_xlabel("Per-gene swap probability (indpb)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-3, 108)
    ax.set_title("B. Mutation Strength / Swap Probability (tries=1, 20 runs)")
    ax.legend(loc="best", fontsize=8)

    # Panel C: tournament_size
    ax = axes[1, 0]
    sub = df[df["experiment"] == "tournament_sweep"]
    grp = sub.groupby("tournament_size").agg(
        acc=("accuracy", "mean"),
        acc_std=("accuracy", "std"),
        solved=("solved_95", "sum"),
        count=("solved_95", "count"),
    ).sort_index()
    ax.plot(grp.index, grp["acc"] * 100, color=PALETTE["ga_n4"], marker="o", linewidth=2.0, label="Mean single-try accuracy")
    ax.fill_between(grp.index, np.maximum(0, (grp["acc"] - grp["acc_std"]) * 100), np.minimum(100, (grp["acc"] + grp["acc_std"]) * 100), color=PALETTE["ga_n4"], alpha=0.14)
    ax.plot(grp.index, grp["solved"] / grp["count"] * 100, color=PALETTE["ga_n3"], marker="s", linestyle="--", linewidth=1.8, label=">95% solve rate")
    ax.axvline(3, color="#666666", linestyle=":", linewidth=1.0, label="Default tourn=3")
    ax.set_xticks(grp.index)
    ax.set_xlabel("Tournament size (selection pressure)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-3, 108)
    ax.set_title("C. Tournament Size / Selection Pressure (tries=1, 20 runs)")
    ax.legend(loc="best", fontsize=8)

    # Panel D: Fixed ~270k eval budget allocation (pop x gen x tries)
    ax = axes[1, 1]
    sub = df[df["experiment"] == "budget_alloc"]
    order = [
        "pop100_gen450_tries6",
        "pop150_gen300_tries6",
        "pop300_gen150_tries6",
        "pop600_gen75_tries6",
        "pop300_gen900_tries1",
        "pop300_gen300_tries3",
        "pop300_gen75_tries12",
        "pop300_gen50_tries18",
    ]
    labels = [
        "100×450\n×6 tries",
        "150×300\n×6 tries",
        "300×150\n×6 (def.)",
        "600×75\n×6 tries",
        "300×900\n×1 try",
        "300×300\n×3 tries",
        "300×75\n×12 tries",
        "300×50\n×18 tries",
    ]
    present = [(c, l) for c, l in zip(order, labels) if c in set(sub["config"])]
    xs = np.arange(len(present))
    means = [sub[sub["config"] == c]["accuracy"].mean() * 100 for c, _ in present]
    stds = [sub[sub["config"] == c]["accuracy"].std() * 100 for c, _ in present]
    solved = [sub[sub["config"] == c]["solved_95"].sum() for c, _ in present]
    counts = [len(sub[sub["config"] == c]) for c, _ in present]
    colors = ["#0072B2" if "def." in l else ("#E69F00" if xs[i] >= 4 else "#56B4E9") for i, (_, l) in enumerate(present)]
    bars = ax.bar(xs, means, color=colors, edgecolor="white", yerr=stds, capsize=3)
    for b, m, sd, s, cnt in zip(bars, means, stds, solved, counts):
        ax.text(b.get_x() + b.get_width() / 2, m + sd + 1.8, f"{m:.1f}%\n({s}/{cnt})", ha="center", va="bottom", fontsize=6.8)
    ax.axvline(3.5, color="#888888", linestyle="--", linewidth=0.9)
    ax.text(1.5, 16, "Vary pop vs gen\n(fixed tries=6)", ha="center", fontsize=7.5, color="#444444", bbox=dict(fc="white", ec="#cccccc", alpha=0.85))
    ax.text(5.5, 16, "Vary restarts vs gen\n(fixed pop=300)", ha="center", fontsize=7.5, color="#444444", bbox=dict(fc="white", ec="#cccccc", alpha=0.85))
    ax.axhline(95, color="#B22222", linestyle=":", linewidth=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l in present], fontsize=7.5)
    ax.set_ylabel("Mean letter accuracy (%) ± std")
    ax.set_ylim(0, 122)
    ax.set_title("D. Fixed ~270k-Eval Budget Allocation (L=500, n=4, 8 runs)")

    fig.suptitle("Hyperparameter Sweeps on Monoalphabetic Substitution (L=500, n=4)", fontsize=13.5, fontweight="bold")
    fig.savefig(PLOT_DIR / "05_hyperparameter_sweeps.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Affine cipher vs Monoalphabetic cipher (lab1 baseline comparison)
# ---------------------------------------------------------------------------

def plot_affine_vs_monoalphabetic() -> None:
    df_mono = pd.read_csv(DATA_DIR / "exp1_ngrams.csv")
    df_aff = pd.read_csv(DATA_DIR / "exp5_affine_sanity.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True, sharey=True)
    methods = [
        ("lab1_affine_bf", "lab1 affine BF (312 keys)", PALETTE["lab1_affine"]),
        ("lab1_freq_rank", "lab1 freq-rank", PALETTE["lab1_freq"]),
        ("hill_climb_n4", "Hill climb (n=4)", PALETTE["hill_climb"]),
        ("ga_n4", "GA (n=4, default)", PALETTE["ga_n4"]),
    ]
    lengths = [25, 100, 500]
    x = np.arange(len(lengths))
    w = 0.19

    for ax, (data, title) in zip(axes, [(df_aff, "A. Affine-Encrypted Ciphertexts\n(312 possible keys — lab1's threat model)"), (df_mono, "B. General Monoalphabetic Ciphertexts\n(26! ≈ 4×10²⁶ keys — project's threat model)")]):
        for idx, (cfg, label, color) in enumerate(methods):
            means = [data[(data["config"] == cfg) & (data["length"] == L)]["accuracy"].mean() * 100 for L in lengths]
            stds = [data[(data["config"] == cfg) & (data["length"] == L)]["accuracy"].std() * 100 for L in lengths]
            pos = x + (idx - 1.5) * w
            bars = ax.bar(pos, means, w, color=color, label=label, edgecolor="white", yerr=stds, capsize=2.5)
            for b, m, sd in zip(bars, means, stds):
                ax.text(b.get_x() + b.get_width() / 2, m + sd + 1.6, f"{m:.0f}%", ha="center", va="bottom", fontsize=7)
        ax.axhline(95, color="#B22222", linestyle=":", linewidth=1.1, label="95% criterion")
        ax.axhline(100 / 26, color="#555555", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{L} chars" for L in lengths])
        ax.set_title(title)
        ax.set_ylim(0, 124)
        if ax is axes[0]:
            ax.set_ylabel("Mean letter accuracy (%) ± std")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, fontsize=8.5)
    fig.suptitle("Baseline Comparison: lab1 Affine/Frequency Tools vs. Hill Climbing vs. Genetic Algorithm", fontsize=13, fontweight="bold")
    fig.savefig(PLOT_DIR / "06_affine_vs_monoalphabetic.png")
    plt.close(fig)


def plot_followup_tourn8() -> None:
    """Figure 7 (follow-up): tourn=8, 300x150x6 vs original default GA and hill climb."""
    df1 = pd.read_csv(DATA_DIR / "exp1_ngrams.csv")
    df2 = pd.read_csv(DATA_DIR / "exp2_lengths_extra.csv")
    df_orig = pd.concat([df1, df2], ignore_index=True)
    df_fu = pd.read_csv(DATA_DIR / "exp6_followup_tourn8.csv")

    curves_orig = json.loads((DATA_DIR / "exp1_ngrams_curves.json").read_text(encoding="utf-8"))
    curves_fu = json.loads((DATA_DIR / "exp6_followup_tourn8_curves.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), constrained_layout=True)

    # Panel A: Accuracy across L=25, 100, 150, 200, 300, 500
    ax = axes[0]
    series = [
        (df_orig, "ga_n4", "Default GA (t=3, OX, 300×150×6)", "#0072B2", "o", "--"),
        (df_fu, "ga_n4_t8_ox_300x150x6", "Follow-up GA (t=8, OX, 300×150×6)", "#D55E00", "s", "-"),
        (df_fu, "ga_n4_t8_pmx_300x150x6", "Follow-up GA (t=8, PMX, 300×150×6)", "#E69F00", "^", "-"),
        (df_orig, "hill_climb_n4", "Hill climb (n=4, 271.8k evals)", "#009E73", "D", ":"),
    ]
    for data, cfg, label, color, marker, ls in series:
        sub = data[(data["config"] == cfg) & (data["length"].isin([25, 100, 150, 200, 300, 500]))]
        grp = sub.groupby("length")["accuracy"].agg(["mean", "std"]).sort_index()
        ax.plot(grp.index, grp["mean"] * 100, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=6, label=label)
        if cfg in ("ga_n4_t8_ox_300x150x6", "ga_n4"):
            lo = np.maximum(0, (grp["mean"] - grp["std"]) * 100)
            hi = np.minimum(100, (grp["mean"] + grp["std"]) * 100)
            ax.fill_between(grp.index, lo, hi, color=color, alpha=0.11)
    ax.axhline(95, color="#B22222", linestyle=":", linewidth=1.1, label="95% criterion")
    ax.set_xscale("log")
    ax.set_xticks([25, 100, 150, 200, 300, 500])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Ciphertext length (characters, log scale)")
    ax.set_ylabel("Mean letter accuracy (%) ± std")
    ax.set_ylim(-2, 108)
    ax.set_title("A. Accuracy vs. Length (8 paired runs)")
    ax.legend(loc="lower right", fontsize=7.2)

    # Panel B: >95% solve rate bar chart at L=100, 150, 200, 300, 500
    ax = axes[1]
    compare_L = [100, 150, 200, 300, 500]
    x = np.arange(len(compare_L))
    bar_specs = [
        (df_orig, "ga_n4", "Default (t=3, OX)", "#0072B2"),
        (df_fu, "ga_n4_t8_ox_300x150x6", "t=8, OX, 300×150×6", "#D55E00"),
        (df_fu, "ga_n4_t8_pmx_300x150x6", "t=8, PMX, 300×150×6", "#E69F00"),
        (df_orig, "hill_climb_n4", "Hill climb (n=4)", "#009E73"),
    ]
    w = 0.2
    for idx, (data, cfg, label, color) in enumerate(bar_specs):
        rates, xs_sub = [], []
        for i, L in enumerate(compare_L):
            sub = data[(data["config"] == cfg) & (data["length"] == L)]
            if len(sub) == 0:
                continue
            rates.append(sub["solved_95"].mean() * 100)
            xs_sub.append(i + (idx - 1.5) * w)
        bars = ax.bar(xs_sub, rates, w, color=color, label=label, edgecolor="white")
        for b, r in zip(bars, rates):
            ax.text(b.get_x() + b.get_width() / 2, r + 1.8, f"{r:.0f}%", ha="center", va="bottom", fontsize=6.6, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{L}" for L in compare_L])
    ax.set_xlabel("Ciphertext length (characters)")
    ax.set_ylabel("Runs achieving >95% accuracy (%)")
    ax.set_ylim(0, 122)
    ax.set_title("B. Solve Rate (>95% Accuracy)")
    ax.legend(loc="upper left", fontsize=7.2)

    # Panel C: Per-try accuracy convergence at L=500 (gen 0..150)
    ax = axes[2]
    orig_entries = [e for e in curves_orig if e["n"] == 4 and e["length"] == 500]
    fu_ox = [e for e in curves_fu if e["config"] == "ga_n4_t8_ox_300x150x6"]
    fu_pmx = [e for e in curves_fu if e["config"] == "ga_n4_t8_pmx_300x150x6"]
    for entries, label, color, ls in [
        (orig_entries, "Default (t=3, OX, 48 tries)", "#0072B2", "--"),
        (fu_ox, "Follow-up (t=8, OX, 48 tries)", "#D55E00", "-"),
        (fu_pmx, "Follow-up (t=8, PMX, 48 tries)", "#E69F00", "-"),
    ]:
        if not entries:
            continue
        gens, mean_acc, std_acc = mean_curve(entries, "accuracy")
        ax.plot(gens, mean_acc * 100, color=color, linestyle=ls, linewidth=2.0, label=label)
        ax.fill_between(gens, np.maximum(0, (mean_acc - std_acc) * 100), np.minimum(100, (mean_acc + std_acc) * 100), color=color, alpha=0.10)
    ax.axhline(95, color="#B22222", linestyle=":", linewidth=1.1)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Per-try best accuracy (%)")
    ax.set_ylim(0, 106)
    ax.set_title("C. Per-Try Convergence Speed (L=500, n=4)")
    ax.legend(loc="lower right", fontsize=7.2)

    fig.suptitle("Follow-Up Experiment (Post Main Run): Tournament Size 8 with 300×150×6 Budget (n=4)", fontsize=13, fontweight="bold")
    fig.savefig(PLOT_DIR / "07_followup_tourn8.png")
    plt.close(fig)


def main() -> None:
    setup_style()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    generated = []
    checks = [
        ("exp1_ngrams.csv", plot_ngrams_and_baselines, "01_ngrams_and_baselines.png"),
        ("exp1_ngrams.csv", plot_fitness_gap_diagnostics, "02_fitness_gap_diagnostics.png"),
        ("exp2_lengths_extra.csv", plot_length_sweep, "03_length_sweep.png"),
        ("exp3_crossover.csv", plot_crossover_comparison, "04_crossover_comparison.png"),
        ("exp4_hparams.csv", plot_hyperparameter_sweeps, "05_hyperparameter_sweeps.png"),
        ("exp5_affine_sanity.csv", plot_affine_vs_monoalphabetic, "06_affine_vs_monoalphabetic.png"),
        ("exp6_followup_tourn8.csv", plot_followup_tourn8, "07_followup_tourn8.png"),
    ]
    for required, fn, out_name in checks:
        if (DATA_DIR / required).exists():
            fn()
            generated.append(out_name)
            print(f"wrote {PLOT_DIR / out_name}")
        else:
            print(f"skipped {out_name} (missing {DATA_DIR / required})")
    print(f"Generated {len(generated)} figure(s).")


if __name__ == "__main__":
    main()
