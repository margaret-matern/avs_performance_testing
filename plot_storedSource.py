"""
Generates comparison charts for storedSource vs baseline benchmark results.
Mirrors the recall/latency chart style used in the public benchmark page.

Usage:
    python plot_storedSource.py
    # reads results/storedSource/15.3M_storedSource_vs_baseline.csv
    # writes charts to results/storedSource/charts/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

RESULTS_CSV = "results/storedSource/15.3M_storedSource_vs_baseline.csv"
CHART_DIR = Path("results/storedSource/charts")
CHART_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS_CSV)
baseline = df[df["Variant"] == "baseline"]
stored   = df[df["Variant"] == "storedSource"]

plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {"baseline": "#1f77b4", "storedSource": "#d62728"}

# ── Chart 1: Recall vs P50 Latency (serial, no_filter, k=10) ─────────────────
# Matches the recall/latency scatter used on the benchmark results page.
fig, ax = plt.subplots(figsize=(10, 6))

for variant, color, label in [
    ("baseline",     COLORS["baseline"],     "Baseline (no storedSource)"),
    ("storedSource", COLORS["storedSource"], "storedSource"),
]:
    sub = df[
        (df["Variant"] == variant) &
        (df["Concurrent Requests"] == 1) &
        (df["Filter Type"] == "Unfiltered") &
        (df["Limit"] == 10)
    ].sort_values("numCandidates")

    ax.plot(sub["P50 Latency (ms)"], sub["Recall"],
            marker="o", label=label, color=color, linewidth=2, markersize=6)

    # annotate numCandidates at a few points
    for _, row in sub[sub["numCandidates"].isin([50, 200, 1000])].iterrows():
        ax.annotate(
            f"nc={int(row['numCandidates'])}",
            (row["P50 Latency (ms)"], row["Recall"]),
            textcoords="offset points", xytext=(6, -4), fontsize=8, color=color,
        )

ax.set_xlabel("P50 Latency (ms)", fontsize=12)
ax.set_ylabel("Recall (%)", fontsize=12)
ax.set_title("Recall vs P50 Latency — storedSource vs Baseline\n15.3M vectors, 2048d, k=10, serial", fontsize=13)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.4)
fig.tight_layout()
fig.savefig(CHART_DIR / "recall_vs_p50_latency.svg", format="svg")
fig.savefig(CHART_DIR / "recall_vs_p50_latency.png", dpi=150)
print("Saved: recall_vs_p50_latency")
plt.close()

# ── Chart 2: P50 and P99 Latency vs numCandidates (serial, no_filter, k=10) ──
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)

for ax, metric, title in [
    (axes[0], "P50 Latency (ms)", "P50 Latency"),
    (axes[1], "P99 Latency (ms)", "P99 Latency"),
]:
    for variant, color, label in [
        ("baseline",     COLORS["baseline"],     "Baseline"),
        ("storedSource", COLORS["storedSource"], "storedSource"),
    ]:
        sub = df[
            (df["Variant"] == variant) &
            (df["Concurrent Requests"] == 1) &
            (df["Filter Type"] == "Unfiltered") &
            (df["Limit"] == 10)
        ].sort_values("numCandidates")

        ax.plot(sub["numCandidates"], sub[metric],
                marker="o", label=label, color=color, linewidth=2, markersize=5)

    ax.set_xlabel("numCandidates", fontsize=11)
    ax.set_ylabel("Latency (ms)", fontsize=11)
    ax.set_title(f"{title} vs numCandidates\n15.3M vectors, k=10, serial", fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xscale("log")
    ax.grid(True, alpha=0.4)

fig.suptitle("Latency Impact of storedSource — 15.3M vectors, 2048d, no filter", fontsize=13)
fig.tight_layout()
fig.savefig(CHART_DIR / "latency_vs_numCandidates.svg", format="svg")
fig.savefig(CHART_DIR / "latency_vs_numCandidates.png", dpi=150)
print("Saved: latency_vs_numCandidates")
plt.close()

# ── Chart 3: QPS vs Concurrency (k=10, numCandidates=200) ────────────────────
fig, ax = plt.subplots(figsize=(9, 6))

for variant, color, label in [
    ("baseline",     COLORS["baseline"],     "Baseline"),
    ("storedSource", COLORS["storedSource"], "storedSource"),
]:
    sub = df[
        (df["Variant"] == variant) &
        (df["Filter Type"] == "Unfiltered") &
        (df["Limit"] == 10) &
        (df["numCandidates"] == 200)
    ].sort_values("Concurrent Requests")

    ax.bar(
        [str(c) for c in sub["Concurrent Requests"]],
        sub["QPS"],
        label=label, color=color, alpha=0.8,
        width=0.35,
        align="edge" if variant == "baseline" else "center",
    )
    for _, row in sub.iterrows():
        ax.text(
            str(int(row["Concurrent Requests"])),
            row["QPS"] + 0.5,
            f"{row['QPS']:.0f}",
            ha="center", va="bottom", fontsize=9, color=color,
        )

ax.set_xlabel("Concurrent Requests", fontsize=12)
ax.set_ylabel("QPS", fontsize=12)
ax.set_title("QPS vs Concurrency — storedSource vs Baseline\n15.3M vectors, k=10, numCandidates=200", fontsize=13)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(CHART_DIR / "qps_vs_concurrency.svg", format="svg")
fig.savefig(CHART_DIR / "qps_vs_concurrency.png", dpi=150)
print("Saved: qps_vs_concurrency")
plt.close()

# ── Chart 4: Latency reduction % across numCandidates ────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

base_sub = baseline[
    (baseline["Concurrent Requests"] == 1) &
    (baseline["Filter Type"] == "Unfiltered") &
    (baseline["Limit"] == 10)
].set_index("numCandidates")

stored_sub = stored[
    (stored["Concurrent Requests"] == 1) &
    (stored["Filter Type"] == "Unfiltered") &
    (stored["Limit"] == 10)
].set_index("numCandidates")

common_nc = sorted(set(base_sub.index) & set(stored_sub.index))
p50_reduction = [
    (base_sub.loc[nc, "P50 Latency (ms)"] - stored_sub.loc[nc, "P50 Latency (ms)"])
    / base_sub.loc[nc, "P50 Latency (ms)"] * 100
    for nc in common_nc
]
p99_reduction = [
    (base_sub.loc[nc, "P99 Latency (ms)"] - stored_sub.loc[nc, "P99 Latency (ms)"])
    / base_sub.loc[nc, "P99 Latency (ms)"] * 100
    for nc in common_nc
]

ax.plot(common_nc, p50_reduction, marker="o", label="P50 reduction %", color="#2ca02c", linewidth=2)
ax.plot(common_nc, p99_reduction, marker="s", label="P99 reduction %", color="#9467bd", linewidth=2)
ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")

ax.set_xlabel("numCandidates", fontsize=11)
ax.set_ylabel("Latency reduction (%)", fontsize=11)
ax.set_title("storedSource Latency Reduction vs Baseline\n15.3M vectors, k=10, serial, no filter", fontsize=12)
ax.set_xscale("log")
ax.yaxis.set_major_formatter(ticker.PercentFormatter())
ax.legend(fontsize=10)
ax.grid(True, alpha=0.4)
fig.tight_layout()
fig.savefig(CHART_DIR / "latency_reduction_pct.svg", format="svg")
fig.savefig(CHART_DIR / "latency_reduction_pct.png", dpi=150)
print("Saved: latency_reduction_pct")
plt.close()

print(f"\nAll charts written to {CHART_DIR}/")
