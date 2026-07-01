"""
Surrogate gradient robustness experiment — visualization script
CSV columns: surrogate, slope, seed, epoch, train_loss, test_loss, test_acc
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
from datetime import datetime

# ── CONFIG ──────────────────────────────────────────────────────────────────
CSV_PATH = "results/results_SHD_slope_1_5_25_peak.csv"          # ← change to your file path
LAST_N_EPOCHS = 5                 # epochs averaged for "final accuracy"
SURROGATE_LABELS = {
    "fast_sigmoid": "Fast sigmoid",
    "triangular":   "Linear Piecewise",
}
# Colors per slope — will be assigned in sorted order
SLOPE_PALETTE = ["#2a78d6", "#1baf7a", "#eda100", "#e34948", "#4a3aa7"]
# Colors per surrogate (for shared plots)
SURROGATE_COLORS = {
    "fast_sigmoid": "#2a78d6",
    "triangular":   "#1baf7a",
}
RUNS_DIR = Path("plots")           # parent folder; each run gets its own subfolder inside
# ────────────────────────────────────────────────────────────────────────────


def make_run_folder(df: pd.DataFrame) -> Path:
    """Create a timestamped folder named after the slopes found in the data."""
    slopes = "_".join(str(int(s)) for s in sorted(df["slope"].unique()))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = RUNS_DIR / f"slopes_{slopes}__{timestamp}"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {folder}")
    return folder


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    required = {"surrogate", "slope", "seed", "epoch", "train_loss", "test_loss", "test_acc"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    df["slope"] = df["slope"].astype(float)
    df["epoch"] = df["epoch"].astype(int)
    df["test_acc"] = df["test_acc"].astype(float)
    return df


def style_ax(ax, xlabel="", ylabel="", title=""):
    ax.set_xlabel(xlabel, fontsize=11, color="#52514e")
    ax.set_ylabel(ylabel, fontsize=11, color="#52514e")
    if title:
        ax.set_title(title, fontsize=12, fontweight="normal", color="#0b0b0b", pad=8)
    ax.tick_params(colors="#898781", labelsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    ax.set_facecolor("#fcfcfb")
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.7, linestyle="-")
    ax.grid(axis="x", color="#e1e0d9", linewidth=0.7, linestyle="-")


# ── PLOT 1 — Final accuracy vs slope (one curve per surrogate) ───────────────
def plot_acc_vs_slope(df: pd.DataFrame, output_dir: Path):
    surrogates = sorted(df["surrogate"].unique())
    slopes_all = sorted(df["slope"].unique())

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    fig.patch.set_facecolor("#fcfcfb")

    for sur in surrogates:
        sub = df[df["surrogate"] == sur]
        slopes = sorted(sub["slope"].unique())
        means, stds = [], []
        for sl in slopes:
            # final accuracy per seed = mean of last LAST_N_EPOCHS epochs
            seed_finals = (
                sub[sub["slope"] == sl]
                .groupby("seed")
                .apply(lambda g: g.nlargest(LAST_N_EPOCHS, "epoch")["test_acc"].mean(), include_groups=False)
            )
            means.append(seed_finals.mean())
            stds.append(seed_finals.std())

        col = SURROGATE_COLORS.get(sur, "#888")
        label = SURROGATE_LABELS.get(sur, sur)
        means = np.array(means)
        stds  = np.array(stds)
        ax.plot(slopes, means, marker="o", markersize=6, linewidth=2,
                color=col, label=label, zorder=3)
        ax.fill_between(slopes, means - stds, means + stds,
                        color=col, alpha=0.12, zorder=2)

    style_ax(ax, xlabel="Slope (β)", ylabel="Test accuracy",
             title=f"Final accuracy vs slope  (mean ± std over seeds, last {LAST_N_EPOCHS} epochs)")
    ax.xaxis.set_major_locator(ticker.FixedLocator(slopes_all))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax.legend(fontsize=10, frameon=False)
    fig.tight_layout()
    out = output_dir / "plot1_acc_vs_slope.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


# ── PLOT 2 — Accuracy vs epoch, one subplot per surrogate ───────────────────
def plot_acc_vs_epoch(df: pd.DataFrame, output_dir: Path):
    surrogates = sorted(df["surrogate"].unique())
    n = len(surrogates)

    fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 4.5), sharey=True)
    fig.patch.set_facecolor("#fcfcfb")
    if n == 1:
        axes = [axes]

    for ax, sur in zip(axes, surrogates):
        sub = df[df["surrogate"] == sur]
        slopes = sorted(sub["slope"].unique())
        palette = SLOPE_PALETTE[:len(slopes)]

        for sl, col in zip(slopes, palette):
            grp = sub[sub["slope"] == sl]
            # mean and std across seeds at each epoch
            epoch_stats = (
                grp.groupby("epoch")["test_acc"]
                .agg(["mean", "std"])
                .reset_index()
                .sort_values("epoch")
            )
            epochs = epoch_stats["epoch"].values
            mean   = epoch_stats["mean"].values
            std    = epoch_stats["std"].values

            ax.plot(epochs, mean, linewidth=2, color=col, label=f"β={int(sl)}", zorder=3)
            ax.fill_between(epochs, mean - std, mean + std, color=col, alpha=0.13, zorder=2)

        style_ax(ax, xlabel="Epoch", ylabel="Test accuracy" if sur == surrogates[0] else "",
                 title=SURROGATE_LABELS.get(sur, sur))
        ax.legend(fontsize=9, frameon=False, title="Slope", title_fontsize=9)

    fig.suptitle("Test accuracy vs epoch  (mean ± std across seeds)", fontsize=13,
                 fontweight="normal", color="#0b0b0b", y=1.02)
    fig.tight_layout()
    out = output_dir / "plot2_acc_vs_epoch.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


# ── PLOT 3 — Std of accuracy vs slope (both surrogates) ─────────────────────
def plot_std_vs_slope(df: pd.DataFrame, output_dir: Path):
    surrogates = sorted(df["surrogate"].unique())
    slopes_all = sorted(df["slope"].unique())

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    fig.patch.set_facecolor("#fcfcfb")

    for sur in surrogates:
        sub = df[df["surrogate"] == sur]
        slopes = sorted(sub["slope"].unique())
        stds = []
        for sl in slopes:
            seed_finals = (
                sub[sub["slope"] == sl]
                .groupby("seed")
                .apply(lambda g: g.nlargest(LAST_N_EPOCHS, "epoch")["test_acc"].mean(), include_groups=False)
            )
            stds.append(seed_finals.std())

        col = SURROGATE_COLORS.get(sur, "#888")
        label = SURROGATE_LABELS.get(sur, sur)
        ax.plot(slopes, stds, marker="s", markersize=6, linewidth=2,
                color=col, label=label, zorder=3)
        # annotate each point
        for sl, s in zip(slopes, stds):
            ax.annotate(f"{s:.3f}", xy=(sl, s), xytext=(0, 7),
                        textcoords="offset points", ha="center",
                        fontsize=9, color=col)

    style_ax(ax, xlabel="Slope (β)", ylabel="Std of test accuracy",
             title=f"Seed-to-seed variability vs slope  (std over seeds, last {LAST_N_EPOCHS} epochs)")
    ax.xaxis.set_major_locator(ticker.FixedLocator(slopes_all))
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=10, frameon=False)
    fig.tight_layout()
    out = output_dir / "plot3_std_vs_slope.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


# ── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load(CSV_PATH)
    print(f"Loaded {len(df)} rows | surrogates: {sorted(df['surrogate'].unique())} "
          f"| slopes: {sorted(df['slope'].unique())} | seeds: {sorted(df['seed'].unique())}")

    out = make_run_folder(df)

    plot_acc_vs_slope(df, out)
    plot_acc_vs_epoch(df, out)
    plot_std_vs_slope(df, out)