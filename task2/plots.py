"""Plot helpers: every figure shows the median over seeds with min-max error bars."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from common import IMAGES_DIR, TARGET_ACCURACY

TITLE_SUFFIX = f"(time to reach {TARGET_ACCURACY} test accuracy, median of seeds, bars = min/max)"


def _aggregate(df: pd.DataFrame, by: str | list[str], value: str = "time_total_s") -> pd.DataFrame:
    def agg(group: pd.DataFrame) -> pd.Series:
        ok = group[group["reached"]][value]
        return pd.Series(
            {
                "median": ok.median() if len(ok) else np.nan,
                "min": ok.min() if len(ok) else np.nan,
                "max": ok.max() if len(ok) else np.nan,
                "n_reached": len(ok),
                "n_runs": len(group),
            }
        )

    return df.groupby(by, sort=False).apply(agg, include_groups=False).reset_index()


def _err(agg: pd.DataFrame):
    return np.vstack([agg["median"] - agg["min"], agg["max"] - agg["median"]])


def _annotate_failures(ax, xs, agg):
    for x, (_, row) in zip(xs, agg.iterrows()):
        if row["n_reached"] < row["n_runs"]:
            ax.annotate(
                f"{int(row['n_reached'])}/{int(row['n_runs'])} reached",
                (x, row["median"] if np.isfinite(row["median"]) else 0),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
                color="tab:red",
            )


def bar_plot(df: pd.DataFrame, by: str, fname: str, xlabel: str, title: str, value: str = "time_total_s",
             ylabel: str = "time to target accuracy (s)") -> None:
    agg = _aggregate(df, by, value)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(len(agg))
    ax.bar(xs, agg["median"], yerr=_err(agg), capsize=4, color="tab:blue", alpha=0.8)
    ax.set_xticks(xs, agg[by].astype(str), rotation=20, ha="right")
    _annotate_failures(ax, xs, agg)
    for x, m in zip(xs, agg["median"]):
        if np.isfinite(m):
            ax.text(x, m / 2, f"{m:.2f}", ha="center", color="white", fontsize=9, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n{TITLE_SUFFIX}", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / fname, dpi=130)
    plt.close(fig)


def line_plot(df: pd.DataFrame, x: str, fname: str, xlabel: str, title: str, hue: str | None = None,
              logx: bool = False, logy: bool = False, value: str = "time_total_s",
              ylabel: str = "time to target accuracy (s)") -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    groups = [(None, df)] if hue is None else list(df.groupby(hue, sort=False))
    failures = []
    for label, sub in groups:
        agg = _aggregate(sub, x, value).sort_values(x)
        line = ax.errorbar(agg[x], agg["median"], yerr=_err(agg), marker="o", capsize=3, label=label)
        failed = agg[agg["n_reached"] == 0]
        if len(failed):
            failures.append((failed[x].to_numpy(), line[0].get_color()))
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if failures:
        top = ax.get_ylim()[1]
        for xs, color in failures:
            ax.scatter(xs, [top] * len(xs), marker="x", s=60, color=color, zorder=5, clip_on=False)
        ax.scatter([], [], marker="x", s=60, color="black", label="never reached\n(cross at the top,\ncolour = curve)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n{TITLE_SUFFIX}", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    if hue is not None or failures:
        ax.legend(title=hue, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / fname, dpi=130)
    plt.close(fig)


def breakdown_plot(df: pd.DataFrame, by: str, fname: str, xlabel: str, title: str) -> None:
    """Stacked bars: data loading / training / evaluation time (median over reached runs)."""
    ok = df[df["reached"]]
    med = ok.groupby(by, sort=False)[["time_data_s", "time_train_s", "time_eval_s"]].median()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = np.zeros(len(med))
    labels = {"time_data_s": "data loading", "time_train_s": "optimisation", "time_eval_s": "test evaluations"}
    for col, label in labels.items():
        ax.bar(med.index.astype(str), med[col], bottom=bottom, label=label)
        bottom += med[col].to_numpy()
    for i, total in enumerate(bottom):
        ax.text(i, total, f"{total:.2f} s", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("wall time (s)")
    ax.set_title(f"{title}\n(median over seeds of runs that reached {TARGET_ACCURACY})", fontsize=10)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / fname, dpi=130)
    plt.close(fig)


def tradeoff_plot(df: pd.DataFrame, by: str, fname: str, title: str,
                  y: str = "infer_test_ms", ylabel: str = "inference time, 10 000 test images (ms)") -> None:
    """Scatter: training time to target vs inference time, one point per configuration."""
    ok = df[df["reached"]]
    med = ok.groupby(by, sort=False)[["time_total_s", y, "test_accuracy", "n_params"]].median()
    reached = df.groupby(by, sort=False)["reached"].agg(["sum", "count"])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(med["time_total_s"], med[y], s=60)
    for i, (name, row) in enumerate(med.iterrows()):
        n_ok, n = reached.loc[name]
        note = "" if n_ok == n else f"\n(only {n_ok}/{n} seeds reached)"
        ax.annotate(f"{name}\n{int(row['n_params']):,} params{note}", (row["time_total_s"], row[y]),
                    textcoords="offset points", xytext=(6, 6 if i % 2 else -26), fontsize=8)
    ax.set_xlabel("time to reach target test accuracy (s)")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / fname, dpi=130)
    plt.close(fig)


def curves_plot(curves: dict[str, list], fname: str, title: str) -> None:
    """Test accuracy as a function of wall time, one curve per configuration."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, curve in curves.items():
        if curve:
            t, _, acc = zip(*curve)
            ax.plot(t, acc, marker=".", label=label)
    ax.axhline(TARGET_ACCURACY, color="black", linestyle="--", linewidth=1, label=f"target {TARGET_ACCURACY}")
    ax.set_xscale("log")
    ax.set_ylim(0.8, 1.0)
    ax.set_xlabel("wall time since start, data loading included (s)")
    ax.set_ylabel("test accuracy (fraction of correct predictions)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / fname, dpi=130)
    plt.close(fig)
