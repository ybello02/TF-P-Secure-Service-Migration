from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def _read_csv(path: str) -> pd.DataFrame:
    print(f"[INFO] Reading CSV: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    print(f"[INFO] Loaded shape={df.shape}")
    return df


def _save(path: str) -> None:
    _ensure_dir(os.path.dirname(path))
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved: {path}")


def _pivot(df: pd.DataFrame, metric: str):
    piv = df.pivot(index="K", columns="M", values=metric)
    piv = piv.sort_index().sort_index(axis=1)
    return piv


def _rerouting_gain_matrix(df: pd.DataFrame):
    success = _pivot(df, "success_mean")

    if 1 not in success.columns:
        raise ValueError("Rerouting gain requires M=1 baseline in the CSV.")

    gain = success.copy()
    for M in gain.columns:
        gain[M] = success[M] - success[1]

    return gain


def _annotate_heatmap(ax, values, fmt="{:.3f}", fontsize=8):
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(
                j,
                i,
                fmt.format(values[i, j]),
                ha="center",
                va="center",
                fontsize=fontsize,
                fontweight="bold",
            )


def _draw_heatmap_panel(
    ax,
    piv: pd.DataFrame,
    title: str,
    cbar_label: str,
    vmin=None,
    vmax=None,
    fmt="{:.3f}",
):
    values = piv.to_numpy(dtype=float)

    im = ax.imshow(
        values,
        origin="lower",
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_xticklabels([str(x) for x in piv.columns])
    ax.set_yticklabels([str(x) for x in piv.index])

    ax.set_xlabel("Candidate paths, $M$")
    ax.set_ylabel("Path length, $K$")
    ax.set_title(title, loc="left")

    _annotate_heatmap(ax, values, fmt=fmt, fontsize=8)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)

    return im


def plot_combined_heatmaps(df: pd.DataFrame, outpath: str):
    """
    Combined scalability heatmap figure:
      (a) Success probability
      (b) Severe compromise probability
      (c) Rerouting overhead
      (d) Marginal success gain relative to M=1
    """
    success = _pivot(df, "success_mean")
    severe = _pivot(df, "severe_mean")
    reroute = _pivot(df, "avg_reroutes")
    gain = _rerouting_gain_matrix(df)

    fig, axs = plt.subplots(2, 2, figsize=(11.0, 8.4))
    axs = axs.flatten()

    _draw_heatmap_panel(
        axs[0],
        success,
        "(a) Secure migration success probability",
        "Success probability",
        vmin=0.0,
        vmax=1.0,
        fmt="{:.3f}",
    )

    _draw_heatmap_panel(
        axs[1],
        severe,
        "(b) Severe compromise probability",
        "Severe compromise probability",
        vmin=0.0,
        vmax=max(1e-9, float(np.nanmax(severe.to_numpy(dtype=float)))),
        fmt="{:.3f}",
    )

    _draw_heatmap_panel(
        axs[2],
        reroute,
        "(c) Rerouting overhead",
        "Average reroutes per migration",
        vmin=0.0,
        vmax=max(1e-9, float(np.nanmax(reroute.to_numpy(dtype=float)))),
        fmt="{:.3f}",
    )

    _draw_heatmap_panel(
        axs[3],
        gain,
        "(d) Marginal success gain from rerouting",
        r"$\Delta P_{\mathrm{succ}}$ relative to $M=1$",
        vmin=0.0,
        vmax=max(1e-9, float(np.nanmax(gain.to_numpy(dtype=float)))),
        fmt="{:.3f}",
    )

    fig.suptitle(
        "Scalability behavior under increasing migration length and rerouting flexibility",
        fontsize=12,
        y=0.995,
    )

    _save(outpath)


def plot_heatmap(
    df: pd.DataFrame,
    metric: str,
    outpath: str,
    title: str,
    cbar_label: str,
    vmin=None,
    vmax=None,
    percent: bool = False,
):
    piv = _pivot(df, metric)
    values = piv.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(6.8, 4.8))

    im = ax.imshow(
        values,
        origin="lower",
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_yticks(np.arange(len(piv.index)))

    ax.set_xticklabels([str(x) for x in piv.columns])
    ax.set_yticklabels([str(x) for x in piv.index])

    ax.set_xlabel("Number of candidate secure-hop paths, $M$")
    ax.set_ylabel("Migration path length / stages, $K$")
    ax.set_title(title, loc="left")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = values[i, j]
            label = f"{100.0 * val:.1f}%" if percent else f"{val:.3f}"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
            )

    _save(outpath)


def plot_degradation_curves(df: pd.DataFrame, outpath: str):
    fig, ax = plt.subplots(figsize=(7.0, 4.6))

    for M in sorted(df["M"].unique()):
        sub = df[df["M"] == M].sort_values("K")
        ax.errorbar(
            sub["K"],
            sub["success_mean"],
            yerr=1.96 * sub["success_se"],
            marker="o",
            capsize=4,
            linewidth=2.0,
            label=rf"$M={M}$",
        )

    ax.set_xlabel("Migration path length / stages, $K$")
    ax.set_ylabel("Secure migration success probability")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    _save(outpath)


def plot_overhead_curves(df: pd.DataFrame, outpath: str):
    fig, ax = plt.subplots(figsize=(7.0, 4.6))

    for M in sorted(df["M"].unique()):
        sub = df[df["M"] == M].sort_values("K")
        ax.plot(
            sub["K"],
            sub["avg_reroutes"],
            marker="o",
            linewidth=2.0,
            label=rf"$M={M}$",
        )

    ax.set_xlabel("Migration path length / stages, $K$")
    ax.set_ylabel("Average reroutes per migration")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    _save(outpath)


def plot_rerouting_gain(df: pd.DataFrame, outpath: str):
    success = _pivot(df, "success_mean")
    success_se = _pivot(df, "success_se")

    if 1 not in success.columns:
        raise ValueError("Rerouting gain plot requires M=1 baseline in the CSV.")

    baseline = success[1]
    baseline_se = success_se[1]

    fig, ax = plt.subplots(figsize=(7.0, 4.6))

    for M in sorted(success.columns):
        if int(M) == 1:
            continue

        gain = success[M] - baseline
        gain_se = np.sqrt(success_se[M] ** 2 + baseline_se ** 2)

        ax.errorbar(
            success.index,
            gain,
            yerr=1.96 * gain_se,
            marker="o",
            capsize=4,
            linewidth=2.0,
            label=rf"$M={M}$ vs. $M=1$",
        )

    ax.axhline(0.0, linestyle="--", linewidth=1.2, alpha=0.75)

    ax.set_xlabel("Migration path length / stages, $K$")
    ax.set_ylabel(r"Marginal success gain $\Delta P_{\mathrm{succ}}$")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    _save(outpath)


def plot_rerouting_gain_heatmap(df: pd.DataFrame, outpath: str):
    gain = _rerouting_gain_matrix(df)
    values = gain.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(6.8, 4.8))

    im = ax.imshow(
        values,
        origin="lower",
        aspect="auto",
        vmin=0.0,
        vmax=max(1e-9, float(np.nanmax(values))),
    )

    ax.set_xticks(np.arange(len(gain.columns)))
    ax.set_yticks(np.arange(len(gain.index)))

    ax.set_xticklabels([str(x) for x in gain.columns])
    ax.set_yticklabels([str(x) for x in gain.index])

    ax.set_xlabel("Number of candidate secure-hop paths, $M$")
    ax.set_ylabel("Migration path length / stages, $K$")
    ax.set_title("(d) Marginal success gain from rerouting flexibility", loc="left")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$\Delta P_{\mathrm{succ}}$ relative to $M=1$")

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = values[i, j]
            ax.text(
                j,
                i,
                f"{val:.3f}",
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
            )

    _save(outpath)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--outdir", type=str, required=True)
    args = parser.parse_args()

    _ensure_dir(args.outdir)
    df = _read_csv(args.csv)

    plot_combined_heatmaps(
        df,
        outpath=os.path.join(args.outdir, "fig_scalability_heatmaps_combined.pdf"),
    )

    plot_heatmap(
        df,
        metric="success_mean",
        outpath=os.path.join(args.outdir, "fig_scalability_success_heatmap.pdf"),
        title="(a) Secure migration success probability",
        cbar_label="Success probability",
        vmin=0.0,
        vmax=1.0,
        percent=False,
    )

    plot_heatmap(
        df,
        metric="severe_mean",
        outpath=os.path.join(args.outdir, "fig_scalability_severe_heatmap.pdf"),
        title="(b) Severe compromise probability",
        cbar_label="Severe compromise probability",
        vmin=0.0,
        vmax=None,
        percent=False,
    )

    plot_heatmap(
        df,
        metric="avg_reroutes",
        outpath=os.path.join(args.outdir, "fig_scalability_reroute_heatmap.pdf"),
        title="(c) Rerouting overhead",
        cbar_label="Average reroutes per migration",
        vmin=0.0,
        vmax=None,
        percent=False,
    )

    plot_degradation_curves(
        df,
        outpath=os.path.join(args.outdir, "fig_scalability_success_degradation.pdf"),
    )

    plot_overhead_curves(
        df,
        outpath=os.path.join(args.outdir, "fig_scalability_reroute_degradation.pdf"),
    )

    plot_rerouting_gain(
        df,
        outpath=os.path.join(args.outdir, "fig_scalability_rerouting_gain.pdf"),
    )

    plot_rerouting_gain_heatmap(
        df,
        outpath=os.path.join(args.outdir, "fig_scalability_rerouting_gain_heatmap.pdf"),
    )

    print("[INFO] Done.")


if __name__ == "__main__":
    main()