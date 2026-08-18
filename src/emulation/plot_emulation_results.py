from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


Z = 1.96


def _ensure_dir(path: str):
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def _save(path: str):
    _ensure_dir(os.path.dirname(path))
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved: {path}")


def _binom_se(p: float, n: int) -> float:
    return float(np.sqrt(max(p * (1.0 - p), 1e-12) / max(n, 1)))


def _mean_se(series: pd.Series):
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    if len(vals) == 0:
        return np.nan, 0.0
    mean = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return mean, se


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for scenario, g in df.groupby("scenario"):
        n = len(g)

        success = float(g["success"].mean())
        severe = float(g["severe_compromised"].mean())
        stopped = float(g["stopped"].mean())
        reroutes = float(g["reroutes"].mean())

        latency, latency_se = _mean_se(g["detection_latency"])

        if "pep_counter_delta" in g.columns:
            pep_counter, pep_counter_se = _mean_se(g["pep_counter_delta"])
        else:
            pep_counter, pep_counter_se = np.nan, 0.0

        if "pep_alerts" in g.columns:
            pep_alerts, pep_alerts_se = _mean_se(g["pep_alerts"])
        else:
            pep_alerts, pep_alerts_se = np.nan, 0.0

        rows.append({
            "scenario": scenario,
            "n": n,
            "success": success,
            "success_se": _binom_se(success, n),
            "severe": severe,
            "severe_se": _binom_se(severe, n),
            "stopped": stopped,
            "stopped_se": _binom_se(stopped, n),
            "reroutes": reroutes,
            "reroutes_se": _mean_se(g["reroutes"])[1],
            "latency": latency,
            "latency_se": latency_se,
            "pep_counter_delta": pep_counter,
            "pep_counter_delta_se": pep_counter_se,
            "pep_alerts": pep_alerts,
            "pep_alerts_se": pep_alerts_se,
        })

    out = pd.DataFrame(rows)

    order = ["static_no_reroute", "tfp_reroute_enabled"]
    out["order"] = out["scenario"].apply(lambda x: order.index(x) if x in order else 99)
    out = out.sort_values("order").drop(columns=["order"]).reset_index(drop=True)

    return out


def _labels(summary: pd.DataFrame):
    label_map = {
        "static_no_reroute": "Static\nNo reroute",
        "tfp_reroute_enabled": "T-FP\nReroute-enabled",
    }
    return summary["scenario"].map(label_map).fillna(summary["scenario"]).to_list()


def _bar_panel(
    ax,
    summary: pd.DataFrame,
    title: str,
    ylabel: str,
    col: str,
    se_col: str | None = None,
    ylim=None,
    pct: bool = False,
    colors=None,
):
    labels = _labels(summary)
    x = np.arange(len(summary))

    if colors is None:
        colors = ["#9ecae1", "#1f77b4"]

    values = summary[col].to_numpy(float)
    if pct:
        values = 100.0 * values

    if se_col is not None and se_col in summary.columns:
        errs = Z * summary[se_col].to_numpy(float)
        if pct:
            errs = 100.0 * errs
    else:
        errs = np.zeros_like(values)

    bars = ax.bar(
        x,
        values,
        yerr=errs if se_col is not None else None,
        width=0.42,
        capsize=5 if se_col is not None else 0,
        color=colors[:len(x)],
        edgecolor="black",
        linewidth=0.7,
        alpha=0.90,
    )

    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(True, axis="y", alpha=0.28)

    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        finite = np.isfinite(values + errs)
        ymax = max(1e-9, float(np.max((values + errs)[finite]))) if np.any(finite) else 1.0
        ax.set_ylim(0.0, ymax * 1.28 + 1e-9)

    for i, b in enumerate(bars):
        if not np.isfinite(values[i]):
            label = "N/A"
            y = 0.02 * ax.get_ylim()[1]
        else:
            label = f"{values[i]:.2f}%" if pct else f"{values[i]:.3f}"
            y = values[i] + errs[i] + 0.025 * ax.get_ylim()[1]

        ax.text(
            b.get_x() + b.get_width() / 2,
            y,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    return bars


def _get_value(summary: pd.DataFrame, scenario: str, col: str) -> float:
    row = summary[summary["scenario"] == scenario]
    if row.empty:
        return np.nan
    return float(row.iloc[0][col])


def _annotate_gain(ax, text: str, y_frac: float = 0.88):
    ax.text(
        0.5,
        y_frac,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="gray", alpha=0.85),
    )


def plot_summary(summary: pd.DataFrame, outpath: str):
    fig, axs = plt.subplots(2, 3, figsize=(13.8, 7.2))
    axs = axs.flatten()

    # (a) Success probability
    _bar_panel(
        axs[0],
        summary,
        "(a) Emulated migration success",
        "Success probability",
        "success",
        "success_se",
        ylim=(0.0, 1.0),
    )

    static_success = _get_value(summary, "static_no_reroute", "success")
    tfp_success = _get_value(summary, "tfp_reroute_enabled", "success")
    if np.isfinite(static_success) and np.isfinite(tfp_success) and static_success > 0:
        gain_pct = 100.0 * (tfp_success - static_success) / static_success
        _annotate_gain(axs[0], rf"+{gain_pct:.1f}% success gain", y_frac=0.86)

    # (b) Severe compromise
    _bar_panel(
        axs[1],
        summary,
        "(b) Severe compromise",
        "Severe compromise (%)",
        "severe",
        "severe_se",
        pct=True,
    )

    static_severe = _get_value(summary, "static_no_reroute", "severe")
    tfp_severe = _get_value(summary, "tfp_reroute_enabled", "severe")
    if np.isfinite(static_severe) and np.isfinite(tfp_severe) and static_severe > 0:
        red_pct = 100.0 * (static_severe - tfp_severe) / static_severe
        _annotate_gain(axs[1], rf"{red_pct:.1f}% compromise reduction", y_frac=0.86)

    # (c) Stopping rate
    _bar_panel(
        axs[2],
        summary,
        "(c) Stopping rate",
        "Stopping rate",
        "stopped",
        "stopped_se",
        ylim=(0.0, 1.0),
    )

    # (d) Rerouting overhead
    _bar_panel(
        axs[3],
        summary,
        "(d) Rerouting overhead",
        "Average reroutes per migration",
        "reroutes",
        "reroutes_se",
    )

    # (e) Detection latency
    _bar_panel(
        axs[4],
        summary,
        "(e) Detection latency",
        "Mean latency after compromise stage",
        "latency",
        "latency_se",
    )

    # (f) PEP/iptables alerts
    _bar_panel(
        axs[5],
        summary,
        "(f) PEP checkpoint telemetry",
        "Mean alerts per migration",
        "pep_alerts",
        "pep_alerts_se",
    )

    fig.suptitle(
        "Hybrid Containernet emulation with Dockerized PEP checkpoints and iptables telemetry",
        fontsize=12,
        y=0.995,
    )

    fig.subplots_adjust(
        left=0.06,
        right=0.98,
        bottom=0.10,
        top=0.90,
        wspace=0.28,
        hspace=0.38,
    )

    _save(outpath)


def plot_security_overhead_tradeoff(summary: pd.DataFrame, outpath: str):
    static_severe = _get_value(summary, "static_no_reroute", "severe")
    tfp_severe = _get_value(summary, "tfp_reroute_enabled", "severe")
    tfp_reroutes = _get_value(summary, "tfp_reroute_enabled", "reroutes")
    static_reroutes = _get_value(summary, "static_no_reroute", "reroutes")

    fig, ax = plt.subplots(figsize=(6.8, 4.5))

    ax.scatter(
        [static_reroutes],
        [100.0 * static_severe],
        s=110,
        label="Static no reroute",
        marker="o",
    )

    ax.scatter(
        [tfp_reroutes],
        [100.0 * tfp_severe],
        s=130,
        label="T-FP reroute-enabled",
        marker="s",
    )

    ax.annotate(
        "Static",
        (static_reroutes, 100.0 * static_severe),
        textcoords="offset points",
        xytext=(8, 8),
        fontsize=9,
        fontweight="bold",
    )

    ax.annotate(
        "T-FP",
        (tfp_reroutes, 100.0 * tfp_severe),
        textcoords="offset points",
        xytext=(8, -14),
        fontsize=9,
        fontweight="bold",
    )

    if static_severe > 0:
        red_pct = 100.0 * (static_severe - tfp_severe) / static_severe
        ax.set_title(
            rf"Security--overhead tradeoff: {red_pct:.1f}% severe-compromise reduction",
            loc="left",
        )
    else:
        ax.set_title("Security--overhead tradeoff", loc="left")

    ax.set_xlabel("Average reroutes per migration")
    ax.set_ylabel("Severe compromise probability (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    xmin = min(static_reroutes, tfp_reroutes)
    xmax = max(static_reroutes, tfp_reroutes)
    ymin = min(100.0 * static_severe, 100.0 * tfp_severe)
    ymax = max(100.0 * static_severe, 100.0 * tfp_severe)

    ax.set_xlim(max(0.0, xmin - 0.15), xmax + 0.25)
    ax.set_ylim(max(0.0, ymin - 1.5), ymax + 2.5)

    _save(outpath)


def plot_telemetry_detail(summary: pd.DataFrame, outpath: str):
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.2))

    _bar_panel(
        axs[0],
        summary,
        "(a) iptables packet-counter activity",
        "Mean packet-counter delta",
        "pep_counter_delta",
        "pep_counter_delta_se",
    )

    _bar_panel(
        axs[1],
        summary,
        "(b) Poisson alert realization",
        "Mean alerts per migration",
        "pep_alerts",
        "pep_alerts_se",
    )

    fig.suptitle("PEP checkpoint telemetry extracted from iptables counters", fontsize=12, y=0.995)

    _save(outpath)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--outdir", type=str, required=True)
    args = parser.parse_args()

    _ensure_dir(args.outdir)

    df = pd.read_csv(args.csv)
    summary = summarize(df)

    summary_path = os.path.join(args.outdir, "emulation_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"[INFO] Saved summary: {summary_path}")

    plot_summary(
        summary,
        os.path.join(args.outdir, "fig_emulation_summary.pdf"),
    )

    plot_security_overhead_tradeoff(
        summary,
        os.path.join(args.outdir, "fig_emulation_security_overhead_tradeoff.pdf"),
    )

    plot_telemetry_detail(
        summary,
        os.path.join(args.outdir, "fig_emulation_iptables_telemetry.pdf"),
    )

    print("[INFO] Done.")


if __name__ == "__main__":
    main()