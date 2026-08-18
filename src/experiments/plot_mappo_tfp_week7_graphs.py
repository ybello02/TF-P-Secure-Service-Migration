from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


Z = 1.96
ROLLING_WINDOW = 7
EXPLOIT_WINDOW = 11
FINAL_WINDOW = 20


def _ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def _read_csv(path: str) -> pd.DataFrame:
    print(f"[INFO] Reading: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path)
    print(f"[INFO] Loaded shape={df.shape}")
    return df


def _save(outpath: str) -> None:
    _ensure_dir(os.path.dirname(outpath))
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved: {outpath}")


def _smooth(x, window: int = ROLLING_WINDOW):
    return (
        pd.Series(np.asarray(x, dtype=float))
        .rolling(window, min_periods=1)
        .mean()
        .to_numpy()
    )


def _finite_series(s: pd.Series) -> np.ndarray:
    y = s.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    return y.to_numpy(dtype=float)


def _final_mean_err(df: pd.DataFrame, mean_col: str, se_col: str | None, final_window: int):
    tail = df.tail(min(final_window, len(df)))
    mean = float(tail[mean_col].mean())

    if se_col is not None and se_col in tail.columns:
        err = Z * float(np.sqrt(np.mean(tail[se_col].to_numpy(float) ** 2)))
    else:
        vals = tail[mean_col].to_numpy(float)
        err = Z * float(np.std(vals, ddof=1) / np.sqrt(max(len(vals), 1))) if len(vals) > 1 else 0.0

    return mean, err


def _label_bars(ax, bars, values, errors=None, fmt="{:.3f}", pct=False):
    if errors is None:
        errors = np.zeros_like(values, dtype=float)

    ymax = ax.get_ylim()[1]

    for i, b in enumerate(bars):
        val = float(values[i])
        err = float(errors[i])
        label = f"{val:.2f}%" if pct else fmt.format(val)

        ax.text(
            b.get_x() + b.get_width() / 2,
            val + err + 0.025 * ymax,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )


def _get_mappo_value_series(df_mappo: pd.DataFrame) -> np.ndarray:
    if "V_current" in df_mappo.columns:
        return _finite_series(df_mappo["V_current"])
    if "return_mean" in df_mappo.columns:
        return _finite_series(df_mappo["return_mean"])
    raise ValueError("MAPPO CSV must contain either V_current or return_mean.")


def plot_success_probability_bar(
    tfp_csv: str,
    mappo_csv: str,
    outpath: str,
    final_window: int = FINAL_WINDOW,
) -> None:
    df_tfp = _read_csv(tfp_csv)
    df_mappo = _read_csv(mappo_csv)

    tfp_succ, tfp_succ_err = _final_mean_err(
        df_tfp, "succ_tfp_adapt_mean", "succ_tfp_adapt_se", final_window
    )
    mappo_succ, mappo_succ_err = _final_mean_err(
        df_mappo, "success_mean", "success_se", final_window
    )

    labels = ["T-FP", "MAPPO"]
    means = np.array([tfp_succ, mappo_succ], dtype=float)
    errs = np.array([tfp_succ_err, mappo_succ_err], dtype=float)

    colors = ["#1f77b4", "#ff7f0e"]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    bars = ax.bar(
        x,
        means,
        width=0.42,
        yerr=errs,
        capsize=6,
        color=colors,
        alpha=0.90,
        edgecolor="black",
        linewidth=0.7,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Secure migration success probability")
    ax.set_xlabel(f"Final-window average over last {final_window} iterations")
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.grid(True, axis="y", alpha=0.3)

    _label_bars(ax, bars, means, errs)

    _save(outpath)


def plot_value_convergence_curve(
    tfp_exploit_csv: str,
    mappo_csv: str,
    outpath: str,
) -> None:
    df_tfp = _read_csv(tfp_exploit_csv)
    df_mappo = _read_csv(mappo_csv)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    ax.plot(
        df_tfp["iteration"],
        _smooth(df_tfp["V_current"], window=5),
        linewidth=2.3,
        label=r"T-FP $V(\bar{\pi}_D,\bar{\pi}_A)$",
    )

    mappo_val = _get_mappo_value_series(df_mappo)

    ax.plot(
        df_mappo["iter"],
        _smooth(mappo_val, window=9),
        linewidth=2.3,
        linestyle="--",
        label=r"MAPPO $V(\pi_D,\pi_A)$",
    )

    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Expected discounted defender return")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    _save(outpath)


def plot_exploitability_comparison(
    tfp_exploit_csv: str,
    mappo_csv: str,
    outpath: str,
) -> None:
    df_tfp = _read_csv(tfp_exploit_csv)
    df_mappo = _read_csv(mappo_csv)

    if "delta_hat" not in df_mappo.columns:
        raise ValueError("MAPPO CSV does not contain delta_hat. Re-run updated run_mappo_baseline.py.")

    x_tfp = df_tfp["iteration"].to_numpy()
    y_tfp = _finite_series(df_tfp["delta_hat"])

    x_mappo = df_mappo["iter"].to_numpy()
    y_mappo = _finite_series(df_mappo["delta_hat"])

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    ax.plot(x_tfp, y_tfp, linewidth=1.0, alpha=0.18)
    ax.plot(x_mappo, y_mappo, linewidth=1.0, alpha=0.18, linestyle="--")

    ax.plot(
        x_tfp,
        _smooth(y_tfp, window=EXPLOIT_WINDOW),
        linewidth=2.4,
        label=r"T-FP $\hat{\delta}$",
    )
    ax.plot(
        x_mappo,
        _smooth(y_mappo, window=EXPLOIT_WINDOW),
        linewidth=2.4,
        linestyle="--",
        label=r"MAPPO $\hat{\delta}$",
    )

    ax.set_xlabel("Training iteration")
    ax.set_ylabel(r"Approximate exploitability $\hat{\delta}$")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    _save(outpath)


def plot_convergence_combined(
    tfp_exploit_csv: str,
    mappo_csv: str,
    outpath: str,
) -> None:
    """
    Combined T-FP vs MAPPO convergence figure:
      (a) approximate exploitability
      (b) expected discounted defender return
    """
    df_tfp = _read_csv(tfp_exploit_csv)
    df_mappo = _read_csv(mappo_csv)

    if "delta_hat" not in df_mappo.columns:
        raise ValueError("MAPPO CSV does not contain delta_hat. Re-run updated run_mappo_baseline.py.")

    x_tfp = df_tfp["iteration"].to_numpy()
    x_mappo = df_mappo["iter"].to_numpy()

    y_tfp_delta = _finite_series(df_tfp["delta_hat"])
    y_mappo_delta = _finite_series(df_mappo["delta_hat"])

    y_tfp_value = _finite_series(df_tfp["V_current"])
    y_mappo_value = _get_mappo_value_series(df_mappo)

    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # (a) Exploitability
    axs[0].plot(x_tfp, y_tfp_delta, linewidth=1.0, alpha=0.16)
    axs[0].plot(x_mappo, y_mappo_delta, linewidth=1.0, alpha=0.16, linestyle="--")

    axs[0].plot(
        x_tfp,
        _smooth(y_tfp_delta, window=EXPLOIT_WINDOW),
        linewidth=2.4,
        label="T-FP",
    )
    axs[0].plot(
        x_mappo,
        _smooth(y_mappo_delta, window=EXPLOIT_WINDOW),
        linewidth=2.4,
        linestyle="--",
        label="MAPPO",
    )

    axs[0].set_title("(a) Approximate exploitability", loc="left")
    axs[0].set_xlabel("Training iteration")
    axs[0].set_ylabel(r"Approximate exploitability $\hat{\delta}$")
    axs[0].set_ylim(bottom=0.0)
    axs[0].grid(True, alpha=0.3)
    axs[0].legend(loc="best")

    # (b) Value / return
    axs[1].plot(
        x_tfp,
        _smooth(y_tfp_value, window=5),
        linewidth=2.4,
        label=r"T-FP $V(\bar{\pi}_D,\bar{\pi}_A)$",
    )

    axs[1].plot(
        x_mappo,
        _smooth(y_mappo_value, window=9),
        linewidth=2.4,
        linestyle="--",
        label=r"MAPPO $V(\pi_D,\pi_A)$",
    )

    axs[1].set_title("(b) Expected discounted defender return", loc="left")
    axs[1].set_xlabel("Training iteration")
    axs[1].set_ylabel("Expected discounted defender return")
    axs[1].grid(True, alpha=0.3)
    axs[1].legend(loc="best")

    fig.suptitle("T-FP vs MAPPO convergence comparison", fontsize=12, y=0.995)

    _save(outpath)


def plot_final_window_performance_summary(
    tfp_csv: str,
    mappo_csv: str,
    outpath: str,
    final_window: int = FINAL_WINDOW,
) -> None:
    df_tfp = _read_csv(tfp_csv)
    df_mappo = _read_csv(mappo_csv)

    labels = ["T-FP", "MAPPO"]
    colors = ["#1f77b4", "#ff7f0e"]
    x = np.arange(2)
    bar_width = 0.42

    metrics = []

    tfp_succ, tfp_succ_err = _final_mean_err(df_tfp, "succ_tfp_adapt_mean", "succ_tfp_adapt_se", final_window)
    mappo_succ, mappo_succ_err = _final_mean_err(df_mappo, "success_mean", "success_se", final_window)
    metrics.append(("(a) Secure migration success", "Success probability",
                    np.array([tfp_succ, mappo_succ]), np.array([tfp_succ_err, mappo_succ_err]), (0.0, 1.0), False))

    tfp_sev, tfp_sev_err = _final_mean_err(df_tfp, "severe_tfp_adapt_mean", "severe_tfp_adapt_se", final_window)
    mappo_sev, mappo_sev_err = _final_mean_err(df_mappo, "severe_mean", "severe_se", final_window)
    metrics.append(("(b) Severe compromise", "Severe compromise (%)",
                    100.0 * np.array([tfp_sev, mappo_sev]), 100.0 * np.array([tfp_sev_err, mappo_sev_err]), None, True))

    tfp_rer, tfp_rer_err = _final_mean_err(df_tfp, "avg_reroutes_tfp_adapt", None, final_window)
    mappo_rer, mappo_rer_err = _final_mean_err(df_mappo, "avg_reroutes", None, final_window)
    metrics.append(("(c) Rerouting overhead", "Average reroutes per migration",
                    np.array([tfp_rer, mappo_rer]), np.array([tfp_rer_err, mappo_rer_err]), None, False))

    tfp_stop, tfp_stop_err = _final_mean_err(df_tfp, "stop_tfp_adapt_mean", None, final_window)
    mappo_stop, mappo_stop_err = _final_mean_err(df_mappo, "stop_rate", None, final_window)
    metrics.append(("(d) Stop activation", "Stopping rate",
                    np.array([tfp_stop, mappo_stop]), np.array([tfp_stop_err, mappo_stop_err]), (0.0, 1.0), False))

    fig, axs = plt.subplots(2, 2, figsize=(9.8, 6.8))
    axs = axs.flatten()

    for ax, (title, ylabel, means, errs, fixed_ylim, pct) in zip(axs, metrics):
        bars = ax.bar(
            x,
            means,
            width=bar_width,
            yerr=errs,
            capsize=5,
            color=colors,
            alpha=0.90,
            edgecolor="black",
            linewidth=0.7,
        )

        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(True, axis="y", alpha=0.28)

        if fixed_ylim is not None:
            ax.set_ylim(*fixed_ylim)
        else:
            ymax = max(1e-9, float(np.max(means + errs)))
            ax.set_ylim(0.0, ymax * 1.25 + 1e-9)

        _label_bars(ax, bars, means, errs, pct=pct)

    fig.suptitle(
        f"T-FP vs MAPPO: final-window average over last {final_window} iterations",
        y=0.992,
        fontsize=12,
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.10,
        top=0.90,
        wspace=0.25,
        hspace=0.34,
    )

    _save(outpath)


def plot_combined_week7_summary(
    tfp_csv: str,
    tfp_exploit_csv: str,
    mappo_csv: str,
    outpath: str,
    final_window: int = FINAL_WINDOW,
) -> None:
    df_tfp = _read_csv(tfp_csv)
    df_tfp_exp = _read_csv(tfp_exploit_csv)
    df_mappo = _read_csv(mappo_csv)

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))

    tfp_succ, tfp_succ_err = _final_mean_err(df_tfp, "succ_tfp_adapt_mean", "succ_tfp_adapt_se", final_window)
    mappo_succ, mappo_succ_err = _final_mean_err(df_mappo, "success_mean", "success_se", final_window)

    x = np.arange(2)
    bars = axs[0].bar(
        x,
        [tfp_succ, mappo_succ],
        width=0.42,
        yerr=[tfp_succ_err, mappo_succ_err],
        capsize=5,
        color=["#1f77b4", "#ff7f0e"],
        alpha=0.90,
        edgecolor="black",
        linewidth=0.7,
    )
    axs[0].set_title("(a) Final-window success", loc="left")
    axs[0].set_ylabel("Success probability")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(["T-FP", "MAPPO"])
    axs[0].set_ylim(0.0, 1.0)
    axs[0].grid(True, axis="y", alpha=0.3)
    _label_bars(axs[0], bars, np.array([tfp_succ, mappo_succ]), np.array([tfp_succ_err, mappo_succ_err]))

    axs[1].plot(
        df_tfp_exp["iteration"],
        _smooth(df_tfp_exp["V_current"], window=5),
        linewidth=2.2,
        label="T-FP",
    )

    mappo_val = _get_mappo_value_series(df_mappo)

    axs[1].plot(
        df_mappo["iter"],
        _smooth(mappo_val, window=9),
        linewidth=2.2,
        linestyle="--",
        label="MAPPO",
    )
    axs[1].set_title("(b) Expected discounted return", loc="left")
    axs[1].set_xlabel("Training iteration")
    axs[1].set_ylabel("Expected return")
    axs[1].grid(True, alpha=0.3)
    axs[1].legend(loc="best")

    y_tfp = _finite_series(df_tfp_exp["delta_hat"])
    y_mappo = _finite_series(df_mappo["delta_hat"])

    axs[2].plot(df_tfp_exp["iteration"], y_tfp, linewidth=1.0, alpha=0.18)
    axs[2].plot(df_mappo["iter"], y_mappo, linewidth=1.0, alpha=0.18, linestyle="--")

    axs[2].plot(
        df_tfp_exp["iteration"],
        _smooth(y_tfp, window=EXPLOIT_WINDOW),
        linewidth=2.2,
        label="T-FP",
    )
    axs[2].plot(
        df_mappo["iter"],
        _smooth(y_mappo, window=EXPLOIT_WINDOW),
        linewidth=2.2,
        linestyle="--",
        label="MAPPO",
    )

    axs[2].set_title("(c) Approx. exploitability", loc="left")
    axs[2].set_xlabel("Training iteration")
    axs[2].set_ylabel(r"$\hat{\delta}$")
    axs[2].set_ylim(bottom=0.0)
    axs[2].grid(True, alpha=0.3)
    axs[2].legend(loc="best")

    _save(outpath)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--tfp_csv", type=str, required=True)
    parser.add_argument("--tfp_exploit_csv", type=str, required=True)
    parser.add_argument("--mappo_csv", type=str, required=True)
    parser.add_argument("--outdir", type=str, required=True)
    parser.add_argument("--final_window", type=int, default=FINAL_WINDOW)

    args = parser.parse_args()

    _ensure_dir(args.outdir)

    plot_success_probability_bar(
        tfp_csv=args.tfp_csv,
        mappo_csv=args.mappo_csv,
        outpath=os.path.join(args.outdir, "fig_tfp_vs_mappo_success_bar.pdf"),
        final_window=args.final_window,
    )

    plot_value_convergence_curve(
        tfp_exploit_csv=args.tfp_exploit_csv,
        mappo_csv=args.mappo_csv,
        outpath=os.path.join(args.outdir, "fig_tfp_vs_mappo_value_curve.pdf"),
    )

    plot_exploitability_comparison(
        tfp_exploit_csv=args.tfp_exploit_csv,
        mappo_csv=args.mappo_csv,
        outpath=os.path.join(args.outdir, "fig_tfp_vs_mappo_exploitability_curve.pdf"),
    )

    plot_convergence_combined(
        tfp_exploit_csv=args.tfp_exploit_csv,
        mappo_csv=args.mappo_csv,
        outpath=os.path.join(args.outdir, "fig_tfp_vs_mappo_convergence_combined.pdf"),
    )

    plot_final_window_performance_summary(
        tfp_csv=args.tfp_csv,
        mappo_csv=args.mappo_csv,
        outpath=os.path.join(args.outdir, "fig_tfp_vs_mappo_final_window_summary.pdf"),
        final_window=args.final_window,
    )

    plot_combined_week7_summary(
        tfp_csv=args.tfp_csv,
        tfp_exploit_csv=args.tfp_exploit_csv,
        mappo_csv=args.mappo_csv,
        outpath=os.path.join(args.outdir, "fig_tfp_vs_mappo_week7_summary.pdf"),
        final_window=args.final_window,
    )

    print("[INFO] Done.")


if __name__ == "__main__":
    main()