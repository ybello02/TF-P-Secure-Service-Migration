from __future__ import annotations

import os
import argparse
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


Z = 1.96
ROLLING_WINDOW = 3


def _ensure_dir(p: str) -> None:
    if p and not os.path.exists(p):
        os.makedirs(p, exist_ok=True)


def _read_csv(path: str) -> pd.DataFrame:
    print(f"[INFO] Reading CSV: {path}")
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


def _smooth(y, window: int = ROLLING_WINDOW):
    y = pd.Series(np.asarray(y, dtype=float))
    return y.rolling(window, min_periods=1).mean().to_numpy()


def _adaptive_ylim(values, pad_frac: float = 0.12, hard_bounds=(0.0, 1.0)):
    vals = np.concatenate([np.asarray(v, dtype=float) for v in values])
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return hard_bounds

    ymin = float(vals.min())
    ymax = float(vals.max())

    if abs(ymax - ymin) < 1e-9:
        ymin -= 0.03
        ymax += 0.03
    else:
        pad = pad_frac * (ymax - ymin)
        ymin -= pad
        ymax += pad

    if hard_bounds is not None:
        ymin = max(hard_bounds[0], ymin)
        ymax = min(hard_bounds[1], ymax)

    if ymax - ymin < 0.05 and hard_bounds is not None:
        mid = 0.5 * (ymin + ymax)
        ymin = max(hard_bounds[0], mid - 0.04)
        ymax = min(hard_bounds[1], mid + 0.04)

    return ymin, ymax


def _plot_mean_ci(ax, x, mean, se, label, smooth=True):
    m = np.asarray(mean, dtype=float)
    s = np.asarray(se, dtype=float)
    m_plot = _smooth(m) if smooth else m

    ax.plot(x, m_plot, linewidth=2.0, label=label)
    ax.fill_between(x, m - Z * s, m + Z * s, alpha=0.15)


def _centroid(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.mean(x)), float(np.mean(y))


def _final_window_mean_se(df: pd.DataFrame, mean_col: str, se_col: str | None, final_window: int):
    tail = df.tail(min(final_window, len(df)))
    mean = float(tail[mean_col].mean())

    if se_col is not None and se_col in tail.columns:
        err = Z * float(np.sqrt(np.mean(tail[se_col].to_numpy(float) ** 2)))
    else:
        vals = tail[mean_col].to_numpy(float)
        err = Z * float(np.std(vals, ddof=1) / np.sqrt(max(len(vals), 1))) if len(vals) > 1 else 0.0

    return mean, err


def _final_window_stats(df: pd.DataFrame, metric: str, scenario: str, final_window: int):
    max_iter = int(df["iter"].max())
    start_iter = max(0, max_iter - final_window + 1)
    tail = df[(df["iter"] >= start_iter) & (df["defender_action_space"] == scenario)]

    vals = tail[metric].to_numpy(float)
    mean = float(np.mean(vals))

    if metric.endswith("_mean"):
        se_col = metric.replace("_mean", "_se")
        if se_col in tail.columns:
            err = Z * float(np.sqrt(np.mean(tail[se_col].to_numpy(float) ** 2)))
        else:
            err = 0.0
    else:
        err = Z * float(np.std(vals, ddof=1) / np.sqrt(max(len(vals), 1))) if len(vals) > 1 else 0.0

    return mean, err


def plot_success(csv_path: str, outpath: str, final_window: int = 20) -> None:
    df = _read_csv(csv_path)

    labels = [
        "T-FP\nAdaptive",
        "T-FP\nStatic",
        "Baseline\nAdaptive",
    ]

    mean_cols = [
        "succ_tfp_adapt_mean",
        "succ_tfp_static_mean",
        "succ_base_adapt_mean",
    ]

    se_cols = [
        "succ_tfp_adapt_se",
        "succ_tfp_static_se",
        "succ_base_adapt_se",
    ]

    vals = [
        _final_window_mean_se(df, m, s, final_window)
        for m, s in zip(mean_cols, se_cols)
    ]

    means = np.array([v[0] for v in vals], dtype=float)
    errors = np.array([v[1] for v in vals], dtype=float)

    fig, ax = plt.subplots(figsize=(6.8, 4.4))

    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=errors, capsize=6, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Secure migration success probability")
    ax.set_xlabel(f"Final-window average over last {final_window} T-FP iterations")
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.grid(True, axis="y", alpha=0.3)

    for i, b in enumerate(bars):
        ypos = min(means[i] + errors[i] + 0.015, 0.985)
        ax.text(
            b.get_x() + b.get_width() / 2,
            ypos,
            f"{means[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    _save(outpath)


def plot_prevention(csv_path: str, outpath: str) -> None:
    df = _read_csv(csv_path)
    x = df["iter"].to_numpy()

    curves = [
        ("prev_tfp_adapt_mean", "prev_tfp_adapt_se", "T-FP vs adaptive attacker"),
        ("prev_tfp_static_mean", "prev_tfp_static_se", "T-FP vs static attacker"),
        ("prev_base_adapt_mean", "prev_base_adapt_se", "Baseline vs adaptive attacker"),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    yvals = []

    for mcol, secol, label in curves:
        m = df[mcol].to_numpy(float)
        se = df[secol].to_numpy(float)
        yvals.append(m)
        _plot_mean_ci(ax, x, m, se, label)

    ax.set_xlabel("T-FP iteration")
    ax.set_ylabel("Attack-prevention probability")
    ax.set_ylim(*_adaptive_ylim(yvals, hard_bounds=(0.0, 1.0)))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _save(outpath)


def plot_severe(csv_path: str, outpath: str) -> None:
    df = _read_csv(csv_path)
    x = df["iter"].to_numpy()

    curves = [
        ("severe_tfp_adapt_mean", "severe_tfp_adapt_se", "T-FP vs adaptive attacker"),
        ("severe_tfp_static_mean", "severe_tfp_static_se", "T-FP vs static attacker"),
        ("severe_base_adapt_mean", "severe_base_adapt_se", "Baseline vs adaptive attacker"),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    yvals = []

    for mcol, secol, label in curves:
        m = df[mcol].to_numpy(float)
        se = df[secol].to_numpy(float)
        yvals.append(m)
        _plot_mean_ci(ax, x, m, se, label)

    ax.set_xlabel("T-FP iteration")
    ax.set_ylabel("Severe compromise probability")
    ax.set_ylim(*_adaptive_ylim(yvals, hard_bounds=(0.0, 1.0)))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _save(outpath)


def plot_action_dynamics(csv_path: str, outpath: str) -> None:
    df = _read_csv(csv_path)
    x = df["iter"].to_numpy()

    cont = _smooth(df["continue_tfp_adapt_mean"])
    reroute = _smooth(df["reroute_tfp_adapt_mean"])
    stop = _smooth(df["stop_tfp_adapt_mean"])

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)

    axs[0].plot(x, cont, linewidth=2.2, label=r"$a_t^D=\mathsf{C}$")
    axs[0].set_title("(a) Continuation behavior", loc="left")
    axs[0].set_xlabel("T-FP iteration")
    axs[0].set_ylabel("Action activation rate")
    axs[0].set_ylim(*_adaptive_ylim([cont], hard_bounds=(0.0, 1.0)))
    axs[0].grid(True, alpha=0.3)
    axs[0].legend(loc="best")

    axs[1].plot(x, reroute, linewidth=2.2, label=r"$a_t^D=\mathsf{R}$")
    axs[1].plot(x, stop, linewidth=2.2, linestyle="--", label=r"$a_t^D=\mathsf{S}$")
    axs[1].set_title("(b) Security-control actions", loc="left")
    axs[1].set_xlabel("T-FP iteration")
    axs[1].set_ylabel("Action activation rate")
    axs[1].set_ylim(*_adaptive_ylim([reroute, stop], hard_bounds=(0.0, 1.0)))
    axs[1].grid(True, alpha=0.3)
    axs[1].legend(loc="best")

    _save(outpath)


def plot_threshold_evolution(csv_path: str, outpath: str) -> None:
    df = _read_csv(csv_path)
    x = df["iter"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    ax.plot(x, _smooth(df["theta_tfp_stop_last"]), linewidth=2.0, label=r"Stopping threshold $\theta_S$")
    ax.plot(x, _smooth(df["theta_tfp_reroute_last"]), linewidth=2.0, label=r"Rerouting threshold $\theta_R$")
    ax.plot(x, _smooth(df["theta_tfp_att_last"]), linewidth=2.0, label=r"Attacker threshold $\theta_A$")

    if "theta_baseline_stop" in df.columns:
        ax.axhline(
            float(df["theta_baseline_stop"].iloc[-1]),
            linestyle="--",
            linewidth=1.5,
            label=r"Baseline $\theta_S$",
        )

    ax.set_xlabel("T-FP iteration")
    ax.set_ylabel("Learned threshold")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _save(outpath)


def plot_security_overhead_tradeoff(csv_path: str, outpath: str) -> None:
    df = _read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    series = [
        ("avg_reroutes_tfp_adapt", "succ_tfp_adapt_mean", "T-FP vs adaptive attacker", "o"),
        ("avg_reroutes_tfp_static", "succ_tfp_static_mean", "T-FP vs static attacker", "s"),
        ("avg_reroutes_base_adapt", "succ_base_adapt_mean", "Baseline vs adaptive attacker", "^"),
    ]

    yvals = []

    for xcol, ycol, label, marker in series:
        x = df[xcol].to_numpy(float)
        y = df[ycol].to_numpy(float)
        yvals.append(y)

        ax.scatter(
            x,
            y,
            s=36,
            alpha=0.55,
            marker=marker,
            label=label,
        )

        cx, cy = _centroid(x, y)
        ax.scatter(
            [cx],
            [cy],
            s=130,
            marker=marker,
            edgecolors="black",
            linewidths=1.2,
            label=f"{label} centroid",
        )

    ax.set_xlabel("Average reroutes per migration")
    ax.set_ylabel("Secure migration success probability")
    ax.set_ylim(*_adaptive_ylim(yvals, hard_bounds=(0.0, 1.0)))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    _save(outpath)


def plot_policy_overlay(csv_path: str, outpath: str, show_thresholds: bool = True) -> None:
    df = _read_csv(csv_path)
    z = df["z"].to_numpy(float)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    line_c, = axs[0].plot(z, df["continue_prob_tfp_def"], linewidth=2.0, label=r"$\pi_D(\mathsf{C}\mid z_t^D)$")
    line_r, = axs[0].plot(z, df["reroute_prob_tfp_def"], linewidth=2.0, label=r"$\pi_D(\mathsf{R}\mid z_t^D)$")
    line_s, = axs[0].plot(z, df["stop_prob_tfp_def"], linewidth=2.0, label=r"$\pi_D(\mathsf{S}\mid z_t^D)$")
    line_b, = axs[0].plot(z, df["stop_prob_baseline_def"], linestyle="--", linewidth=2.0, label=r"Baseline $\pi_D(\mathsf{S})$")

    theta_s = float(df["theta_tfp_stop"].iloc[0])
    theta_r = float(df["theta_tfp_reroute"].iloc[0])
    theta_b = float(df["theta_baseline_stop"].iloc[0])
    theta_a = float(df["theta_tfp_att"].iloc[0])

    if show_thresholds:
        color_r = line_r.get_color()
        color_s = line_s.get_color()
        color_b = line_b.get_color()

        axs[0].axvline(theta_r, linestyle="--", linewidth=1.8, color=color_r, alpha=0.95)
        axs[0].axvline(theta_s, linestyle="-.", linewidth=1.8, color=color_s, alpha=0.95)
        axs[0].axvline(theta_b, linestyle=":", linewidth=1.8, color=color_b, alpha=0.95)

        axs[0].text(theta_r, 0.06, rf"$\theta_R={theta_r:.2f}$", rotation=90, color=color_r, ha="right", va="bottom", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))
        axs[0].text(theta_s, 0.06, rf"$\theta_S={theta_s:.2f}$", rotation=90, color=color_s, ha="right", va="bottom", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))
        axs[0].text(theta_b, 0.58, rf"$\theta_S^{{base}}={theta_b:.2f}$", rotation=90, color=color_b, ha="right", va="bottom", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))

    axs[0].set_title("(a) Defender threshold policy", loc="left")
    axs[0].set_xlabel(r"Aggregated risk score $z_t^D$")
    axs[0].set_ylabel("Action probability")
    axs[0].set_ylim(0.0, 1.0)
    axs[0].grid(True, alpha=0.3)
    axs[0].legend(loc="best", fontsize=9)

    line_a, = axs[1].plot(z, df["attack_prob_tfp_att"], linewidth=2.0, label=r"$\pi_A(\mathsf{A}\mid b_t^A)$")

    if show_thresholds:
        color_a = line_a.get_color()
        axs[1].axvline(theta_a, linestyle="--", linewidth=1.8, color=color_a, alpha=0.95)
        axs[1].text(theta_a, 0.08, rf"$\theta_A={theta_a:.2f}$", rotation=90, color=color_a, ha="right", va="bottom", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))

    axs[1].set_title("(b) Attacker threshold policy", loc="left")
    axs[1].set_xlabel(r"Detection-risk belief $b_t^A$")
    axs[1].grid(True, alpha=0.3)
    axs[1].legend(loc="best", fontsize=9)

    _save(outpath)


def plot_exploitability(csv_path: str, outpath: str) -> None:
    df = _read_csv(csv_path)
    x = df["iteration"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(x, _smooth(df["delta_hat"]), linewidth=2.0, label=r"Approx. exploitability $\hat{\delta}$")
    ax.plot(x, _smooth(df["delta_D"]), linestyle="--", linewidth=1.8, label=r"Defender term $\delta_D$")
    ax.plot(x, _smooth(df["delta_A"]), linestyle=":", linewidth=1.8, label=r"Attacker term $\delta_A$")

    ax.set_xlabel("T-FP iteration")
    ax.set_ylabel("Exploitability")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _save(outpath)


def plot_action_space_ablation(csv_path: str, outpath: str, final_window: int = 20) -> None:
    df = _read_csv(csv_path)

    scenarios = ["3-action {C,R,S}", "2-action {C,S}"]

    xtick_labels = [
        r"3-action defender" "\n" r"$a_t^D=\{\mathsf{C},\mathsf{R},\mathsf{S}\}$",
        r"2-action defender" "\n" r"$a_t^D=\{\mathsf{C},\mathsf{S}\}$",
    ]

    color_3act = "#1f77b4"
    color_2act = "#9ecae1"
    colors = [color_3act, color_2act]

    succ_3, succ_3_err = _final_window_stats(df, "success_mean", scenarios[0], final_window)
    succ_2, succ_2_err = _final_window_stats(df, "success_mean", scenarios[1], final_window)

    sev_3, sev_3_err = _final_window_stats(df, "severe_mean", scenarios[0], final_window)
    sev_2, sev_2_err = _final_window_stats(df, "severe_mean", scenarios[1], final_window)

    rer_3, rer_3_err = _final_window_stats(df, "avg_reroutes", scenarios[0], final_window)
    rer_2, rer_2_err = _final_window_stats(df, "avg_reroutes", scenarios[1], final_window)

    success_gain = succ_3 - succ_2
    security_gain_per_reroute = success_gain / max(rer_3 - rer_2, 1e-12)

    fig, axs = plt.subplots(2, 2, figsize=(10.0, 6.8))
    axs = axs.flatten()

    x = np.arange(2)
    BAR_WIDTH = 0.35

    panels = [
        ("(a) Secure migration success", "Success probability", np.array([succ_3, succ_2]), np.array([succ_3_err, succ_2_err]), (0.0, 1.0), "prob"),
        ("(b) Severe compromise", "Severe compromise (%)", 100.0 * np.array([sev_3, sev_2]), 100.0 * np.array([sev_3_err, sev_2_err]), None, "percent"),
        ("(c) Rerouting overhead", "Average reroutes per migration", np.array([rer_3, rer_2]), np.array([rer_3_err, rer_2_err]), None, "float"),
        ("(d) Security gain per reroute", r"$\Delta P_{\mathrm{succ}} / \Delta N_{\mathrm{reroute}}$", np.array([security_gain_per_reroute, 0.0]), np.array([0.0, 0.0]), None, "float"),
    ]

    for ax, (title, ylabel, means, errs, fixed_ylim, fmt) in zip(axs, panels):
        ax.bar(
            x,
            means,
            width=BAR_WIDTH,
            yerr=errs,
            capsize=5 if np.any(errs > 0) else 0,
            color=colors,
            alpha=0.92,
            edgecolor="black",
            linewidth=0.7,
        )

        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels)
        ax.grid(True, axis="y", alpha=0.28)

        if fixed_ylim is not None:
            ax.set_ylim(*fixed_ylim)
        else:
            ymax = max(1e-9, float(np.max(means + errs)))
            ax.set_ylim(0.0, ymax * 1.25 + 1e-9)

        for b in ax.patches:
            height = b.get_height()

            if height < 1e-12:
                label = "0.000"
            elif fmt == "percent":
                label = f"{height:.2f}%"
            else:
                label = f"{height:.3f}"

            ax.text(
                b.get_x() + b.get_width() / 2,
                height + 0.025 * max(1e-9, ax.get_ylim()[1]),
                label,
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle(
        f"Defender action-space ablation: final-window average over last {final_window} iterations",
        y=0.992,
        fontsize=12,
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.10,
        top=0.90,
        wspace=0.24,
        hspace=0.34,
    )

    _save(outpath)


def plot_tfp_vs_mappo(train_csv_path: str, mappo_csv_path: str, outpath: str, final_window: int = 20) -> None:
    df_tfp = _read_csv(train_csv_path)
    df_mappo = _read_csv(mappo_csv_path)

    labels = [
        "T-FP\nAdaptive",
        "MAPPO",
    ]

    color_tfp = "#1f77b4"
    color_mappo = "#ff7f0e"
    colors = [color_tfp, color_mappo]

    tfp_success, tfp_success_err = _final_window_mean_se(
        df_tfp, "succ_tfp_adapt_mean", "succ_tfp_adapt_se", final_window
    )
    mappo_success, mappo_success_err = _final_window_mean_se(
        df_mappo, "success_mean", "success_se", final_window
    )

    tfp_severe, tfp_severe_err = _final_window_mean_se(
        df_tfp, "severe_tfp_adapt_mean", "severe_tfp_adapt_se", final_window
    )
    mappo_severe, mappo_severe_err = _final_window_mean_se(
        df_mappo, "severe_mean", "severe_se", final_window
    )

    tfp_reroute, tfp_reroute_err = _final_window_mean_se(
        df_tfp, "avg_reroutes_tfp_adapt", None, final_window
    )
    mappo_reroute, mappo_reroute_err = _final_window_mean_se(
        df_mappo, "avg_reroutes", None, final_window
    )

    tfp_stop, tfp_stop_err = _final_window_mean_se(
        df_tfp, "stop_tfp_adapt_mean", None, final_window
    )
    mappo_stop, mappo_stop_err = _final_window_mean_se(
        df_mappo, "stop_rate", None, final_window
    )

    fig, axs = plt.subplots(2, 2, figsize=(9.8, 6.8))
    axs = axs.flatten()
    x = np.arange(2)
    BAR_WIDTH = 0.42

    panels = [
        (
            "(a) Secure migration success",
            "Success probability",
            np.array([tfp_success, mappo_success]),
            np.array([tfp_success_err, mappo_success_err]),
            (0.0, 1.0),
            "float",
        ),
        (
            "(b) Severe compromise",
            "Severe compromise (%)",
            100.0 * np.array([tfp_severe, mappo_severe]),
            100.0 * np.array([tfp_severe_err, mappo_severe_err]),
            None,
            "percent",
        ),
        (
            "(c) Rerouting overhead",
            "Average reroutes per migration",
            np.array([tfp_reroute, mappo_reroute]),
            np.array([tfp_reroute_err, mappo_reroute_err]),
            None,
            "float",
        ),
        (
            "(d) Stop activation",
            "Stopping rate",
            np.array([tfp_stop, mappo_stop]),
            np.array([tfp_stop_err, mappo_stop_err]),
            (0.0, 1.0),
            "float",
        ),
    ]

    for ax, (title, ylabel, means, errs, fixed_ylim, fmt) in zip(axs, panels):
        ax.bar(
            x,
            means,
            width=BAR_WIDTH,
            yerr=errs,
            capsize=5 if np.any(errs > 0) else 0,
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

        for b in ax.patches:
            height = b.get_height()
            if height < 1e-12:
                label = "0.000"
            elif fmt == "percent":
                label = f"{height:.2f}%"
            else:
                label = f"{height:.3f}"

            ax.text(
                b.get_x() + b.get_width() / 2,
                height + 0.025 * max(1e-9, ax.get_ylim()[1]),
                label,
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle(
        f"T-FP vs MAPPO baseline: final-window average over last {final_window} iterations",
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csvdir", type=str, required=True)
    parser.add_argument("--outdir", type=str, default=None)
    parser.add_argument("--train_csv", type=str, default=None)
    parser.add_argument("--overlay_csv", type=str, default=None)
    parser.add_argument("--exploit_csv", type=str, default=None)
    parser.add_argument("--no_thresholds", action="store_true")
    parser.add_argument("--ablation_csv", type=str, default=None)

    parser.add_argument(
        "--mappo_csv",
        type=str,
        default=None,
        help="Path to MAPPO CSV. Can be absolute or relative to --csvdir.",
    )

    args = parser.parse_args()

    csvdir = args.csvdir
    outdir = args.outdir or os.path.join(os.path.dirname(csvdir), "plots")
    _ensure_dir(outdir)

    print("[INFO] csvdir:", os.path.abspath(csvdir))
    print("[INFO] outdir:", os.path.abspath(outdir))

    train_path = None

    if args.train_csv:
        train_path = os.path.join(csvdir, args.train_csv)

        plot_success(train_path, os.path.join(outdir, "fig_success_probability.pdf"))
        plot_prevention(train_path, os.path.join(outdir, "fig_prevention_probability.pdf"))
        plot_severe(train_path, os.path.join(outdir, "fig_severe_compromise_probability.pdf"))
        plot_action_dynamics(train_path, os.path.join(outdir, "fig_defender_action_dynamics.pdf"))
        plot_threshold_evolution(train_path, os.path.join(outdir, "fig_threshold_evolution.pdf"))
        plot_security_overhead_tradeoff(train_path, os.path.join(outdir, "fig_security_overhead_tradeoff.pdf"))

    if args.overlay_csv:
        overlay_path = os.path.join(csvdir, args.overlay_csv)
        plot_policy_overlay(
            overlay_path,
            os.path.join(outdir, "fig_policy_overlay_split.pdf"),
            show_thresholds=not args.no_thresholds,
        )

    if args.exploit_csv:
        exploit_path = os.path.join(csvdir, args.exploit_csv)
        plot_exploitability(
            exploit_path,
            os.path.join(outdir, "fig_exploitability_curve.pdf"),
        )

    if args.ablation_csv:
        ablation_path = os.path.join(csvdir, args.ablation_csv)
        plot_action_space_ablation(
            ablation_path,
            os.path.join(outdir, "fig_action_space_ablation.pdf"),
        )

    if args.mappo_csv:
        if train_path is None:
            raise ValueError("--mappo_csv requires --train_csv so T-FP and MAPPO can be compared.")

        if os.path.isabs(args.mappo_csv):
            mappo_path = args.mappo_csv
        else:
            candidate = os.path.join(csvdir, args.mappo_csv)
            mappo_path = candidate if os.path.exists(candidate) else args.mappo_csv

        plot_tfp_vs_mappo(
            train_csv_path=train_path,
            mappo_csv_path=mappo_path,
            outpath=os.path.join(outdir, "fig_tfp_vs_mappo_comparison.pdf"),
        )

    print("[INFO] Done.")


if __name__ == "__main__":
    main()