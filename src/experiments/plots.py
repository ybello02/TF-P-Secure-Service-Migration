from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


Z_95 = 1.96


def _split_mean_se(series):
    means = np.array([x[0] for x in series], dtype=float)
    ses = np.array([x[1] for x in series], dtype=float)
    return means, ses


def plot_training_robustness_3curves(
    iters,
    tfp_vs_adapt,
    tfp_vs_static,
    baseline_vs_adapt,
    outpath: str,
):
    x = np.array(iters, dtype=int)

    m1, se1 = _split_mean_se(tfp_vs_adapt)
    m2, se2 = _split_mean_se(tfp_vs_static)
    m3, se3 = _split_mean_se(baseline_vs_adapt)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    ax.plot(x, m1, label="T-FP vs adaptive attacker")
    ax.fill_between(x, m1 - Z_95 * se1, m1 + Z_95 * se1, alpha=0.2)

    ax.plot(x, m2, label="T-FP vs static attacker")
    ax.fill_between(x, m2 - Z_95 * se2, m2 + Z_95 * se2, alpha=0.2)

    ax.plot(x, m3, label="Baseline vs adaptive attacker")
    ax.fill_between(x, m3 - Z_95 * se3, m3 + Z_95 * se3, alpha=0.2)

    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Secure migration success probability")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def plot_training_prevention_3curves(
    iters,
    tfp_vs_adapt,
    tfp_vs_static,
    baseline_vs_adapt,
    outpath: str,
):
    """
    Attack-prevention probability = 1 - P(ever compromised)
    """
    x = np.array(iters, dtype=int)

    m1, se1 = _split_mean_se(tfp_vs_adapt)
    m2, se2 = _split_mean_se(tfp_vs_static)
    m3, se3 = _split_mean_se(baseline_vs_adapt)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    ax.plot(x, m1, label="T-FP vs adaptive attacker")
    ax.fill_between(x, m1 - Z_95 * se1, m1 + Z_95 * se1, alpha=0.2)

    ax.plot(x, m2, label="T-FP vs static attacker")
    ax.fill_between(x, m2 - Z_95 * se2, m2 + Z_95 * se2, alpha=0.2)

    ax.plot(x, m3, label="Baseline vs adaptive attacker")
    ax.fill_between(x, m3 - Z_95 * se3, m3 + Z_95 * se3, alpha=0.2)

    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Attack-prevention probability (1 - P[ever compromised])")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def plot_policy_overlay(
    final_def,
    baseline_def,
    final_att=None,
    outpath: str = "plot3_policy_overlay.png",
    show_threshold_lines: bool = True,
    show_attacker_threshold: bool = True,
):
    """
    Policy overlay:
      - Defender stop curves (final + baseline)
      - Optional attacker attack curve (final_att)
      - Vertical dashed lines at defender thresholds (theta values)
      - Optional attacker theta vertical line

    Assumptions:
      - defender policies expose: stop_prob(b) and .theta
      - attacker policy exposes either:
          * attack_prob(b) (preferred), or
          * stop_prob(b) (fallback), or
          * action(b, ...) returning "A"/"T" (we DON'T use here)
    """
    bs = np.linspace(0.0, 1.0, 400)

    # Defender curves
    y_def_final = np.array([final_def.stop_prob(float(b)) for b in bs], dtype=float)
    y_def_base = np.array([baseline_def.stop_prob(float(b)) for b in bs], dtype=float)

    # Attacker curve (optional)
    y_att = None
    if final_att is not None:
        if hasattr(final_att, "attack_prob"):
            y_att = np.array([final_att.attack_prob(float(b)) for b in bs], dtype=float)
        elif hasattr(final_att, "stop_prob"):
            # some codebases reuse "stop_prob" naming; if so, plot it as attack prob
            y_att = np.array([final_att.stop_prob(float(b)) for b in bs], dtype=float)
        else:
            raise AttributeError(
                "final_att must expose attack_prob(b) or stop_prob(b) for plotting."
            )

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    ax.plot(bs, y_def_final, label="Final T-FP defender (stop)")
    ax.plot(bs, y_def_base, label="Baseline defender (stop)")

    if y_att is not None:
        ax.plot(bs, y_att, "--", label="Final T-FP attacker (attack)")

    # Threshold lines
    if show_threshold_lines:
        # Defender thetas
        if hasattr(final_def, "theta"):
            ax.axvline(
                float(final_def.theta),
                linestyle="--",
                linewidth=1.5,
                label=f"θ_D (final) = {float(final_def.theta):.2f}",
                alpha=0.9,
            )
        if hasattr(baseline_def, "theta"):
            ax.axvline(
                float(baseline_def.theta),
                linestyle="--",
                linewidth=1.5,
                label=f"θ_D (baseline) = {float(baseline_def.theta):.2f}",
                alpha=0.9,
            )

        # Attacker theta (optional)
        if show_attacker_threshold and (final_att is not None) and hasattr(final_att, "theta"):
            ax.axvline(
                float(final_att.theta),
                linestyle=":",
                linewidth=2.0,
                label=f"θ_A (final) = {float(final_att.theta):.2f}",
                alpha=0.9,
            )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Belief b = P(compromised | history)")
    ax.set_ylabel("Policy probability")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)