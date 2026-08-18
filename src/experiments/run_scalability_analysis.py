from __future__ import annotations

import os
import csv
from datetime import datetime
import numpy as np

from ..env.models import (
    PathRiskModel,
    IntrusionTransitionModel,
    ObservationModelPoisson,
    AttackerObservationModel,
    RewardModel,
)
from ..env.geo_dc_migration_env import GeoDCMigrationEnv
from ..tfp.tfp_trainer import TFPTrainer, TFPConfig
from ..tfp.best_response import rollout_value
from ..policies.mixture_policy import MixtureDefender, MixtureAttacker


RUN_TAG = datetime.now().strftime("scalability_%Y%m%d_%H%M%S")

GAMMA = 0.99

K_LIST = [7, 10, 15, 20, 30]
M_LIST = [1, 5, 10]

LOW_RISK_RANGE = (0.05, 0.20)
HIGH_RISK_RANGE = (0.45, 0.75)
HIGH_RISK_FRAC = 0.25

ALPHA_STAGES = np.array([0.55, 0.80, 1.10, 1.50], dtype=float)
P_RECOVER = 0.05

OMAX_D = 8
LAMBDAS_D = np.array([0.5, 0.8, 1.2, 1.7, 2.2], dtype=float)

OMAX_A = 5
LAM_A_UNDETECTED = 0.4
LAM_A_DETECTED = 1.1

C_C = 1.0
C_S = 32.0
R_M = 40.0
C_B = 75.0
INTRUSION_COSTS = np.array([0.0, 2.0, 5.0, 10.0, 18.0], dtype=float)

OMEGA_LATENCY = 1.0
OMEGA_HOP = 1.0


def ensure_dirs():
    outdir = os.path.join("outputs", "runs", RUN_TAG)
    csvdir = os.path.join(outdir, "csv")
    os.makedirs(csvdir, exist_ok=True)
    return outdir, csvdir


def make_scalable_path_model(seed_base: int, K: int, M: int) -> PathRiskModel:
    rng = np.random.default_rng(seed_base + 1000 * K + 17 * M)

    path_risks = np.zeros((M, K), dtype=float)
    path_latencies = np.zeros((M, K), dtype=float)
    path_hops = np.zeros((M, K), dtype=float)

    num_hot = max(1, int(round(HIGH_RISK_FRAC * K)))

    for m in range(M):
        risks = rng.uniform(LOW_RISK_RANGE[0], LOW_RISK_RANGE[1], size=K)

        hot_idx = rng.choice(K, size=num_hot, replace=False)

        # First path is the initially exposed path.
        # Alternative paths are progressively safer but slightly more expensive.
        if m == 0:
            risks[hot_idx] = rng.uniform(HIGH_RISK_RANGE[0], HIGH_RISK_RANGE[1], size=num_hot)
            latency_scale = 1.00
            hop_scale = 1.00
        else:
            alt_high_low = max(0.02, HIGH_RISK_RANGE[0] * (0.45 / (1.0 + 0.07 * m)))
            alt_high_high = max(0.08, HIGH_RISK_RANGE[1] * (0.45 / (1.0 + 0.07 * m)))
            risks[hot_idx] = rng.uniform(alt_high_low, alt_high_high, size=num_hot)
            latency_scale = 1.10 + 0.05 * m
            hop_scale = 1.08 + 0.04 * m

        path_risks[m, :] = np.clip(risks, 0.0, 1.0)
        path_latencies[m, :] = rng.uniform(1.0, 1.3, size=K) * latency_scale
        path_hops[m, :] = rng.uniform(1.0, 1.2, size=K) * hop_scale

    return PathRiskModel(
        path_risks=path_risks,
        path_latencies=path_latencies,
        path_hop_overheads=path_hops,
    )


def make_env_factory(seed_base: int, K: int, M: int):
    path = make_scalable_path_model(seed_base=seed_base, K=K, M=M)

    trans = IntrusionTransitionModel(
        alpha_stages=ALPHA_STAGES,
        p_recover=P_RECOVER,
    )

    obsD = ObservationModelPoisson(
        Omax=OMAX_D,
        lambdas=LAMBDAS_D,
    )

    obsA = AttackerObservationModel(
        Omax=OMAX_A,
        lam_undetected=LAM_A_UNDETECTED,
        lam_detected=LAM_A_DETECTED,
    )

    rew = RewardModel(
        c_C=C_C,
        c_S=C_S,
        R_M=R_M,
        c_B=C_B,
        intrusion_costs=INTRUSION_COSTS,
        omega_latency=OMEGA_LATENCY,
        omega_hop=OMEGA_HOP,
    )

    def factory():
        return GeoDCMigrationEnv(
            path_risk=path,
            trans_model=trans,
            obs_model=obsD,
            attacker_obs_model=obsA,
            reward_model=rew,
            gamma=GAMMA,
            seed=seed_base,
        )

    return factory


def write_csv(path: str, rows: list[list]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "K",
            "M",
            "success_mean",
            "success_se",
            "prevention_mean",
            "prevention_se",
            "severe_mean",
            "severe_se",
            "mean_return",
            "std_return",
            "reroute_rate",
            "stop_rate",
            "avg_reroutes",
            "avg_steps",
            "avg_comp_stage",
            "avg_comp_stage_se",
            "theta_stop_final",
            "theta_reroute_final",
            "theta_attacker_final",
        ])
        w.writerows(rows)


def run_one_setting(K: int, M: int, seed: int):
    print("\n" + "=" * 80)
    print(f"[SCALABILITY] Running K={K}, M={M}")
    print("=" * 80)

    env_factory = make_env_factory(seed_base=seed, K=K, M=M)

    cfg = TFPConfig(
        K_iters=60,
        N_rollouts_br=60,
        theta_grid_step=0.05,

        kappa_attacker=20.0,
        kappa_stop=16.0,
        kappa_reroute=10.0,

        gamma=GAMMA,
        seed=seed,

        attacker_theta_min=0.60,
        attacker_theta_max=1.00,

        defender_theta_stop_min=0.30,
        defender_theta_stop_max=1.00,

        defender_theta_reroute_min=0.00,
        defender_theta_reroute_max=0.90,

        verbose=True,
        log_every=10,
    )

    trainer = TFPTrainer(env_factory, cfg)
    res = trainer.train(
        theta_stop0=1.0,
        theta_reroute0=1.0,
        thetaA0=0.60,
    )

    final_D = MixtureDefender(res.defender_policies)
    final_A = MixtureAttacker(res.attacker_policies)

    stats = rollout_value(
        env_factory,
        defender=final_D,
        attacker=final_A,
        N=600,
        gamma=GAMMA,
        seed=seed + 999,
    )

    final_def = res.defender_policies[-1]
    final_att = res.attacker_policies[-1]

    print(
        f"[RESULT] K={K}, M={M} | "
        f"succ={stats.success_prob:.3f}, "
        f"severe={stats.severe_comp_prob:.3f}, "
        f"reroutes={stats.avg_reroutes:.3f}, "
        f"steps={stats.avg_steps:.3f}"
    )

    return [
        K,
        M,
        stats.success_prob,
        stats.success_se,
        1.0 - stats.ever_comp_prob,
        stats.ever_comp_se,
        stats.severe_comp_prob,
        stats.severe_comp_se,
        stats.mean_return,
        stats.std_return,
        stats.reroute_rate,
        stats.stop_rate,
        stats.avg_reroutes,
        stats.avg_steps,
        stats.avg_comp_stage,
        stats.avg_comp_stage_se,
        final_def.theta_stop,
        final_def.theta_reroute,
        final_att.theta,
    ]


def main():
    outdir, csvdir = ensure_dirs()

    print("\n[RUN] T-FP scalability analysis")
    print(f"[RUN] RUN_TAG={RUN_TAG}")
    print(f"[RUN] Output directory: {outdir}")
    print(f"[RUN] K_LIST={K_LIST}")
    print(f"[RUN] M_LIST={M_LIST}")

    rows = []

    base_seed = 2026

    for K in K_LIST:
        for M in M_LIST:
            seed = base_seed + 100 * K + M
            row = run_one_setting(K=K, M=M, seed=seed)
            rows.append(row)

            csv_path_tmp = os.path.join(csvdir, f"scalability_metrics_{RUN_TAG}_partial.csv")
            write_csv(csv_path_tmp, rows)

    csv_path = os.path.join(csvdir, f"scalability_metrics_{RUN_TAG}.csv")
    write_csv(csv_path, rows)

    print("\n[SAVED]")
    print(f"Scalability CSV: {csv_path}")
    print("\nTo plot:")
    print(
        "python -m src.experiments.plot_scalability_analysis "
        f"--csv {csv_path} "
        f"--outdir {os.path.join(outdir, 'plots')}"
    )


if __name__ == "__main__":
    main()