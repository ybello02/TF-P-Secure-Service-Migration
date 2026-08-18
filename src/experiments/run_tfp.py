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
from ..tfp.best_response import rollout_value, grid_best_response_attacker
from ..policies.threshold_policy import (
    ConstantAttacker,
    ThresholdPolicyDefender,
    ThresholdPolicyAttacker,
    BaselineDefender,
)
from ..policies.mixture_policy import MixtureDefender, MixtureAttacker


RUN_TAG = datetime.now().strftime("enriched_%Y%m%d_%H%M%S")

K_STAGES = 7
GAMMA = 0.99

LOW_RISK_RANGE = (0.05, 0.20)
#HIGH_RISK_RANGE = (0.35, 0.55) this is the config for normal run
HIGH_RISK_RANGE = (0.45, 0.75)
HIGH_RISK_FRAC = 0.25

#ALPHA_STAGES = np.array([0.35, 0.50, 0.70, 0.95], dtype=float) this is the config for normal run
ALPHA_STAGES = np.array([0.55, 0.80, 1.10, 1.50], dtype=float)
P_RECOVER = 0.05

OMAX_D = 8
LAMBDAS_D = np.array([0.5, 0.8, 1.2, 1.7, 2.2], dtype=float)

OMAX_A = 5
LAM_A_UNDETECTED = 0.4
LAM_A_DETECTED = 1.1

C_C = 1.0
#C_S = 18.0 this is the config for normal run
C_S = 32.0
R_M = 40.0
C_B = 75.0
INTRUSION_COSTS = np.array([0.0, 2.0, 5.0, 10.0, 18.0], dtype=float)

OMEGA_LATENCY = 1.0
OMEGA_HOP = 1.0


def make_path_model(seed_base: int = 7, K: int = K_STAGES) -> PathRiskModel:
    rng = np.random.default_rng(seed_base)

    p0 = rng.uniform(LOW_RISK_RANGE[0], LOW_RISK_RANGE[1], size=K)
    m = max(1, int(round(HIGH_RISK_FRAC * K)))
    idx = rng.choice(K, size=m, replace=False)
    p0[idx] = rng.uniform(HIGH_RISK_RANGE[0], HIGH_RISK_RANGE[1], size=m)

    p1 = rng.uniform(LOW_RISK_RANGE[0], LOW_RISK_RANGE[1], size=K)
    if K >= 3:
        #p1[idx] = rng.uniform(0.08, 0.18, size=m) this is the config for normal run
        p1[idx] = rng.uniform(0.02, 0.08, size=m)

    lat0 = rng.uniform(1.0, 1.3, size=K)
    #lat1 = rng.uniform(1.1, 1.5, size=K) this is the config for normal run
    lat1 = rng.uniform(1.4, 2.0, size=K)

    hop0 = rng.uniform(1.0, 1.2, size=K)
    #hop1 = rng.uniform(1.1, 1.4, size=K) this is the config for normal run
    hop1 = rng.uniform(1.3, 1.8, size=K)

    return PathRiskModel(
        path_risks=np.vstack([p0, p1]),
        path_latencies=np.vstack([lat0, lat1]),
        path_hop_overheads=np.vstack([hop0, hop1]),
    )


def make_env_factory(seed_base: int = 7, K: int = K_STAGES):
    path = make_path_model(seed_base=seed_base, K=K)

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


def ensure_dirs():
    outdir = os.path.join("outputs", "runs", RUN_TAG)
    csvdir = os.path.join(outdir, "csv")
    os.makedirs(csvdir, exist_ok=True)
    return outdir, csvdir


def train_baseline_defender(env_factory, theta_grid, attacker_static, seed: int = 2024):
    rng = np.random.default_rng(seed)
    best_theta = None
    best_val = -1e18

    for theta in theta_grid:
        d = BaselineDefender(theta_stop=float(theta), kappa_stop=20.0)
        stats = rollout_value(
            env_factory,
            defender=d,
            attacker=attacker_static,
            N=300,
            gamma=GAMMA,
            seed=int(rng.integers(1, 2**31 - 1)),
        )
        if stats.mean_return > best_val:
            best_val = stats.mean_return
            best_theta = float(theta)

    return BaselineDefender(theta_stop=best_theta, kappa_stop=20.0), {
        "best_theta": best_theta,
        "best_val": best_val,
    }


def _continue_rate(stats) -> float:
    return float(max(0.0, 1.0 - stats.reroute_rate - stats.stop_rate))


def write_training_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "iter",

            "succ_tfp_adapt_mean", "succ_tfp_adapt_se",
            "succ_tfp_static_mean", "succ_tfp_static_se",
            "succ_base_adapt_mean", "succ_base_adapt_se",

            "prev_tfp_adapt_mean", "prev_tfp_adapt_se",
            "prev_tfp_static_mean", "prev_tfp_static_se",
            "prev_base_adapt_mean", "prev_base_adapt_se",

            "severe_tfp_adapt_mean", "severe_tfp_adapt_se",
            "severe_tfp_static_mean", "severe_tfp_static_se",
            "severe_base_adapt_mean", "severe_base_adapt_se",

            "continue_tfp_adapt_mean",
            "continue_tfp_static_mean",
            "continue_base_adapt_mean",

            "reroute_tfp_adapt_mean",
            "reroute_tfp_static_mean",
            "reroute_base_adapt_mean",

            "stop_tfp_adapt_mean",
            "stop_tfp_static_mean",
            "stop_base_adapt_mean",

            "avg_reroutes_tfp_adapt",
            "avg_reroutes_tfp_static",
            "avg_reroutes_base_adapt",

            "avg_steps_tfp_adapt",
            "avg_steps_tfp_static",
            "avg_steps_base_adapt",

            "avg_stage_tfp_adapt",
            "avg_stage_tfp_static",
            "avg_stage_base_adapt",

            "theta_tfp_stop_last",
            "theta_tfp_reroute_last",
            "theta_tfp_att_last",
            "theta_baseline_stop",
        ])
        w.writerows(rows)


def write_policy_overlay_csv(path, final_def, baseline_def, final_att):
    z = np.linspace(0.0, 1.0, 501)

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "z",
            "stop_prob_tfp_def",
            "reroute_prob_tfp_def",
            "continue_prob_tfp_def",
            "stop_prob_baseline_def",
            "attack_prob_tfp_att",
            "theta_tfp_stop",
            "theta_tfp_reroute",
            "theta_baseline_stop",
            "theta_tfp_att",
        ])

        for x in z:
            w.writerow([
                float(x),
                final_def.stop_prob(float(x)),
                final_def.reroute_prob(float(x)),
                final_def.continue_prob(float(x)),
                baseline_def.stop_prob(float(x)),
                final_att.attack_prob(float(x)),
                final_def.theta_stop,
                final_def.theta_reroute,
                baseline_def.theta_stop,
                final_att.theta,
            ])


def main():
    outdir, csvdir = ensure_dirs()

    print("\n[RUN] Enriched T-FP experiment")
    print(f"[RUN] RUN_TAG={RUN_TAG}")
    print(f"[RUN] Output directory: {outdir}")

    env_factory = make_env_factory(seed_base=7, K=K_STAGES)
    attacker_static = ConstantAttacker(p_active=0.55)

    cfg = TFPConfig(
        K_iters=100,
        N_rollouts_br=80,
        theta_grid_step=0.05,
        kappa_attacker=20.0,
        kappa_stop=16.0,
        kappa_reroute=10.0,
        gamma=GAMMA,
        seed=123,
        attacker_theta_min=0.60,
        attacker_theta_max=1.00,
        defender_theta_stop_min=0.30,
        defender_theta_stop_max=1.00,
        defender_theta_reroute_min=0.00,
        defender_theta_reroute_max=0.90,
        verbose=True,
        log_every=1,
    )

    theta_grid_baseline = np.arange(0.30, 1.00 + 1e-12, 0.05)
    baseline_def, base_info = train_baseline_defender(
        env_factory,
        theta_grid=theta_grid_baseline,
        attacker_static=attacker_static,
    )
    print(
        f"[BASELINE] theta_stop={baseline_def.theta_stop:.3f}, "
        f"value={base_info['best_val']:.3f}"
    )

    theta_stop0 = 1.0
    theta_reroute0 = 1.0
    thetaA0 = 0.60

    trainer = TFPTrainer(env_factory, cfg)
    res = trainer.train(
        theta_stop0=theta_stop0,
        theta_reroute0=theta_reroute0,
        thetaA0=thetaA0,
    )

    theta_grid_A = np.arange(
        cfg.attacker_theta_min,
        cfg.attacker_theta_max + 1e-12,
        cfg.theta_grid_step,
    )

    br_attacker_to_baseline, br_base_info = grid_best_response_attacker(
        env_factory,
        defender_mixture=MixtureDefender([baseline_def]),
        theta_grid=theta_grid_A,
        N_rollouts=300,
        gamma=GAMMA,
        seed=777,
        kappa=cfg.kappa_attacker,
    )
    print(
        f"[BASELINE] BR attacker theta={br_attacker_to_baseline.theta:.3f}, "
        f"value={br_base_info['best_val']:.3f}"
    )

    rng = np.random.default_rng(999)
    rows = []

    print("\n[EVAL] Evaluating mixtures across training iterations...\n")

    for k in range(0, cfg.K_iters + 1):
        if k == 0:
            D_k = ThresholdPolicyDefender(
                theta_stop=theta_stop0,
                theta_reroute=theta_reroute0,
                kappa_stop=cfg.kappa_stop,
                kappa_reroute=cfg.kappa_reroute,
            )
            A_k = ThresholdPolicyAttacker(theta=thetaA0, kappa=cfg.kappa_attacker)
            theta_stop_last = theta_stop0
            theta_reroute_last = theta_reroute0
            theta_att_last = thetaA0
        else:
            D_k = MixtureDefender(res.defender_policies[: k + 1])
            A_k = MixtureAttacker(res.attacker_policies[: k + 1])
            theta_stop_last = res.defender_policies[k].theta_stop
            theta_reroute_last = res.defender_policies[k].theta_reroute
            theta_att_last = res.attacker_policies[k].theta

        stats_adapt = rollout_value(
            env_factory, D_k, A_k, N=400, gamma=GAMMA,
            seed=int(rng.integers(1, 2**31 - 1))
        )
        stats_static = rollout_value(
            env_factory, D_k, attacker_static, N=400, gamma=GAMMA,
            seed=int(rng.integers(1, 2**31 - 1))
        )
        stats_base = rollout_value(
            env_factory, baseline_def, br_attacker_to_baseline, N=400, gamma=GAMMA,
            seed=int(rng.integers(1, 2**31 - 1))
        )

        rows.append([
            k,

            stats_adapt.success_prob, stats_adapt.success_se,
            stats_static.success_prob, stats_static.success_se,
            stats_base.success_prob, stats_base.success_se,

            1.0 - stats_adapt.ever_comp_prob, stats_adapt.ever_comp_se,
            1.0 - stats_static.ever_comp_prob, stats_static.ever_comp_se,
            1.0 - stats_base.ever_comp_prob, stats_base.ever_comp_se,

            stats_adapt.severe_comp_prob, stats_adapt.severe_comp_se,
            stats_static.severe_comp_prob, stats_static.severe_comp_se,
            stats_base.severe_comp_prob, stats_base.severe_comp_se,

            _continue_rate(stats_adapt),
            _continue_rate(stats_static),
            _continue_rate(stats_base),

            stats_adapt.reroute_rate,
            stats_static.reroute_rate,
            stats_base.reroute_rate,

            stats_adapt.stop_rate,
            stats_static.stop_rate,
            stats_base.stop_rate,

            stats_adapt.avg_reroutes,
            stats_static.avg_reroutes,
            stats_base.avg_reroutes,

            stats_adapt.avg_steps,
            stats_static.avg_steps,
            stats_base.avg_steps,

            stats_adapt.avg_comp_stage,
            stats_static.avg_comp_stage,
            stats_base.avg_comp_stage,

            theta_stop_last,
            theta_reroute_last,
            theta_att_last,
            baseline_def.theta_stop,
        ])

        print(
            f"[EVAL] iter={k:03d} | "
            f"succ adapt={stats_adapt.success_prob:.3f}, "
            f"static={stats_static.success_prob:.3f}, "
            f"base={stats_base.success_prob:.3f} | "
            f"prev adapt={1.0 - stats_adapt.ever_comp_prob:.3f} | "
            f"cont={_continue_rate(stats_adapt):.3f}, "
            f"reroute={stats_adapt.reroute_rate:.3f}, "
            f"stop={stats_adapt.stop_rate:.3f} | "
            f"thetaS={theta_stop_last:.2f}, "
            f"thetaR={theta_reroute_last:.2f}, "
            f"thetaA={theta_att_last:.2f}"
        )

    final_def = res.defender_policies[-1]
    final_att = res.attacker_policies[-1]

    training_csv = os.path.join(csvdir, f"training_metrics_{RUN_TAG}.csv")
    overlay_csv = os.path.join(csvdir, f"policy_overlay_{RUN_TAG}.csv")

    write_training_csv(training_csv, rows)
    write_policy_overlay_csv(overlay_csv, final_def, baseline_def, final_att)

    print("\n[SAVED]")
    print(f"Training CSV: {training_csv}")
    print(f"Policy overlay CSV: {overlay_csv}")
    print(f"Final defender theta_stop={final_def.theta_stop:.3f}")
    print(f"Final defender theta_reroute={final_def.theta_reroute:.3f}")
    print(f"Final attacker theta={final_att.theta:.3f}")
    print("\nTo plot later, run:")
    print(
        "python -m src.experiments.plot_from_csv "
        f"--csvdir {csvdir} "
        f"--train_csv training_metrics_{RUN_TAG}.csv "
        f"--overlay_csv policy_overlay_{RUN_TAG}.csv"
    )


if __name__ == "__main__":
    main()