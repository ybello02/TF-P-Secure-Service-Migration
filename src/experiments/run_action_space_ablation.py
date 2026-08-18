from __future__ import annotations

import os
import csv
from dataclasses import dataclass
from datetime import datetime
import numpy as np

from src.experiments.run_tfp import (
    make_env_factory,
    GAMMA,
    K_STAGES,
)
from src.tfp.tfp_trainer import TFPTrainer, TFPConfig
from src.tfp.best_response import rollout_value, grid_best_response_attacker
from src.policies.threshold_policy import (
    ThresholdPolicyDefender,
    ThresholdPolicyAttacker,
    BaselineDefender,
)
from src.policies.mixture_policy import MixtureDefender, MixtureAttacker


RUN_TAG = datetime.now().strftime("action_ablation_%Y%m%d_%H%M%S")


@dataclass
class TwoActionTFPResult:
    defender_policies: list[BaselineDefender]
    attacker_policies: list[ThresholdPolicyAttacker]


def ensure_dirs():
    outdir = os.path.join("outputs", "runs", RUN_TAG)
    csvdir = os.path.join(outdir, "csv")
    os.makedirs(csvdir, exist_ok=True)
    return outdir, csvdir


def grid_best_response_defender_2action(
    env_factory,
    attacker_mixture,
    theta_stop_grid,
    N_rollouts: int,
    gamma: float,
    seed: int,
    kappa_stop: float = 16.0,
):
    rng = np.random.default_rng(seed)

    best_theta = None
    best_val = -1e18

    for theta_stop in theta_stop_grid:
        d = BaselineDefender(
            theta_stop=float(theta_stop),
            kappa_stop=kappa_stop,
        )

        stats = rollout_value(
            env_factory,
            d,
            attacker_mixture,
            N=N_rollouts,
            gamma=gamma,
            seed=int(rng.integers(1, 2**31 - 1)),
        )

        if stats.mean_return > best_val:
            best_val = stats.mean_return
            best_theta = float(theta_stop)

    return BaselineDefender(theta_stop=best_theta, kappa_stop=kappa_stop), {
        "best_val": float(best_val),
        "best_theta_stop": float(best_theta),
    }


def train_tfp_2action(env_factory, cfg: TFPConfig) -> TwoActionTFPResult:
    rng = np.random.default_rng(cfg.seed + 911)

    theta_grid_A = np.arange(
        cfg.attacker_theta_min,
        cfg.attacker_theta_max + 1e-12,
        cfg.theta_grid_step,
        dtype=float,
    )

    theta_grid_stop = np.arange(
        cfg.defender_theta_stop_min,
        cfg.defender_theta_stop_max + 1e-12,
        cfg.theta_grid_step,
        dtype=float,
    )

    defenders = [
        BaselineDefender(
            theta_stop=1.0,
            kappa_stop=cfg.kappa_stop,
        )
    ]

    attackers = [
        ThresholdPolicyAttacker(
            theta=0.60,
            kappa=cfg.kappa_attacker,
        )
    ]

    print("\n[2-ACTION T-FP] Starting no-reroute T-FP training")
    print(f"[2-ACTION T-FP] K_iters={cfg.K_iters}, N_rollouts_br={cfg.N_rollouts_br}")
    print("[2-ACTION T-FP] Defender action space: {C, S}\n")

    for k in range(1, cfg.K_iters + 1):
        mixD = MixtureDefender(defenders)

        brA, infoA = grid_best_response_attacker(
            env_factory,
            defender_mixture=mixD,
            theta_grid=theta_grid_A,
            N_rollouts=cfg.N_rollouts_br,
            gamma=cfg.gamma,
            seed=int(rng.integers(1, 2**31 - 1)),
            kappa=cfg.kappa_attacker,
        )
        attackers.append(brA)

        mixA = MixtureAttacker(attackers)

        brD, infoD = grid_best_response_defender_2action(
            env_factory,
            attacker_mixture=mixA,
            theta_stop_grid=theta_grid_stop,
            N_rollouts=cfg.N_rollouts_br,
            gamma=cfg.gamma,
            seed=int(rng.integers(1, 2**31 - 1)),
            kappa_stop=cfg.kappa_stop,
        )
        defenders.append(brD)

        if k == 1 or k % cfg.log_every == 0 or k == cfg.K_iters:
            print(
                f"[2-ACTION T-FP] iter={k:03d}/{cfg.K_iters} | "
                f"BR_A theta={brA.theta:.3f}, value={infoA['best_val']:.3f} | "
                f"BR_D theta_stop={brD.theta_stop:.3f}, value={infoD['best_val']:.3f}"
            )

    print("\n[2-ACTION T-FP] Training complete.\n")

    return TwoActionTFPResult(
        defender_policies=defenders,
        attacker_policies=attackers,
    )


def _continue_rate(stats) -> float:
    return float(max(0.0, 1.0 - stats.reroute_rate - stats.stop_rate))


def _write_ablation_csv(path: str, rows: list[list]):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "iter",
            "defender_action_space",

            "success_mean",
            "success_se",

            "prevention_mean",
            "prevention_se",

            "severe_mean",
            "severe_se",

            "continue_rate",
            "reroute_rate",
            "stop_rate",

            "avg_reroutes",
            "avg_steps",
            "avg_comp_stage",

            "theta_stop_last",
            "theta_reroute_last",
            "theta_att_last",
        ])
        w.writerows(rows)


def main():
    outdir, csvdir = ensure_dirs()

    print("\n[RUN] Defender action-space ablation")
    print(f"[RUN] RUN_TAG={RUN_TAG}")
    print(f"[RUN] Output directory: {outdir}")

    env_factory = make_env_factory(seed_base=7, K=K_STAGES)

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

    print("\n[3-ACTION T-FP] Training rerouting-enabled defender")
    trainer3 = TFPTrainer(env_factory, cfg)
    res3 = trainer3.train(
        theta_stop0=1.0,
        theta_reroute0=1.0,
        thetaA0=0.60,
    )

    res2 = train_tfp_2action(env_factory, cfg)

    rows = []
    rng = np.random.default_rng(2026)

    print("\n[EVAL] Evaluating 3-action vs 2-action mixtures...\n")

    for k in range(0, cfg.K_iters + 1):
        if k == 0:
            D3 = ThresholdPolicyDefender(
                theta_stop=1.0,
                theta_reroute=1.0,
                kappa_stop=cfg.kappa_stop,
                kappa_reroute=cfg.kappa_reroute,
            )
            A3 = ThresholdPolicyAttacker(theta=0.60, kappa=cfg.kappa_attacker)

            D2 = BaselineDefender(
                theta_stop=1.0,
                kappa_stop=cfg.kappa_stop,
            )
            A2 = ThresholdPolicyAttacker(theta=0.60, kappa=cfg.kappa_attacker)
        else:
            D3 = MixtureDefender(res3.defender_policies[: k + 1])
            A3 = MixtureAttacker(res3.attacker_policies[: k + 1])

            D2 = MixtureDefender(res2.defender_policies[: k + 1])
            A2 = MixtureAttacker(res2.attacker_policies[: k + 1])

        eval_items = [
            ("3-action {C,R,S}", D3, A3, res3.defender_policies[k], res3.attacker_policies[k]),
            ("2-action {C,S}", D2, A2, res2.defender_policies[k], res2.attacker_policies[k]),
        ]

        for label, defender, attacker, last_def, last_att in eval_items:
            stats = rollout_value(
                env_factory,
                defender=defender,
                attacker=attacker,
                N=400,
                gamma=cfg.gamma,
                seed=int(rng.integers(1, 2**31 - 1)),
            )

            theta_stop = float(getattr(last_def, "theta_stop", np.nan))
            theta_reroute = float(getattr(last_def, "theta_reroute", np.nan))
            theta_att = float(getattr(last_att, "theta", np.nan))

            rows.append([
                k,
                label,

                stats.success_prob,
                stats.success_se,

                1.0 - stats.ever_comp_prob,
                stats.ever_comp_se,

                stats.severe_comp_prob,
                stats.severe_comp_se,

                _continue_rate(stats),
                stats.reroute_rate,
                stats.stop_rate,

                stats.avg_reroutes,
                stats.avg_steps,
                stats.avg_comp_stage,

                theta_stop,
                theta_reroute,
                theta_att,
            ])

        if k % 10 == 0 or k == cfg.K_iters:
            print(f"[EVAL] completed iteration {k:03d}/{cfg.K_iters}")

    csv_path = os.path.join(csvdir, f"action_space_ablation_{RUN_TAG}.csv")
    _write_ablation_csv(csv_path, rows)

    print("\n[SAVED]")
    print(f"Ablation CSV: {csv_path}")
    print("\nTo plot:")
    print(
        "python -m src.experiments.plot_from_csv "
        f"--csvdir {csvdir} "
        f"--ablation_csv action_space_ablation_{RUN_TAG}.csv"
    )


if __name__ == "__main__":
    main()