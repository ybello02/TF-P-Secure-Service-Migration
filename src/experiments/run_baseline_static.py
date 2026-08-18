from __future__ import annotations
import os
import csv
import numpy as np

from ..env.models import PathRiskModel, IntrusionTransitionModel, ObservationModelPoisson, RewardModel
from ..env.geo_dc_migration_env import GeoDCMigrationEnv
from ..policies.threshold_policy import ConstantAttacker
from ..policies.mixture_policy import MixtureAttacker
from ..tfp.best_response import grid_best_response_defender, rollout_value
from .plots import plot_security_overhead_tradeoff


# Match run_tfp regime
K_STAGES = 7
HIGH_RISK_FRAC = 0.20
HIGH_RISK_RANGE = (0.35, 0.55)
LOW_RISK_RANGE = (0.05, 0.20)

P0 = 0.02
ALPHA = 0.30
P_RECOVER = 0.18

OMAX = 8
LAM_SAFE = 0.6
LAM_COMP = 2.3

C_I = 7.0
C_S = 22.0
R_M = 40.0
C_B = 35.0


def make_env_factory(seed_base: int = 11, K: int = K_STAGES, c_C: float = 1.0):
    rng = np.random.default_rng(seed_base)

    risks = rng.uniform(LOW_RISK_RANGE[0], LOW_RISK_RANGE[1], size=K)
    m = max(1, int(round(HIGH_RISK_FRAC * K)))
    idx = rng.choice(K, size=m, replace=False)
    risks[idx] = rng.uniform(HIGH_RISK_RANGE[0], HIGH_RISK_RANGE[1], size=m)

    path = PathRiskModel(risks=risks.astype(float))
    trans = IntrusionTransitionModel(p0=P0, alpha=ALPHA, p_recover=P_RECOVER)
    obs = ObservationModelPoisson(Omax=OMAX, lam_safe=LAM_SAFE, lam_comp=LAM_COMP)
    rew = RewardModel(c_C=c_C, c_I=C_I, c_S=C_S, R_M=R_M, c_B=C_B)

    def factory():
        return GeoDCMigrationEnv(path, trans, obs, rew, gamma=0.99, seed=seed_base)

    return factory


def train_defender_against_static_attacker(env_factory, attacker_static, seed: int = 2024):
    theta_grid = np.arange(0.0, 1.0 + 1e-9, 0.02)
    mixA = MixtureAttacker([attacker_static])
    def_br, _ = grid_best_response_defender(env_factory, mixA, theta_grid, N_rollouts=1500, gamma=0.99, seed=seed, kappa=20.0)
    return def_br


def write_csv_tradeoff(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["c_C", "overhead_avg_steps", "security_success_prob", "success_se"])
        for r in rows:
            w.writerow(r)


def main():
    outdir = "outputs"
    csvdir = os.path.join(outdir, "csv")
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(csvdir, exist_ok=True)

    attacker_static = ConstantAttacker(p_active=0.55)

    env_nom = make_env_factory(seed_base=11, K=K_STAGES, c_C=1.0)
    baseline_def = train_defender_against_static_attacker(env_nom, attacker_static)

    points = []
    rows = []
    for c_C in [0.3, 0.6, 1.0, 1.5, 2.0, 2.6]:
        env_c = make_env_factory(seed_base=11, K=K_STAGES, c_C=c_C)
        stats = rollout_value(env_c, baseline_def, attacker_static, N=2500, gamma=0.99, seed=99)
        points.append((stats.avg_steps, stats.success_prob))
        rows.append([c_C, stats.avg_steps, stats.success_prob, stats.success_se])

    plot_security_overhead_tradeoff(points, outpath=os.path.join(outdir, "plot2_tradeoff.png"))
    write_csv_tradeoff(os.path.join(csvdir, "plot2_tradeoff.csv"), rows)

    print("Saved tradeoff plot to:", outdir)
    print("Saved tradeoff CSV to:", csvdir)
    print("Baseline defender theta:", baseline_def.theta)


if __name__ == "__main__":
    main()