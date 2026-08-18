from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ..policies.threshold_policy import ThresholdPolicyDefender, ThresholdPolicyAttacker
from ..policies.mixture_policy import MixtureDefender, MixtureAttacker
from .best_response import grid_best_response_attacker, grid_best_response_defender


@dataclass
class TFPConfig:
    K_iters: int = 25
    N_rollouts_br: int = 80
    theta_grid_step: float = 0.05

    kappa_attacker: float = 20.0
    kappa_stop: float = 20.0
    kappa_reroute: float = 12.0

    gamma: float = 0.99
    seed: int = 123

    attacker_theta_min: float = 0.60
    attacker_theta_max: float = 1.00

    defender_theta_stop_min: float = 0.30
    defender_theta_stop_max: float = 1.00

    defender_theta_reroute_min: float = 0.00
    defender_theta_reroute_max: float = 0.90

    verbose: bool = True
    log_every: int = 1


@dataclass
class TFPResult:
    defender_policies: list[ThresholdPolicyDefender]
    attacker_policies: list[ThresholdPolicyAttacker]


class TFPTrainer:
    def __init__(self, env_factory, cfg: TFPConfig):
        self.env_factory = env_factory
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        self.theta_grid_A = np.arange(
            cfg.attacker_theta_min,
            cfg.attacker_theta_max + 1e-12,
            cfg.theta_grid_step,
            dtype=float,
        )
        self.theta_grid_stop = np.arange(
            cfg.defender_theta_stop_min,
            cfg.defender_theta_stop_max + 1e-12,
            cfg.theta_grid_step,
            dtype=float,
        )
        self.theta_grid_reroute = np.arange(
            cfg.defender_theta_reroute_min,
            cfg.defender_theta_reroute_max + 1e-12,
            cfg.theta_grid_step,
            dtype=float,
        )

    def train(
        self,
        theta_stop0: float = 0.70,
        theta_reroute0: float = 0.45,
        thetaA0: float = 0.85,
    ) -> TFPResult:
        defenders = [
            ThresholdPolicyDefender(
                theta_stop=float(theta_stop0),
                theta_reroute=float(theta_reroute0),
                kappa_stop=self.cfg.kappa_stop,
                kappa_reroute=self.cfg.kappa_reroute,
            )
        ]
        attackers = [
            ThresholdPolicyAttacker(
                theta=float(thetaA0),
                kappa=self.cfg.kappa_attacker,
            )
        ]

        if self.cfg.verbose:
            print("\n[TFP] Starting enriched T-FP training")
            print(f"[TFP] K_iters={self.cfg.K_iters}, N_rollouts_br={self.cfg.N_rollouts_br}")
            print(f"[TFP] theta_grid_step={self.cfg.theta_grid_step}")
            print(f"[TFP] initial theta_stop={theta_stop0:.3f}, theta_reroute={theta_reroute0:.3f}, theta_A={thetaA0:.3f}\n")

        for k in range(1, self.cfg.K_iters + 1):
            mixD = MixtureDefender(defenders)
            mixA = MixtureAttacker(attackers)

            brA, infoA = grid_best_response_attacker(
                self.env_factory,
                defender_mixture=mixD,
                theta_grid=self.theta_grid_A,
                N_rollouts=self.cfg.N_rollouts_br,
                gamma=self.cfg.gamma,
                seed=int(self.rng.integers(1, 2**31 - 1)),
                kappa=self.cfg.kappa_attacker,
            )
            attackers.append(brA)

            mixA = MixtureAttacker(attackers)

            brD, infoD = grid_best_response_defender(
                self.env_factory,
                attacker_mixture=mixA,
                theta_stop_grid=self.theta_grid_stop,
                theta_reroute_grid=self.theta_grid_reroute,
                N_rollouts=self.cfg.N_rollouts_br,
                gamma=self.cfg.gamma,
                seed=int(self.rng.integers(1, 2**31 - 1)),
                kappa_stop=self.cfg.kappa_stop,
                kappa_reroute=self.cfg.kappa_reroute,
            )
            defenders.append(brD)

            if self.cfg.verbose and (k == 1 or k % self.cfg.log_every == 0 or k == self.cfg.K_iters):
                print(
                    f"[TFP] iter={k:03d}/{self.cfg.K_iters} | "
                    f"BR_A theta={brA.theta:.3f}, value={infoA['best_val']:.3f} | "
                    f"BR_D theta_stop={brD.theta_stop:.3f}, "
                    f"theta_reroute={brD.theta_reroute:.3f}, value={infoD['best_val']:.3f}"
                )

        if self.cfg.verbose:
            print("\n[TFP] Training complete.\n")

        return TFPResult(defender_policies=defenders, attacker_policies=attackers)