# src/policies/threshold_policy.py
from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np

from ..env.models import NON_TERMINAL_STATES


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class ThresholdPolicyDefender:
    """
    Three-action defender threshold policy.

    Defender actions:
        "C" = continue on current secure-hop path
        "S" = stop migration
        "R" = reroute to alternative secure-hop path

    Policy:
        z_D = sum_i w_i b_D[i]

        p_S(z_D) = sigmoid(kappa_stop * (z_D - theta_stop))

        p_R(z_D) = (1 - p_S) * sigmoid(kappa_reroute * (z_D - theta_reroute))

        p_C(z_D) = 1 - p_S - p_R
    """

    theta_stop: float = 0.70
    theta_reroute: float = 0.45
    kappa_stop: float = 40.0
    kappa_reroute: float = 20.0
    severity_weights: np.ndarray | list[float] = field(
        default_factory=lambda: np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=float)
    )

    def __post_init__(self):
        self.severity_weights = np.asarray(self.severity_weights, dtype=float)

        if self.severity_weights.shape[0] != NON_TERMINAL_STATES:
            raise ValueError(
                f"severity_weights must have length {NON_TERMINAL_STATES}."
            )

        w_min = float(np.min(self.severity_weights))
        w_max = float(np.max(self.severity_weights))
        if w_max > w_min:
            self.severity_weights = (self.severity_weights - w_min) / (w_max - w_min)

        # Backward-compatible aliases used by older plotting/debug code.
        self.theta = float(self.theta_stop)
        self.kappa = float(self.kappa_stop)

    def risk_score(self, bD) -> float:
        b = np.asarray(bD, dtype=float)

        if b.ndim == 0:
            # Backward compatibility: if scalar belief is passed,
            # treat it directly as the risk score.
            return float(np.clip(float(b), 0.0, 1.0))

        s = float(np.sum(b))
        if s <= 1e-15:
            b = np.zeros(NON_TERMINAL_STATES, dtype=float)
            b[0] = 1.0
        else:
            b = b / s

        return float(np.clip(np.dot(self.severity_weights, b), 0.0, 1.0))

    def stop_prob(self, bD) -> float:
        z = self.risk_score(bD)
        return float(_sigmoid(self.kappa_stop * (z - self.theta_stop)))

    def reroute_prob(self, bD) -> float:
        z = self.risk_score(bD)
        p_s = self.stop_prob(bD)
        p_r_cond = _sigmoid(self.kappa_reroute * (z - self.theta_reroute))
        return float(np.clip((1.0 - p_s) * p_r_cond, 0.0, 1.0))

    def continue_prob(self, bD) -> float:
        p_c = 1.0 - self.stop_prob(bD) - self.reroute_prob(bD)
        return float(np.clip(p_c, 0.0, 1.0))

    def action_probs(self, bD) -> dict[str, float]:
        p_s = self.stop_prob(bD)
        p_r = self.reroute_prob(bD)
        p_c = max(0.0, 1.0 - p_s - p_r)

        total = p_c + p_s + p_r
        if total <= 1e-15:
            return {"C": 1.0, "S": 0.0, "R": 0.0}

        return {
            "C": float(p_c / total),
            "S": float(p_s / total),
            "R": float(p_r / total),
        }

    def action(self, bD, rng: np.random.Generator, deterministic: bool = False) -> str:
        probs = self.action_probs(bD)

        if deterministic:
            return max(probs, key=probs.get)

        actions = ["C", "S", "R"]
        p = np.array([probs[a] for a in actions], dtype=float)
        idx = int(rng.choice(len(actions), p=p))
        return actions[idx]


@dataclass
class ThresholdPolicyAttacker:
    """
    Attacker belief-threshold policy.

    Attacker actions:
        "A" = active intrusion
        "T" = terminate / dormant

    Policy:
        pi_A(A | b_A) = sigmoid(kappa * (theta - b_A))

    Thus, attack probability decreases as detection-risk belief b_A increases.
    """

    theta: float = 0.85
    kappa: float = 40.0

    def attack_prob(self, bA: float) -> float:
        bA = float(np.clip(bA, 0.0, 1.0))
        return float(_sigmoid(self.kappa * (self.theta - bA)))

    def term_prob(self, bA: float) -> float:
        return float(1.0 - self.attack_prob(bA))

    def action(self, bA: float, rng: np.random.Generator, deterministic: bool = False) -> str:
        p = self.attack_prob(bA)

        if deterministic:
            return "A" if p >= 0.5 else "T"

        return "A" if rng.random() < p else "T"


@dataclass
class ConstantAttacker:
    """
    Static attacker baseline.
    """

    p_active: float = 0.5

    def __post_init__(self):
        self.p_active = float(np.clip(self.p_active, 0.0, 1.0))
        self.theta = float(self.p_active)

    def attack_prob(self, bA: float) -> float:
        return float(self.p_active)

    def term_prob(self, bA: float) -> float:
        return float(1.0 - self.p_active)

    def action(self, bA: float, rng: np.random.Generator, deterministic: bool = False) -> str:
        if deterministic:
            return "A" if self.p_active >= 0.5 else "T"
        return "A" if rng.random() < self.p_active else "T"


@dataclass
class BaselineDefender:
    """
    Static defender baseline with no rerouting.

    Stops when the defender risk score exceeds a fixed threshold.
    """

    theta_stop: float = 0.70
    kappa_stop: float = 40.0
    severity_weights: np.ndarray | list[float] = field(
        default_factory=lambda: np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=float)
    )

    def __post_init__(self):
        self.base = ThresholdPolicyDefender(
            theta_stop=self.theta_stop,
            theta_reroute=1.10,  # effectively disables rerouting
            kappa_stop=self.kappa_stop,
            kappa_reroute=self.kappa_stop,
            severity_weights=self.severity_weights,
        )
        self.theta = float(self.theta_stop)
        self.kappa = float(self.kappa_stop)

    def risk_score(self, bD) -> float:
        return self.base.risk_score(bD)

    def stop_prob(self, bD) -> float:
        return self.base.stop_prob(bD)

    def reroute_prob(self, bD) -> float:
        return 0.0

    def continue_prob(self, bD) -> float:
        return float(1.0 - self.stop_prob(bD))

    def action_probs(self, bD) -> dict[str, float]:
        p_s = self.stop_prob(bD)
        return {"C": float(1.0 - p_s), "S": float(p_s), "R": 0.0}

    def action(self, bD, rng: np.random.Generator, deterministic: bool = False) -> str:
        p = self.stop_prob(bD)
        if deterministic:
            return "S" if p >= 0.5 else "C"
        return "S" if rng.random() < p else "C"