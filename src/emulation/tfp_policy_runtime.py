from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


SAFE = 0
RECON = 1
FOOTHOLD = 2
COMPROMISE = 3
EXFIL = 4
N_STATES = 5


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _normalize(x: np.ndarray) -> np.ndarray:
    s = float(np.sum(x))
    if s <= 1e-15:
        out = np.zeros_like(x)
        out[SAFE] = 1.0
        return out
    return x / s


@dataclass
class TFPRuntimePolicy:
    theta_stop: float = 0.80
    theta_reroute: float = 0.55
    kappa_stop: float = 16.0
    kappa_reroute: float = 10.0
    severity_weights: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=float)
    )

    def risk_score(self, belief: np.ndarray) -> float:
        b = _normalize(np.asarray(belief, dtype=float))
        return float(np.clip(np.dot(self.severity_weights, b), 0.0, 1.0))

    def action_probs(self, belief: np.ndarray) -> dict[str, float]:
        z = self.risk_score(belief)
        p_s = _sigmoid(self.kappa_stop * (z - self.theta_stop))
        p_r_cond = _sigmoid(self.kappa_reroute * (z - self.theta_reroute))
        p_r = (1.0 - p_s) * p_r_cond
        p_c = max(0.0, 1.0 - p_s - p_r)

        total = p_c + p_r + p_s
        return {
            "C": float(p_c / total),
            "R": float(p_r / total),
            "S": float(p_s / total),
        }

    def choose_action(self, belief: np.ndarray, deterministic: bool = True, rng=None) -> str:
        probs = self.action_probs(belief)

        if deterministic:
            return max(probs, key=probs.get)

        if rng is None:
            rng = np.random.default_rng()

        actions = ["C", "R", "S"]
        p = np.array([probs[a] for a in actions], dtype=float)
        return actions[int(rng.choice(len(actions), p=p))]


@dataclass
class RuntimeBeliefFilter:
    p_recover: float = 0.05
    alpha_stages: np.ndarray = field(
        default_factory=lambda: np.array([0.55, 0.80, 1.10, 1.50], dtype=float)
    )

    def initial(self, b0_safe: float = 0.95) -> np.ndarray:
        b = np.zeros(N_STATES, dtype=float)
        b[SAFE] = b0_safe
        b[1:] = (1.0 - b0_safe) / (N_STATES - 1)
        return _normalize(b)

    def p_stage(self, state: int, risk: float) -> float:
        if state < 0 or state >= EXFIL:
            return 0.0
        risk = float(np.clip(risk, 0.0, 1.0))
        return float(1.0 - math.exp(-float(self.alpha_stages[state]) * risk))

    def predict(self, belief: np.ndarray, p_attack: float, risk: float) -> np.ndarray:
        b = _normalize(belief)
        p_attack = float(np.clip(p_attack, 0.0, 1.0))
        pred = np.zeros_like(b)

        for i in range(N_STATES):
            mass = float(b[i])
            if mass <= 0:
                continue

            if i < EXFIL:
                p_prog = p_attack * self.p_stage(i, risk)
                pred[i + 1] += mass * p_prog
                pred[i] += mass * (1.0 - p_prog)
            else:
                pred[i] += mass

            p_dormant = 1.0 - p_attack
            if i > SAFE and p_dormant > 0:
                rec = mass * p_dormant * self.p_recover
                pred[i] -= rec
                pred[i - 1] += rec

        return _normalize(np.clip(pred, 0.0, 1.0))

    def update(self, belief_pred: np.ndarray, likelihood_vector: np.ndarray) -> np.ndarray:
        return _normalize(np.asarray(belief_pred) * np.asarray(likelihood_vector))