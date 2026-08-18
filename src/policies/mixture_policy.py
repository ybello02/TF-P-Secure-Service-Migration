from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .threshold_policy import ThresholdPolicyDefender, ThresholdPolicyAttacker


@dataclass
class MixtureDefender:
    """Uniform mixture over defender threshold policies."""

    policies: list[ThresholdPolicyDefender]

    def __post_init__(self):
        if not self.policies:
            raise ValueError("MixtureDefender requires at least one policy.")

    def action(self, bD, rng: np.random.Generator, deterministic: bool = False) -> str:
        if deterministic:
            probs = self.action_probs(bD)
            return max(probs, key=probs.get)

        idx = int(rng.integers(0, len(self.policies)))
        return self.policies[idx].action(bD, rng=rng, deterministic=False)

    def stop_prob(self, bD) -> float:
        return float(sum(p.stop_prob(bD) for p in self.policies) / len(self.policies))

    def reroute_prob(self, bD) -> float:
        return float(sum(p.reroute_prob(bD) for p in self.policies) / len(self.policies))

    def continue_prob(self, bD) -> float:
        return float(sum(p.continue_prob(bD) for p in self.policies) / len(self.policies))

    def action_probs(self, bD) -> dict[str, float]:
        p_c = self.continue_prob(bD)
        p_s = self.stop_prob(bD)
        p_r = self.reroute_prob(bD)

        total = p_c + p_s + p_r
        if total <= 1e-15:
            return {"C": 1.0, "S": 0.0, "R": 0.0}

        return {
            "C": float(p_c / total),
            "S": float(p_s / total),
            "R": float(p_r / total),
        }

    def risk_score(self, bD) -> float:
        return float(sum(p.risk_score(bD) for p in self.policies) / len(self.policies))


@dataclass
class MixtureAttacker:
    """Uniform mixture over attacker threshold policies."""

    policies: list[ThresholdPolicyAttacker]

    def __post_init__(self):
        if not self.policies:
            raise ValueError("MixtureAttacker requires at least one policy.")

    def action(self, bA: float, rng: np.random.Generator, deterministic: bool = False) -> str:
        if deterministic:
            return "A" if self.attack_prob(bA) >= 0.5 else "T"

        idx = int(rng.integers(0, len(self.policies)))
        return self.policies[idx].action(bA, rng=rng, deterministic=False)

    def attack_prob(self, bA: float) -> float:
        """
        Marginal P(a_att='A' | bA) under the current attacker mixture.
        """
        return float(sum(p.attack_prob(bA) for p in self.policies) / len(self.policies))

    def term_prob(self, bA: float) -> float:
        return float(1.0 - self.attack_prob(bA))