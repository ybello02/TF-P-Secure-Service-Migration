from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from ..tfp.best_response import rollout_value
from ..policies.mixture_policy import MixtureDefender, MixtureAttacker
from ..policies.threshold_policy import ThresholdPolicyDefender, ThresholdPolicyAttacker

@dataclass
class EvalResult:
    V_mean: float
    success_prob: float
    stop_rate: float
    avg_steps: float

def evaluate_policies(env_factory, defender, attacker, N: int, gamma: float, seed: int) -> EvalResult:
    stats = rollout_value(env_factory, defender, attacker, N=N, gamma=gamma, seed=seed, deterministic_actions=False)
    return EvalResult(V_mean=stats.mean_return, success_prob=stats.success_prob, stop_rate=stats.stop_rate, avg_steps=stats.avg_steps)

def make_mixtures(defender_policies: list[ThresholdPolicyDefender], attacker_policies: list[ThresholdPolicyAttacker]):
    return MixtureDefender(defender_policies), MixtureAttacker(attacker_policies)