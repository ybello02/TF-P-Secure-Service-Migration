from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class PoissonTelemetryGenerator:
    omax: int = 8
    lambdas: tuple[float, ...] = (0.5, 0.8, 1.2, 1.7, 2.2)

    def sample(self, state: int, rng: np.random.Generator) -> int:
        state = int(np.clip(state, 0, len(self.lambdas) - 1))
        lam = float(self.lambdas[state])
        return int(min(rng.poisson(lam), self.omax))

    def likelihood(self, obs: int, state: int) -> float:
        state = int(np.clip(state, 0, len(self.lambdas) - 1))
        obs = int(obs)
        lam = float(self.lambdas[state])

        if obs < self.omax:
            return float(math.exp(-lam + obs * math.log(lam + 1e-12) - math.lgamma(obs + 1)))

        probs = []
        for k in range(self.omax):
            probs.append(math.exp(-lam + k * math.log(lam + 1e-12) - math.lgamma(k + 1)))

        return float(max(1e-12, 1.0 - sum(probs)))

    def likelihood_vector(self, obs: int) -> np.ndarray:
        return np.array([self.likelihood(obs, s) for s in range(len(self.lambdas))], dtype=float)