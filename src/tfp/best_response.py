from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ..env.geo_dc_migration_env import SAFE, RECON, FOOTHOLD, COMPROMISE, EXFIL
from ..policies.threshold_policy import ThresholdPolicyDefender, ThresholdPolicyAttacker
from ..policies.mixture_policy import MixtureDefender, MixtureAttacker


@dataclass
class RolloutStats:
    mean_return: float
    std_return: float

    success_prob: float
    success_se: float

    ever_comp_prob: float
    ever_comp_se: float

    severe_comp_prob: float
    severe_comp_se: float

    stop_rate: float
    reroute_rate: float
    avg_reroutes: float

    avg_steps: float
    avg_comp_stage: float
    avg_comp_stage_se: float

    N: int


def _binom_se(p: float, n: int) -> float:
    return float(np.sqrt(max(p * (1.0 - p), 1e-12) / max(n, 1)))


def rollout_value(
    env_factory,
    defender,
    attacker,
    N: int,
    gamma: float,
    seed: int,
    deterministic_actions: bool = False,
) -> RolloutStats:
    rng_master = np.random.default_rng(seed)

    returns = []
    successes = 0
    stops = 0
    rerouted_episodes = 0
    total_reroutes = 0
    steps_list = []

    ever_comp = 0
    severe_comp = 0
    avg_stage_list = []

    for _ in range(N):
        env = env_factory()
        env.reset(seed=int(rng_master.integers(1, 2**31 - 1)))

        G = 1.0
        ret = 0.0
        done = False
        steps = 0

        stopped = False
        completed = False
        final_state = None

        saw_comp = False
        saw_severe = False
        stage_sum = 0.0
        reroutes_this_ep = 0

        while not done:
            bD = env.bD.copy()
            bA = float(env.bA)

            a_att = attacker.action(
                bA,
                rng=env.rng,
                deterministic=deterministic_actions,
            )
            a_def = defender.action(
                bD,
                rng=env.rng,
                deterministic=deterministic_actions,
            )

            sr = env.step(
                a_def=a_def,
                a_att=a_att,
                attacker_policy=attacker,
            )

            steps += 1
            ret += G * sr.reward
            G *= gamma
            done = sr.done

            state = int(sr.info.get("state", env.s))
            stage_sum += float(min(state, EXFIL))

            if state >= COMPROMISE:
                saw_comp = True
            if state >= EXFIL:
                saw_severe = True

            if sr.info.get("rerouted", False):
                reroutes_this_ep += 1

            stopped = stopped or bool(sr.info.get("stopped", False))
            completed = completed or bool(sr.info.get("completed", False))

            if sr.info.get("final_state", None) is not None:
                final_state = int(sr.info["final_state"])

        returns.append(ret)
        steps_list.append(steps)

        if completed and final_state in (SAFE, RECON):
            successes += 1
        if stopped:
            stops += 1
        if reroutes_this_ep > 0:
            rerouted_episodes += 1

        total_reroutes += reroutes_this_ep

        if saw_comp:
            ever_comp += 1
        if saw_severe:
            severe_comp += 1

        avg_stage_list.append(stage_sum / max(steps, 1))

    arr = np.asarray(returns, dtype=float)
    avg_stage_arr = np.asarray(avg_stage_list, dtype=float)

    p_succ = successes / N
    p_ec = ever_comp / N
    p_sc = severe_comp / N

    return RolloutStats(
        mean_return=float(arr.mean()),
        std_return=float(arr.std(ddof=1) if len(arr) > 1 else 0.0),

        success_prob=float(p_succ),
        success_se=_binom_se(p_succ, N),

        ever_comp_prob=float(p_ec),
        ever_comp_se=_binom_se(p_ec, N),

        severe_comp_prob=float(p_sc),
        severe_comp_se=_binom_se(p_sc, N),

        stop_rate=float(stops / N),
        reroute_rate=float(rerouted_episodes / N),
        avg_reroutes=float(total_reroutes / N),

        avg_steps=float(np.mean(steps_list)),
        avg_comp_stage=float(avg_stage_arr.mean()),
        avg_comp_stage_se=float(
            avg_stage_arr.std(ddof=1) / np.sqrt(N)
            if len(avg_stage_arr) > 1 else 0.0
        ),

        N=int(N),
    )


def grid_best_response_attacker(
    env_factory,
    defender_mixture: MixtureDefender,
    theta_grid: np.ndarray,
    N_rollouts: int,
    gamma: float,
    seed: int,
    kappa: float = 40.0,
):
    best_theta = None
    best_val = +1e18

    for theta in theta_grid:
        att = ThresholdPolicyAttacker(theta=float(theta), kappa=kappa)
        stats = rollout_value(
            env_factory,
            defender_mixture,
            att,
            N=N_rollouts,
            gamma=gamma,
            seed=seed,
        )

        if stats.mean_return < best_val:
            best_val = stats.mean_return
            best_theta = float(theta)

    return ThresholdPolicyAttacker(theta=best_theta, kappa=kappa), {
        "best_val": float(best_val),
        "best_theta": float(best_theta),
    }


def grid_best_response_defender(
    env_factory,
    attacker_mixture: MixtureAttacker,
    theta_stop_grid: np.ndarray,
    theta_reroute_grid: np.ndarray,
    N_rollouts: int,
    gamma: float,
    seed: int,
    kappa_stop: float = 40.0,
    kappa_reroute: float = 20.0,
):
    best_theta_stop = None
    best_theta_reroute = None
    best_val = -1e18

    rng = np.random.default_rng(seed)

    for theta_stop in theta_stop_grid:
        for theta_reroute in theta_reroute_grid:
            # Usually rerouting should occur before stopping.
            # This is not mathematically required, but it avoids
            # many redundant threshold pairs.
            if float(theta_reroute) >= float(theta_stop):
                continue

            d = ThresholdPolicyDefender(
                theta_stop=float(theta_stop),
                theta_reroute=float(theta_reroute),
                kappa_stop=kappa_stop,
                kappa_reroute=kappa_reroute,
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
                best_theta_stop = float(theta_stop)
                best_theta_reroute = float(theta_reroute)

    if best_theta_stop is None:
        # Fallback in case grid constraints removed all pairs.
        best_theta_stop = 0.70
        best_theta_reroute = 0.45

    return ThresholdPolicyDefender(
        theta_stop=best_theta_stop,
        theta_reroute=best_theta_reroute,
        kappa_stop=kappa_stop,
        kappa_reroute=kappa_reroute,
    ), {
        "best_val": float(best_val),
        "best_theta_stop": float(best_theta_stop),
        "best_theta_reroute": float(best_theta_reroute),
    }