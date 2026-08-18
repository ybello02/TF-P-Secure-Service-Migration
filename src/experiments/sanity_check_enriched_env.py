from __future__ import annotations

import numpy as np

from src.env.models import (
    PathRiskModel,
    IntrusionTransitionModel,
    ObservationModelPoisson,
    AttackerObservationModel,
    RewardModel,
)
from src.env.geo_dc_migration_env import GeoDCMigrationEnv, SAFE, EXFIL
from src.policies.threshold_policy import ThresholdPolicyDefender, ThresholdPolicyAttacker


def make_env(seed: int = 7):
    path_risks = np.array([
        [0.08, 0.12, 0.45, 0.18, 0.10, 0.40, 0.15],
        [0.10, 0.09, 0.15, 0.12, 0.18, 0.14, 0.11],
    ])

    path_latencies = np.array([
        [1.0, 1.0, 1.4, 1.0, 1.0, 1.3, 1.0],
        [1.1, 1.2, 1.1, 1.2, 1.3, 1.1, 1.2],
    ])

    path_overheads = np.array([
        [1.0, 1.0, 1.2, 1.0, 1.0, 1.2, 1.0],
        [1.2, 1.1, 1.1, 1.1, 1.2, 1.1, 1.1],
    ])

    path = PathRiskModel(
        path_risks=path_risks,
        path_latencies=path_latencies,
        path_hop_overheads=path_overheads,
    )

    trans = IntrusionTransitionModel(
        alpha_stages=np.array([0.20, 0.30, 0.40, 0.55]),
        p_recover=0.05,
    )

    obs = ObservationModelPoisson(
        Omax=8,
        lambdas=np.array([0.6, 1.0, 1.6, 2.3, 3.2]),
    )

    att_obs = AttackerObservationModel(
        Omax=5,
        lam_undetected=0.4,
        lam_detected=2.0,
    )

    rew = RewardModel(
        c_C=1.0,
        c_S=24.0,
        R_M=40.0,
        c_B=75.0,
        intrusion_costs=np.array([0.0, 2.0, 5.0, 10.0, 18.0]),
        omega_latency=1.0,
        omega_hop=1.0,
    )

    return GeoDCMigrationEnv(
        path_risk=path,
        trans_model=trans,
        obs_model=obs,
        attacker_obs_model=att_obs,
        reward_model=rew,
        gamma=0.99,
        seed=seed,
    )


def check_belief_sums():
    env = make_env()
    env.reset(seed=1)

    defender = ThresholdPolicyDefender(theta_stop=0.75, theta_reroute=0.45)
    attacker = ThresholdPolicyAttacker(theta=0.85)

    for _ in range(20):
        aD = defender.action(env.bD, env.rng)
        aA = attacker.action(env.bA, env.rng)

        sr = env.step(a_def=aD, a_att=aA, attacker_policy=attacker)

        assert np.isclose(env.bD.sum(), 1.0, atol=1e-8), env.bD
        assert np.all(env.bD >= -1e-12), env.bD
        assert 0.0 <= env.bA <= 1.0, env.bA

        if sr.done:
            break

    print("[PASS] Defender belief sums to 1 and attacker belief stays in [0,1].")


def check_transition_probabilities():
    trans = IntrusionTransitionModel(alpha_stages=np.array([0.20, 0.30, 0.40, 0.55]))

    risks = [0.05, 0.10, 0.20, 0.35, 0.50]
    for stage in range(4):
        vals = [trans.p_stage(stage, r) for r in risks]
        assert all(0.0 <= v <= 1.0 for v in vals)
        assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))

    print("[PASS] Stage progression probabilities are valid and monotone in edge risk.")


def check_reroute_changes_path():
    env = make_env()
    env.reset(seed=2)

    old_path = env.current_path_idx
    old_risk = env.current_risk()

    attacker = ThresholdPolicyAttacker(theta=0.85)

    sr = env.step(a_def="R", a_att="A", attacker_policy=attacker)

    assert sr.info["rerouted"] is True
    assert sr.info["old_path_idx"] != sr.info["new_path_idx"]

    new_risk = sr.info["risk"]

    print(f"[PASS] Reroute changed path {old_path} -> {env.current_path_idx}.")
    print(f"       Risk before={old_risk:.3f}, after={new_risk:.3f}, cost={sr.info['reroute_cost']:.3f}")


def check_observation_severity():
    obs = ObservationModelPoisson(
        Omax=8,
        lambdas=np.array([0.6, 1.0, 1.6, 2.3, 3.2]),
    )
    rng = np.random.default_rng(123)

    means = []
    for s in range(5):
        samples = [obs.sample(s, rng) for _ in range(5000)]
        means.append(np.mean(samples))

    assert all(means[i] <= means[i + 1] for i in range(len(means) - 1))

    print("[PASS] Higher kill-chain stages produce stronger telemetry.")
    print("       Mean observations by state:", [round(x, 3) for x in means])


def check_attacker_stealth_response():
    attacker = ThresholdPolicyAttacker(theta=0.85, kappa=20.0)

    low_detect = attacker.attack_prob(0.1)
    high_detect = attacker.attack_prob(0.9)

    assert low_detect > high_detect

    print("[PASS] Attacker attack probability decreases as detection belief increases.")
    print(f"       attack_prob(bA=0.1)={low_detect:.3f}, attack_prob(bA=0.9)={high_detect:.3f}")


def check_termination_and_rewards():
    env = make_env()
    env.reset(seed=4)

    attacker = ThresholdPolicyAttacker(theta=0.85)

    sr = env.step(a_def="S", a_att="A", attacker_policy=attacker)

    assert sr.done is True
    assert sr.info["stopped"] is True
    assert sr.reward < 0.0

    print("[PASS] Stop action terminates episode and applies stopping cost.")


def check_full_episode_rollout():
    env = make_env()
    env.reset(seed=5)

    defender = ThresholdPolicyDefender(theta_stop=0.75, theta_reroute=0.45)
    attacker = ThresholdPolicyAttacker(theta=0.85)

    total_reward = 0.0
    steps = 0

    while not env.done:
        aD = defender.action(env.bD, env.rng)
        aA = attacker.action(env.bA, env.rng)

        sr = env.step(a_def=aD, a_att=aA, attacker_policy=attacker)

        total_reward += sr.reward
        steps += 1

        assert np.isfinite(sr.reward)
        assert np.isclose(env.bD.sum(), 1.0, atol=1e-8)
        assert 0.0 <= env.bA <= 1.0

        if steps > 100:
            raise RuntimeError("Episode did not terminate within 100 steps.")

    print("[PASS] Full episode rollout terminates correctly.")
    print(f"       steps={steps}, total_reward={total_reward:.3f}, final_state={env.s}")


def main():
    print("\nRunning enriched POSG sanity checks...\n")

    check_belief_sums()
    check_transition_probabilities()
    check_reroute_changes_path()
    check_observation_severity()
    check_attacker_stealth_response()
    check_termination_and_rewards()
    check_full_episode_rollout()

    print("\nAll enriched environment sanity checks passed.\n")


if __name__ == "__main__":
    main()