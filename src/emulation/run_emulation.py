from __future__ import annotations

import os
import csv
from datetime import datetime
import argparse
import time
import numpy as np

from .containernet_topology import build_topology
from .telemetry_generator import PoissonTelemetryGenerator
from .tfp_policy_runtime import (
    TFPRuntimePolicy,
    RuntimeBeliefFilter,
    SAFE,
    RECON,
    COMPROMISE,
    EXFIL,
)
from .iptables_telemetry import (
    setup_iptables_rule,
    read_packet_counter,
    counter_to_alerts,
)


RUN_TAG = datetime.now().strftime("emulation_%Y%m%d_%H%M%S")


PATH_RISKS = {
    0: np.array([0.35, 0.55, 0.90, 0.70, 0.88, 0.60, 0.45]),
    1: np.array([0.05, 0.08, 0.12, 0.10, 0.14, 0.09, 0.06]),
}

PATH_LATENCY_MS = {
    0: np.array([6, 8, 7, 6, 8, 7, 6], dtype=float),
    1: np.array([9, 10, 9, 9, 10, 9, 9], dtype=float),
}


def ensure_dirs():
    outdir = os.path.join("outputs", "runs", RUN_TAG)
    csvdir = os.path.join(outdir, "csv")
    os.makedirs(csvdir, exist_ok=True)
    return outdir, csvdir


def p_stage(state: int, risk: float) -> float:
    alpha = np.array([0.55, 0.80, 1.10, 1.50], dtype=float)
    if state < 0 or state >= 4:
        return 0.0
    return float(1.0 - np.exp(-alpha[state] * risk))


def run_episode(
    rng: np.random.Generator,
    policy: TFPRuntimePolicy,
    telemetry: PoissonTelemetryGenerator,
    belief_filter: RuntimeBeliefFilter,
    theta_static: float | None,
    p_attack: float,
    episode_id: int,
    pep_nodes,
    dc1,
):
    belief = belief_filter.initial()
    state = SAFE
    current_path = 0
    completed = False
    stopped = False
    ever_compromised = False
    severe_compromised = False
    reroutes = 0
    detection_latency = np.nan
    first_comp_step = None
    first_detect_step = None

    total_counter_delta = 0
    total_alerts = 0

    for k in range(7):
        risk = float(PATH_RISKS[current_path][k])

        if theta_static is None:
            action = policy.choose_action(belief, deterministic=True)
        else:
            z = policy.risk_score(belief)
            action = "S" if z >= theta_static else "C"

        if action == "S":
            stopped = True
            break

        if action == "R":
            if current_path == 0:
                current_path = 1
                reroutes += 1
            risk = float(PATH_RISKS[current_path][k])

        attacker_active = rng.random() < p_attack

        if attacker_active and state < EXFIL:
            if rng.random() < p_stage(state, risk):
                state += 1
        elif (not attacker_active) and state > SAFE:
            if rng.random() < 0.05:
                state -= 1

        if state >= COMPROMISE:
            ever_compromised = True
            if first_comp_step is None:
                first_comp_step = k

        if state >= EXFIL:
            severe_compromised = True

        # ------------------------------------------------------------
        # PEP checkpoint telemetry using iptables packet counters.
        # Each stage probes the corresponding PEP checkpoint, reads the
        # packet counter delta, then maps it to Poisson alert telemetry.
        # ------------------------------------------------------------
        pep = pep_nodes[k]
        pep_ip = f"10.0.0.{11 + k}"

        before = read_packet_counter(pep)

        # Real packet activity toward the checkpoint.
        dc1.cmd(f"ping -c 1 -W 1 {pep_ip} >/dev/null 2>&1")

        after = read_packet_counter(pep)
        counter_delta = max(0, after - before)

        # Risk-sensitive alert intensity driven by real counter activity.
        base_lambda = 0.6 + 2.0 * risk
        obs = counter_to_alerts(
            counter_delta=counter_delta,
            base_lambda=base_lambda,
            rng=rng,
        )

        total_counter_delta += counter_delta
        total_alerts += obs

        belief_pred = belief_filter.predict(belief, p_attack=p_attack, risk=risk)
        belief = belief_filter.update(belief_pred, telemetry.likelihood_vector(obs))

        risk_score = policy.risk_score(belief)
        if risk_score >= policy.theta_reroute and first_detect_step is None:
            first_detect_step = k

    if not stopped and k == 6:
        completed = True

    success = bool(completed and state in (SAFE, RECON))

    if first_comp_step is not None and first_detect_step is not None:
        detection_latency = max(0, first_detect_step - first_comp_step)

    return {
        "episode": episode_id,
        "success": int(success),
        "completed": int(completed),
        "stopped": int(stopped),
        "final_state": int(state),
        "ever_compromised": int(ever_compromised),
        "severe_compromised": int(severe_compromised),
        "reroutes": int(reroutes),
        "detection_latency": detection_latency,
        "final_path": int(current_path),
        "pep_counter_delta": int(total_counter_delta),
        "pep_alerts": int(total_alerts),
    }


def write_csv(path: str, rows: list[dict]):
    with open(path, "w", newline="") as f:
        fields = [
            "scenario",
            "episode",
            "success",
            "completed",
            "stopped",
            "final_state",
            "ever_compromised",
            "severe_compromised",
            "reroutes",
            "detection_latency",
            "final_path",
            "pep_counter_delta",
            "pep_alerts",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def install_ovs_forwarding(net):
    print("[EMULATION] Installing OVS NORMAL forwarding rules...")

    for sw_name in ["s1", "s2", "s3", "s4", "s5", "s6"]:
        sw = net.get(sw_name)

        sw.cmd(f"ovs-vsctl set-fail-mode {sw_name} standalone")
        sw.cmd(f"ovs-vsctl set Bridge {sw_name} stp_enable=true")

        sw.cmd(f"ovs-ofctl del-flows {sw_name}")
        sw.cmd(f"ovs-ofctl add-flow {sw_name} priority=0,actions=NORMAL")

    print("[EMULATION] Waiting for OVS/STP forwarding to settle...")
    time.sleep(30)


def install_iptables_telemetry(net):
    print("[EMULATION] Installing iptables telemetry rules at PEP checkpoints...")

    pep_nodes = []

    for i in range(1, 8):
        pep = net.get(f"pep{i}")
        setup_iptables_rule(pep)
        pep_nodes.append(pep)

    return pep_nodes


def test_connectivity(net):
    print("[EMULATION] Testing DC connectivity...")

    dc1, dc2 = net.get("dc1", "dc2")

    dc1.cmd("arp -s 10.0.0.2 00:00:00:00:00:02")
    dc2.cmd("arp -s 10.0.0.1 00:00:00:00:00:01")

    ping_out = dc1.cmd("ping -c 3 -W 2 10.0.0.2")
    print(ping_out)

    return dc1, dc2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--theta_stop", type=float, default=0.65)
    parser.add_argument("--theta_reroute", type=float, default=0.40)
    parser.add_argument("--static_theta", type=float, default=0.80)
    parser.add_argument("--p_attack", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    outdir, csvdir = ensure_dirs()
    print(f"[EMULATION] RUN_TAG={RUN_TAG}")
    print(f"[EMULATION] Output directory: {outdir}")

    net = None

    try:
        print("[EMULATION] Starting Containernet topology...")
        net = build_topology()
        net.start()

        install_ovs_forwarding(net)
        pep_nodes = install_iptables_telemetry(net)
        dc1, dc2 = test_connectivity(net)

        policy = TFPRuntimePolicy(
            theta_stop=args.theta_stop,
            theta_reroute=args.theta_reroute,
        )

        telemetry = PoissonTelemetryGenerator()
        belief_filter = RuntimeBeliefFilter()
        rng = np.random.default_rng(args.seed)

        rows = []

        scenarios = [
            ("static_no_reroute", args.static_theta),
            ("tfp_reroute_enabled", None),
        ]

        for scenario, theta_static in scenarios:
            print(f"[EMULATION] Running scenario: {scenario}")

            for ep in range(args.episodes):
                row = run_episode(
                    rng=rng,
                    policy=policy,
                    telemetry=telemetry,
                    belief_filter=belief_filter,
                    theta_static=theta_static,
                    p_attack=args.p_attack,
                    episode_id=ep,
                    pep_nodes=pep_nodes,
                    dc1=dc1,
                )

                row["scenario"] = scenario
                rows.append(row)

                if (ep + 1) % 50 == 0:
                    print(f"[EMULATION] {scenario}: episode {ep + 1}/{args.episodes}")

        csv_path = os.path.join(csvdir, f"emulation_metrics_{RUN_TAG}.csv")
        write_csv(csv_path, rows)

        print("\n[SAVED]")
        print(f"Emulation CSV: {csv_path}")
        print("\nTo plot:")
        print(
            "python -m src.emulation.plot_emulation_results "
            f"--csv {csv_path} "
            f"--outdir {os.path.join(outdir, 'plots')}"
        )

    finally:
        if net is not None:
            print("[EMULATION] Stopping Containernet topology...")
            net.stop()


if __name__ == "__main__":
    main()