from __future__ import annotations

import re
import numpy as np


def setup_iptables_rule(pep):
    """
    Install a simple packet counting rule inside a PEP container.
    """

    pep.cmd("iptables -F")
    pep.cmd("iptables -A INPUT -j ACCEPT")
    pep.cmd("iptables -A OUTPUT -j ACCEPT")
    pep.cmd("iptables -A FORWARD -j ACCEPT")

    # Counting rule
    pep.cmd(
        "iptables -A INPUT -p icmp -j ACCEPT"
    )


def read_packet_counter(pep) -> int:
    """
    Read iptables packet counter from INPUT chain.
    """

    out = pep.cmd("iptables -L INPUT -v -n -x")

    matches = re.findall(r"^\s*(\d+)\s+\d+", out, flags=re.MULTILINE)

    if not matches:
        return 0

    try:
        return int(matches[-1])
    except Exception:
        return 0


def counter_to_alerts(
    counter_delta: int,
    base_lambda: float,
    rng: np.random.Generator,
):
    """
    Convert packet counter activity into Poisson alerts.
    """

    lam = base_lambda + 0.15 * counter_delta

    lam = max(0.05, float(lam))

    return int(rng.poisson(lam))