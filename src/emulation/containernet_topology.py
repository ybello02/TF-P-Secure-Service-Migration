from __future__ import annotations


def build_topology():
    from mininet.net import Containernet
    from mininet.node import Controller, OVSSwitch
    from mininet.link import TCLink
    from mininet.log import setLogLevel

    setLogLevel("info")

    net = Containernet(
        controller=Controller,
        switch=OVSSwitch,
        autoSetMacs=True,
        autoStaticArp=True,
    )

    net.addController("c0")

    dc1 = net.addDocker(
        "dc1",
        ip="10.0.0.1/24",
        dimage="ubuntu:trusty",
        privileged=True,
    )

    dc2 = net.addDocker(
        "dc2",
        ip="10.0.0.2/24",
        dimage="ubuntu:trusty",
        privileged=True,
    )

    dc3 = net.addDocker(
        "dc3",
        ip="10.0.0.3/24",
        dimage="ubuntu:trusty",
        privileged=True,
    )

    peps = []

    for i in range(1, 8):
        pep = net.addDocker(
            f"pep{i}",
            ip=f"10.0.0.{10+i}/24",
            dimage="ubuntu:trusty",
            privileged=True,
        )

        peps.append(pep)

    sw_params = {
        "failMode": "standalone",
        "stp": True,
    }

    s1 = net.addSwitch("s1", **sw_params)
    s2 = net.addSwitch("s2", **sw_params)
    s3 = net.addSwitch("s3", **sw_params)
    s4 = net.addSwitch("s4", **sw_params)
    s5 = net.addSwitch("s5", **sw_params)
    s6 = net.addSwitch("s6", **sw_params)

    net.addLink(dc1, s1, cls=TCLink, delay="2ms", bw=100)
    net.addLink(dc2, s6, cls=TCLink, delay="2ms", bw=100)
    net.addLink(dc3, s6, cls=TCLink, delay="3ms", bw=100)

    # Path A
    net.addLink(s1, s2, cls=TCLink, delay="6ms", bw=80)
    net.addLink(s2, s3, cls=TCLink, delay="8ms", bw=70)
    net.addLink(s3, s6, cls=TCLink, delay="7ms", bw=80)

    # Path B
    net.addLink(s1, s4, cls=TCLink, delay="9ms", bw=70)
    net.addLink(s4, s5, cls=TCLink, delay="10ms", bw=60)
    net.addLink(s5, s6, cls=TCLink, delay="9ms", bw=70)

    net.addLink(peps[0], s1, cls=TCLink, delay="1ms", bw=100)
    net.addLink(peps[1], s2, cls=TCLink, delay="1ms", bw=100)
    net.addLink(peps[2], s3, cls=TCLink, delay="1ms", bw=100)
    net.addLink(peps[3], s6, cls=TCLink, delay="1ms", bw=100)
    net.addLink(peps[4], s4, cls=TCLink, delay="1ms", bw=100)
    net.addLink(peps[5], s5, cls=TCLink, delay="1ms", bw=100)
    net.addLink(peps[6], s6, cls=TCLink, delay="1ms", bw=100)

    return net