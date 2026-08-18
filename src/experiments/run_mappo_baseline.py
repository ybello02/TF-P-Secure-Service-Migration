from __future__ import annotations

import os
import csv
from dataclasses import dataclass
from datetime import datetime
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from src.experiments.run_tfp import make_env_factory, GAMMA, K_STAGES
from src.tfp.best_response import (
    rollout_value,
    grid_best_response_defender,
    grid_best_response_attacker,
)


RUN_TAG = datetime.now().strftime("mappo_%Y%m%d_%H%M%S")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEF_ACTIONS = ["C", "R", "S"]
ATT_ACTIONS = ["A", "T"]


@dataclass
class MAPPOConfig:
    train_iters: int = 100
    episodes_per_iter: int = 80
    eval_episodes: int = 400

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    entropy_coef: float = 0.01
    value_coef: float = 0.50

    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    update_epochs: int = 8
    minibatch_size: int = 512

    hidden_dim: int = 128
    max_grad_norm: float = 0.5

    exploit_every: int = 5
    N_rollouts_exploit: int = 80
    theta_grid_step: float = 0.05

    attacker_theta_min: float = 0.60
    attacker_theta_max: float = 1.00
    defender_theta_stop_min: float = 0.30
    defender_theta_stop_max: float = 1.00
    defender_theta_reroute_min: float = 0.00
    defender_theta_reroute_max: float = 0.90

    kappa_attacker: float = 20.0
    kappa_stop: float = 16.0
    kappa_reroute: float = 10.0

    seed: int = 123
    log_every: int = 1


class MLPActor(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class MLPCritic(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class FixedAttackProb:
    def __init__(self, p_attack: float):
        self.p_attack = float(np.clip(p_attack, 0.0, 1.0))

    def attack_prob(self, bA: float) -> float:
        return self.p_attack


class MAPPODefenderPolicy:
    def __init__(self, actorD: nn.Module):
        self.actorD = actorD

    def _probs(self, bD) -> np.ndarray:
        x = torch.tensor(np.asarray(bD, dtype=np.float32), device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(self.actorD(x), dim=-1)[0].detach().cpu().numpy()
        return np.asarray(p, dtype=float)

    def action(self, bD, rng: np.random.Generator, deterministic: bool = False) -> str:
        p = self._probs(bD)
        if deterministic:
            idx = int(np.argmax(p))
        else:
            idx = int(rng.choice(len(DEF_ACTIONS), p=p / max(np.sum(p), 1e-12)))
        return DEF_ACTIONS[idx]

    def action_probs(self, bD) -> dict[str, float]:
        p = self._probs(bD)
        return {
            "C": float(p[0]),
            "R": float(p[1]),
            "S": float(p[2]),
        }

    def continue_prob(self, bD) -> float:
        return self.action_probs(bD)["C"]

    def reroute_prob(self, bD) -> float:
        return self.action_probs(bD)["R"]

    def stop_prob(self, bD) -> float:
        return self.action_probs(bD)["S"]


class MAPPOAttackerPolicy:
    def __init__(self, actorA: nn.Module):
        self.actorA = actorA

    def _probs(self, bA: float) -> np.ndarray:
        x = torch.tensor(np.asarray([float(bA)], dtype=np.float32), device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(self.actorA(x), dim=-1)[0].detach().cpu().numpy()
        return np.asarray(p, dtype=float)

    def action(self, bA: float, rng: np.random.Generator, deterministic: bool = False) -> str:
        p = self._probs(bA)
        if deterministic:
            idx = int(np.argmax(p))
        else:
            idx = int(rng.choice(len(ATT_ACTIONS), p=p / max(np.sum(p), 1e-12)))
        return ATT_ACTIONS[idx]

    def attack_prob(self, bA: float) -> float:
        return float(self._probs(bA)[0])


def ensure_dirs():
    outdir = os.path.join("outputs", "runs", RUN_TAG)
    csvdir = os.path.join(outdir, "csv")
    os.makedirs(csvdir, exist_ok=True)
    return outdir, csvdir


def defender_obs(env) -> np.ndarray:
    return np.asarray(env.bD, dtype=np.float32)


def attacker_obs(env) -> np.ndarray:
    return np.asarray([float(env.bA)], dtype=np.float32)


def central_obs(env) -> np.ndarray:
    return np.asarray(
        list(env.bD.astype(np.float32))
        + [
            float(env.bA),
            float(env.k) / max(float(env.K), 1.0),
            float(env.current_path_idx) / max(float(env.M - 1), 1.0),
        ],
        dtype=np.float32,
    )


def compute_gae(rewards, values, dones, gamma, lam):
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)

    adv = np.zeros_like(rewards, dtype=np.float32)
    last_gae = 0.0

    for t in reversed(range(len(rewards))):
        next_value = values[t + 1] if t + 1 < len(values) else 0.0
        next_nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        last_gae = delta + gamma * lam * next_nonterminal * last_gae
        adv[t] = last_gae

    ret = adv + values[: len(rewards)]
    return adv, ret


def normalize_adv(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean()) / (x.std(unbiased=False) + 1e-8)


def collect_batch(env_factory, cfg, actorD, actorA, criticD, criticA, rng):
    data = {
        "obsD": [],
        "obsA": [],
        "obsC": [],
        "actD": [],
        "actA": [],
        "logpD": [],
        "logpA": [],
        "valD": [],
        "valA": [],
        "rewD": [],
        "rewA": [],
        "done": [],
    }

    ep_stats = []

    actorD.eval()
    actorA.eval()
    criticD.eval()
    criticA.eval()

    for _ in range(cfg.episodes_per_iter):
        env = env_factory()
        env.reset(seed=int(rng.integers(1, 2**31 - 1)))

        done = False
        ep_return = 0.0
        steps = 0
        completed = False
        stopped = False
        final_state = None
        ever_comp = False
        severe_comp = False
        reroutes = 0

        while not done:
            oD = defender_obs(env)
            oA = attacker_obs(env)
            oC = central_obs(env)

            tD = torch.tensor(oD, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            tA = torch.tensor(oA, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            tC = torch.tensor(oC, dtype=torch.float32, device=DEVICE).unsqueeze(0)

            with torch.no_grad():
                logitsD = actorD(tD)
                logitsA = actorA(tA)

                distD = Categorical(logits=logitsD)
                distA = Categorical(logits=logitsA)

                aD_idx = distD.sample()
                aA_idx = distA.sample()

                logpD = distD.log_prob(aD_idx)
                logpA = distA.log_prob(aA_idx)

                vD = criticD(tC)
                vA = criticA(tC)

                p_attack = torch.softmax(logitsA, dim=-1)[0, 0].item()

            a_def = DEF_ACTIONS[int(aD_idx.item())]
            a_att = ATT_ACTIONS[int(aA_idx.item())]

            sr = env.step(
                a_def=a_def,
                a_att=a_att,
                attacker_policy=FixedAttackProb(p_attack),
            )

            rD = float(sr.reward)
            rA = -rD

            data["obsD"].append(oD)
            data["obsA"].append(oA)
            data["obsC"].append(oC)
            data["actD"].append(int(aD_idx.item()))
            data["actA"].append(int(aA_idx.item()))
            data["logpD"].append(float(logpD.item()))
            data["logpA"].append(float(logpA.item()))
            data["valD"].append(float(vD.item()))
            data["valA"].append(float(vA.item()))
            data["rewD"].append(rD)
            data["rewA"].append(rA)
            data["done"].append(float(sr.done))

            ep_return += rD
            steps += 1
            done = sr.done

            state = int(sr.info.get("state", env.s))
            if state >= 3:
                ever_comp = True
            if state >= 4:
                severe_comp = True

            if sr.info.get("rerouted", False):
                reroutes += 1

            completed = completed or bool(sr.info.get("completed", False))
            stopped = stopped or bool(sr.info.get("stopped", False))

            if sr.info.get("final_state", None) is not None:
                final_state = int(sr.info["final_state"])

        success = bool(completed and final_state in (0, 1))

        ep_stats.append(
            {
                "return": ep_return,
                "success": success,
                "stopped": stopped,
                "ever_comp": ever_comp,
                "severe_comp": severe_comp,
                "reroutes": reroutes,
                "steps": steps,
            }
        )

    return data, ep_stats


def summarize_episode_stats(ep_stats):
    n = max(len(ep_stats), 1)

    returns = np.asarray([e["return"] for e in ep_stats], dtype=float)
    successes = np.asarray([e["success"] for e in ep_stats], dtype=float)
    severe = np.asarray([e["severe_comp"] for e in ep_stats], dtype=float)
    ever_comp = np.asarray([e["ever_comp"] for e in ep_stats], dtype=float)
    stopped = np.asarray([e["stopped"] for e in ep_stats], dtype=float)
    reroutes = np.asarray([e["reroutes"] for e in ep_stats], dtype=float)
    steps = np.asarray([e["steps"] for e in ep_stats], dtype=float)

    return {
        "train_return_mean": float(np.mean(returns)),
        "train_success_mean": float(np.mean(successes)),
        "train_prevention_mean": float(1.0 - np.mean(ever_comp)),
        "train_severe_mean": float(np.mean(severe)),
        "train_stop_rate": float(np.mean(stopped)),
        "train_avg_reroutes": float(np.mean(reroutes)),
        "train_avg_steps": float(np.mean(steps)),
        "train_episodes": int(n),
    }


def make_tensors(data, cfg):
    obsD = torch.tensor(np.asarray(data["obsD"]), dtype=torch.float32, device=DEVICE)
    obsA = torch.tensor(np.asarray(data["obsA"]), dtype=torch.float32, device=DEVICE)
    obsC = torch.tensor(np.asarray(data["obsC"]), dtype=torch.float32, device=DEVICE)

    actD = torch.tensor(data["actD"], dtype=torch.long, device=DEVICE)
    actA = torch.tensor(data["actA"], dtype=torch.long, device=DEVICE)

    old_logpD = torch.tensor(data["logpD"], dtype=torch.float32, device=DEVICE)
    old_logpA = torch.tensor(data["logpA"], dtype=torch.float32, device=DEVICE)

    valD_np = np.asarray(data["valD"] + [0.0], dtype=np.float32)
    valA_np = np.asarray(data["valA"] + [0.0], dtype=np.float32)

    advD, retD = compute_gae(data["rewD"], valD_np, data["done"], cfg.gamma, cfg.gae_lambda)
    advA, retA = compute_gae(data["rewA"], valA_np, data["done"], cfg.gamma, cfg.gae_lambda)

    advD = normalize_adv(torch.tensor(advD, dtype=torch.float32, device=DEVICE))
    advA = normalize_adv(torch.tensor(advA, dtype=torch.float32, device=DEVICE))

    retD = torch.tensor(retD, dtype=torch.float32, device=DEVICE)
    retA = torch.tensor(retA, dtype=torch.float32, device=DEVICE)

    return obsD, obsA, obsC, actD, actA, old_logpD, old_logpA, advD, advA, retD, retA


def ppo_update(
    cfg,
    actorD,
    actorA,
    criticD,
    criticA,
    opt_actorD,
    opt_actorA,
    opt_criticD,
    opt_criticA,
    tensors,
):
    (
        obsD,
        obsA,
        obsC,
        actD,
        actA,
        old_logpD,
        old_logpA,
        advD,
        advA,
        retD,
        retA,
    ) = tensors

    n = obsD.shape[0]
    idxs = np.arange(n)

    actorD.train()
    actorA.train()
    criticD.train()
    criticA.train()

    losses = {}

    for _ in range(cfg.update_epochs):
        np.random.shuffle(idxs)

        for start in range(0, n, cfg.minibatch_size):
            mb = idxs[start : start + cfg.minibatch_size]
            mb = torch.tensor(mb, dtype=torch.long, device=DEVICE)

            logitsD = actorD(obsD[mb])
            distD = Categorical(logits=logitsD)
            logpD = distD.log_prob(actD[mb])
            entD = distD.entropy().mean()

            ratioD = torch.exp(logpD - old_logpD[mb])
            pgD1 = ratioD * advD[mb]
            pgD2 = torch.clamp(ratioD, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advD[mb]
            actor_lossD = -torch.min(pgD1, pgD2).mean() - cfg.entropy_coef * entD

            logitsA = actorA(obsA[mb])
            distA = Categorical(logits=logitsA)
            logpA = distA.log_prob(actA[mb])
            entA = distA.entropy().mean()

            ratioA = torch.exp(logpA - old_logpA[mb])
            pgA1 = ratioA * advA[mb]
            pgA2 = torch.clamp(ratioA, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advA[mb]
            actor_lossA = -torch.min(pgA1, pgA2).mean() - cfg.entropy_coef * entA

            valueD = criticD(obsC[mb])
            valueA = criticA(obsC[mb])

            critic_lossD = ((valueD - retD[mb]) ** 2).mean()
            critic_lossA = ((valueA - retA[mb]) ** 2).mean()

            opt_actorD.zero_grad()
            actor_lossD.backward()
            nn.utils.clip_grad_norm_(actorD.parameters(), cfg.max_grad_norm)
            opt_actorD.step()

            opt_actorA.zero_grad()
            actor_lossA.backward()
            nn.utils.clip_grad_norm_(actorA.parameters(), cfg.max_grad_norm)
            opt_actorA.step()

            opt_criticD.zero_grad()
            (cfg.value_coef * critic_lossD).backward()
            nn.utils.clip_grad_norm_(criticD.parameters(), cfg.max_grad_norm)
            opt_criticD.step()

            opt_criticA.zero_grad()
            (cfg.value_coef * critic_lossA).backward()
            nn.utils.clip_grad_norm_(criticA.parameters(), cfg.max_grad_norm)
            opt_criticA.step()

            losses = {
                "actor_loss_D": float(actor_lossD.item()),
                "actor_loss_A": float(actor_lossA.item()),
                "critic_loss_D": float(critic_lossD.item()),
                "critic_loss_A": float(critic_lossA.item()),
                "entropy_D": float(entD.item()),
                "entropy_A": float(entA.item()),
            }

    return losses


def eval_mappo(env_factory, actorD, actorA, N: int, seed: int):
    rng = np.random.default_rng(seed)

    returns = []
    successes = 0
    stops = 0
    rerouted_eps = 0
    total_reroutes = 0
    ever_comp = 0
    severe_comp = 0
    steps_list = []

    defender_policy = MAPPODefenderPolicy(actorD)
    attacker_policy = MAPPOAttackerPolicy(actorA)

    actorD.eval()
    actorA.eval()

    for _ in range(N):
        env = env_factory()
        env.reset(seed=int(rng.integers(1, 2**31 - 1)))

        done = False
        ret = 0.0
        steps = 0
        completed = False
        stopped = False
        final_state = None
        saw_comp = False
        saw_severe = False
        reroutes = 0

        while not done:
            bD = env.bD.copy()
            bA = float(env.bA)

            a_def = defender_policy.action(bD, rng=env.rng, deterministic=True)
            a_att = attacker_policy.action(bA, rng=env.rng, deterministic=True)
            p_attack = attacker_policy.attack_prob(bA)

            sr = env.step(
                a_def=a_def,
                a_att=a_att,
                attacker_policy=FixedAttackProb(p_attack),
            )

            ret += float(sr.reward)
            steps += 1
            done = sr.done

            state = int(sr.info.get("state", env.s))
            if state >= 3:
                saw_comp = True
            if state >= 4:
                saw_severe = True

            if sr.info.get("rerouted", False):
                reroutes += 1

            completed = completed or bool(sr.info.get("completed", False))
            stopped = stopped or bool(sr.info.get("stopped", False))

            if sr.info.get("final_state", None) is not None:
                final_state = int(sr.info["final_state"])

        returns.append(ret)
        steps_list.append(steps)

        if completed and final_state in (0, 1):
            successes += 1
        if stopped:
            stops += 1
        if reroutes > 0:
            rerouted_eps += 1
        total_reroutes += reroutes
        if saw_comp:
            ever_comp += 1
        if saw_severe:
            severe_comp += 1

    def se(p):
        return float(np.sqrt(max(p * (1.0 - p), 1e-12) / max(N, 1)))

    p_succ = successes / N
    p_prev = 1.0 - ever_comp / N
    p_severe = severe_comp / N

    return {
        "return_mean": float(np.mean(returns)),
        "success_mean": float(p_succ),
        "success_se": se(p_succ),
        "prevention_mean": float(p_prev),
        "prevention_se": se(p_prev),
        "severe_mean": float(p_severe),
        "severe_se": se(p_severe),
        "stop_rate": float(stops / N),
        "reroute_rate": float(rerouted_eps / N),
        "continue_rate": float(max(0.0, 1.0 - stops / N - rerouted_eps / N)),
        "avg_reroutes": float(total_reroutes / N),
        "avg_steps": float(np.mean(steps_list)),
    }


def compute_mappo_exploitability(env_factory, actorD, actorA, cfg: MAPPOConfig, seed: int):
    defender_policy = MAPPODefenderPolicy(actorD)
    attacker_policy = MAPPOAttackerPolicy(actorA)

    theta_grid_A = np.arange(
        cfg.attacker_theta_min,
        cfg.attacker_theta_max + 1e-12,
        cfg.theta_grid_step,
    )
    theta_grid_stop = np.arange(
        cfg.defender_theta_stop_min,
        cfg.defender_theta_stop_max + 1e-12,
        cfg.theta_grid_step,
    )
    theta_grid_reroute = np.arange(
        cfg.defender_theta_reroute_min,
        cfg.defender_theta_reroute_max + 1e-12,
        cfg.theta_grid_step,
    )

    current_stats = rollout_value(
        env_factory,
        defender=defender_policy,
        attacker=attacker_policy,
        N=cfg.N_rollouts_exploit,
        gamma=cfg.gamma,
        seed=seed,
        deterministic_actions=True,
    )
    V_current = float(current_stats.mean_return)

    brD, infoD = grid_best_response_defender(
        env_factory,
        attacker_mixture=attacker_policy,
        theta_stop_grid=theta_grid_stop,
        theta_reroute_grid=theta_grid_reroute,
        N_rollouts=cfg.N_rollouts_exploit,
        gamma=cfg.gamma,
        seed=seed + 17,
        kappa_stop=cfg.kappa_stop,
        kappa_reroute=cfg.kappa_reroute,
    )

    brD_stats = rollout_value(
        env_factory,
        defender=brD,
        attacker=attacker_policy,
        N=cfg.N_rollouts_exploit,
        gamma=cfg.gamma,
        seed=seed + 29,
        deterministic_actions=True,
    )
    V_BRD = float(brD_stats.mean_return)

    brA, infoA = grid_best_response_attacker(
        env_factory,
        defender_mixture=defender_policy,
        theta_grid=theta_grid_A,
        N_rollouts=cfg.N_rollouts_exploit,
        gamma=cfg.gamma,
        seed=seed + 43,
        kappa=cfg.kappa_attacker,
    )

    brA_stats = rollout_value(
        env_factory,
        defender=defender_policy,
        attacker=brA,
        N=cfg.N_rollouts_exploit,
        gamma=cfg.gamma,
        seed=seed + 59,
        deterministic_actions=True,
    )
    V_BRA = float(brA_stats.mean_return)

    delta_D = max(0.0, V_BRD - V_current)
    delta_A = max(0.0, V_current - V_BRA)
    delta_hat = delta_D + delta_A

    return {
        "delta_hat": float(delta_hat),
        "delta_D": float(delta_D),
        "delta_A": float(delta_A),
        "V_current": float(V_current),
        "V_BRD": float(V_BRD),
        "V_BRA": float(V_BRA),
        "theta_BRD_stop": float(infoD["best_theta_stop"]),
        "theta_BRD_reroute": float(infoD["best_theta_reroute"]),
        "theta_BRA": float(infoA["best_theta"]),
    }


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "iter",

            "return_mean",
            "success_mean", "success_se",
            "prevention_mean", "prevention_se",
            "severe_mean", "severe_se",
            "continue_rate", "reroute_rate", "stop_rate",
            "avg_reroutes", "avg_steps",

            "train_return_mean",
            "train_success_mean",
            "train_prevention_mean",
            "train_severe_mean",
            "train_stop_rate",
            "train_avg_reroutes",
            "train_avg_steps",
            "train_episodes",

            "actor_loss_D", "actor_loss_A",
            "critic_loss_D", "critic_loss_A",
            "entropy_D", "entropy_A",

            "delta_hat",
            "delta_D",
            "delta_A",
            "V_current",
            "V_BRD",
            "V_BRA",
            "theta_BRD_stop",
            "theta_BRD_reroute",
            "theta_BRA",
        ])
        w.writerows(rows)


def main():
    outdir, csvdir = ensure_dirs()

    cfg = MAPPOConfig()
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    print("\n[MAPPO] Starting MAPPO baseline")
    print(f"[MAPPO] RUN_TAG={RUN_TAG}")
    print(f"[MAPPO] device={DEVICE}")
    print(f"[MAPPO] output={outdir}")
    print(f"[MAPPO] exploitability every {cfg.exploit_every} iterations")
    print(f"[MAPPO] N_rollouts_exploit={cfg.N_rollouts_exploit}\n")

    env_factory = make_env_factory(seed_base=7, K=K_STAGES)

    actorD = MLPActor(5, len(DEF_ACTIONS), cfg.hidden_dim).to(DEVICE)
    actorA = MLPActor(1, len(ATT_ACTIONS), cfg.hidden_dim).to(DEVICE)

    criticD = MLPCritic(8, cfg.hidden_dim).to(DEVICE)
    criticA = MLPCritic(8, cfg.hidden_dim).to(DEVICE)

    opt_actorD = optim.Adam(actorD.parameters(), lr=cfg.actor_lr)
    opt_actorA = optim.Adam(actorA.parameters(), lr=cfg.actor_lr)
    opt_criticD = optim.Adam(criticD.parameters(), lr=cfg.critic_lr)
    opt_criticA = optim.Adam(criticA.parameters(), lr=cfg.critic_lr)

    rng = np.random.default_rng(cfg.seed)
    rows = []

    last_exploit = {
        "delta_hat": np.nan,
        "delta_D": np.nan,
        "delta_A": np.nan,
        "V_current": np.nan,
        "V_BRD": np.nan,
        "V_BRA": np.nan,
        "theta_BRD_stop": np.nan,
        "theta_BRD_reroute": np.nan,
        "theta_BRA": np.nan,
    }

    for it in range(1, cfg.train_iters + 1):
        batch, ep_stats = collect_batch(
            env_factory,
            cfg,
            actorD,
            actorA,
            criticD,
            criticA,
            rng,
        )

        train_stats = summarize_episode_stats(ep_stats)
        tensors = make_tensors(batch, cfg)

        losses = ppo_update(
            cfg,
            actorD,
            actorA,
            criticD,
            criticA,
            opt_actorD,
            opt_actorA,
            opt_criticD,
            opt_criticA,
            tensors,
        )

        eval_stats = eval_mappo(
            env_factory,
            actorD,
            actorA,
            N=cfg.eval_episodes,
            seed=10_000 + it,
        )

        if it == 1 or it % cfg.exploit_every == 0 or it == cfg.train_iters:
            print(f"[MAPPO] computing approximate exploitability at iter={it:03d} ...")
            last_exploit = compute_mappo_exploitability(
                env_factory,
                actorD,
                actorA,
                cfg,
                seed=50_000 + it,
            )

        rows.append([
            it,

            eval_stats["return_mean"],
            eval_stats["success_mean"], eval_stats["success_se"],
            eval_stats["prevention_mean"], eval_stats["prevention_se"],
            eval_stats["severe_mean"], eval_stats["severe_se"],
            eval_stats["continue_rate"], eval_stats["reroute_rate"], eval_stats["stop_rate"],
            eval_stats["avg_reroutes"], eval_stats["avg_steps"],

            train_stats["train_return_mean"],
            train_stats["train_success_mean"],
            train_stats["train_prevention_mean"],
            train_stats["train_severe_mean"],
            train_stats["train_stop_rate"],
            train_stats["train_avg_reroutes"],
            train_stats["train_avg_steps"],
            train_stats["train_episodes"],

            losses.get("actor_loss_D", np.nan),
            losses.get("actor_loss_A", np.nan),
            losses.get("critic_loss_D", np.nan),
            losses.get("critic_loss_A", np.nan),
            losses.get("entropy_D", np.nan),
            losses.get("entropy_A", np.nan),

            last_exploit["delta_hat"],
            last_exploit["delta_D"],
            last_exploit["delta_A"],
            last_exploit["V_current"],
            last_exploit["V_BRD"],
            last_exploit["V_BRA"],
            last_exploit["theta_BRD_stop"],
            last_exploit["theta_BRD_reroute"],
            last_exploit["theta_BRA"],
        ])

        if it == 1 or it % cfg.log_every == 0 or it == cfg.train_iters:
            print(
                f"[MAPPO] iter={it:03d}/{cfg.train_iters} | "
                f"return={eval_stats['return_mean']:.3f} | "
                f"succ={eval_stats['success_mean']:.3f} | "
                f"prev={eval_stats['prevention_mean']:.3f} | "
                f"severe={eval_stats['severe_mean']:.3f} | "
                f"cont={eval_stats['continue_rate']:.3f}, "
                f"reroute={eval_stats['reroute_rate']:.3f}, "
                f"stop={eval_stats['stop_rate']:.3f} | "
                f"delta={last_exploit['delta_hat']:.3f} | "
                f"H_D={losses.get('entropy_D', np.nan):.3f}, "
                f"H_A={losses.get('entropy_A', np.nan):.3f}"
            )

    csv_path = os.path.join(csvdir, f"mappo_metrics_{RUN_TAG}.csv")
    write_csv(csv_path, rows)

    model_path = os.path.join(outdir, f"mappo_models_{RUN_TAG}.pt")
    torch.save(
        {
            "actorD": actorD.state_dict(),
            "actorA": actorA.state_dict(),
            "criticD": criticD.state_dict(),
            "criticA": criticA.state_dict(),
            "config": cfg.__dict__,
        },
        model_path,
    )

    print("\n[SAVED]")
    print(f"MAPPO CSV: {csv_path}")
    print(f"MAPPO models: {model_path}")


if __name__ == "__main__":
    main()