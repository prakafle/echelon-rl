"""Soft actor-critic with Lagrange multipliers (SAC-Lagrangian), an off-policy alternative to PPO-Lagrangian.

* Twin reward critics with target networks (Polyak averaging) and a tanh-squashed Gaussian actor.
* One cost critic per constraint (one network with n_c outputs) and its own target network.
* Automatic entropy temperature tuned toward a target entropy of -dim(A).
* Actor loss: E[ alpha log pi(a|s) - min_i Q_r,i(s,a) + sum_k lambda_k Q_ck(s,a) ] / (1 + sum_k lambda_k).
* lambda follows projected dual ascent on the measured per-step constraint values of each finished episode batch.
* The observation normalizer is fitted during the random warm-up and then frozen, so the critics see fixed inputs.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from echelon.agents.common import (
    LagrangeConfig,
    LagrangeMultipliers,
    RunningNormalizer,
    TorchPolicy,
    mlp,
    selection_score,
)
from echelon.env.config import EnvConfig
from echelon.env.inventory_env import VecInventoryEnv
from echelon.env.scenarios import generate_scenarios
from echelon.eval.rollout import rollout
from echelon.utils.checkpoint import REQUEUE_EXIT_CODE, PreemptionFlag, load_checkpoint, save_checkpoint
from echelon.utils.logging import CSVLogger, write_json

LOG_STD_MIN, LOG_STD_MAX = -5.0, 1.0


@dataclass
class SACConfig:
    n_envs: int = 16
    total_steps: int = 500_000
    warmup_steps: int = 20_000
    buffer_size: int = 500_000
    batch_size: int = 256
    updates_per_vec_step: int = 4
    hidden: int = 256
    lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    init_alpha: float = 0.1
    eval_every: int = 20  # in episode batches
    eval_episodes: int = 64
    ckpt_every: int = 20
    lagrange: LagrangeConfig = field(default_factory=LagrangeConfig)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SACConfig:
        d = dict(d)
        lag = LagrangeConfig(**d.pop("lagrange", {}))
        return cls(**d, lagrange=lag)


class SquashedActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int) -> None:
        super().__init__()
        self.body = mlp(obs_dim, 2 * act_dim, hidden, act=nn.ReLU)
        self.act_dim = act_dim

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.body(obs)
        mu, log_std = out[..., : self.act_dim], out[..., self.act_dim :]
        return mu, log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self(obs)
        dist = torch.distributions.Normal(mu, log_std.exp())
        u = dist.rsample()
        a = torch.tanh(u)
        logp = dist.log_prob(u).sum(-1) - (2 * (np.log(2.0) - u - F.softplus(-2 * u))).sum(-1)
        return a, logp

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self(obs)[0])


class QNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int, n_out: int) -> None:
        super().__init__()
        self.net = mlp(obs_dim + act_dim, n_out, hidden, act=nn.ReLU)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(torch.cat([obs, act], dim=-1))
        return out


class ReplayBuffer:
    def __init__(self, size: int, obs_dim: int, act_dim: int, n_c: int) -> None:
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.act = np.zeros((size, act_dim), dtype=np.float32)
        self.rew = np.zeros(size, dtype=np.float32)
        self.cost = np.zeros((size, n_c), dtype=np.float32)
        self.done = np.zeros(size, dtype=np.float32)
        self.size, self.ptr, self.full = size, 0, False

    def add(self, o: np.ndarray, a: np.ndarray, r: np.ndarray, c: np.ndarray, o2: np.ndarray, d: float) -> None:
        n = o.shape[0]
        idx = (self.ptr + np.arange(n)) % self.size
        self.obs[idx], self.act[idx], self.rew[idx], self.cost[idx], self.next_obs[idx] = o, a, r, c, o2
        self.done[idx] = d
        self.ptr = int((self.ptr + n) % self.size)
        self.full = self.full or self.ptr < n

    def __len__(self) -> int:
        return self.size if self.full else self.ptr

    def sample(self, n: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        idx = rng.integers(0, len(self), size=n)
        return {k: torch.as_tensor(getattr(self, k)[idx]) for k in ("obs", "act", "rew", "cost", "next_obs", "done")}

    def state_dict(self) -> dict[str, Any]:
        n = len(self)
        return {k: getattr(self, k)[:n].copy() for k in ("obs", "next_obs", "act", "rew", "cost", "done")} | {
            "ptr": self.ptr,
            "full": self.full,
        }

    def load_state_dict(self, s: dict[str, Any]) -> None:
        n = s["obs"].shape[0]
        for k in ("obs", "next_obs", "act", "rew", "cost", "done"):
            getattr(self, k)[:n] = s[k]
        self.ptr, self.full = int(s["ptr"]), bool(s["full"])


class SACLagrangian:
    def __init__(self, env_cfg: EnvConfig, cfg: SACConfig, seed: int, out_dir: Path) -> None:
        self.env_cfg, self.cfg, self.seed, self.out_dir = env_cfg, cfg, seed, Path(out_dir)
        self.env = VecInventoryEnv(env_cfg, cfg.n_envs, seed=seed)
        self.rng = np.random.default_rng(seed + 1)
        od, ad, n_c = env_cfg.obs_dim, env_cfg.action_dim, env_cfg.n_constraints
        self.actor = SquashedActor(od, ad, cfg.hidden)
        self.q_r = QNet(od, ad, cfg.hidden, 2)  # two heads = twin critics
        self.q_c = QNet(od, ad, cfg.hidden, n_c)
        self.q_r_targ, self.q_c_targ = copy.deepcopy(self.q_r), copy.deepcopy(self.q_c)
        for p in [*self.q_r_targ.parameters(), *self.q_c_targ.parameters()]:
            p.requires_grad_(False)
        self.log_alpha = torch.tensor(np.log(cfg.init_alpha), dtype=torch.float32, requires_grad=True)
        self.target_entropy = -float(ad)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.opt_q = torch.optim.Adam([*self.q_r.parameters(), *self.q_c.parameters()], lr=cfg.lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, od, ad, n_c)
        self.norm = RunningNormalizer(od)
        self.lam = LagrangeMultipliers(cfg.lagrange, env_cfg.constraint_thresholds)
        self.reward_scale = 1.0 / (env_cfg.price * env_cfg.total_base_demand)
        self.env_steps = 0
        self.episodes = 0
        self.best_val = -np.inf
        self.val_scen = generate_scenarios(env_cfg, cfg.eval_episodes, seed=900_000 + seed)
        self.raw_warmup: list[np.ndarray] = []

    def policy(self) -> TorchPolicy:
        return TorchPolicy("sac_lagrangian", self.actor.deterministic, self.norm)

    def state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "q_r": self.q_r.state_dict(),
            "q_c": self.q_c.state_dict(),
            "q_r_targ": self.q_r_targ.state_dict(),
            "q_c_targ": self.q_c_targ.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_q": self.opt_q.state_dict(),
            "opt_alpha": self.opt_alpha.state_dict(),
            "buffer": self.buffer.state_dict(),
            "norm": self.norm.state_dict(),
            "lam": self.lam.value,
            "env_steps": self.env_steps,
            "episodes": self.episodes,
            "best_val": self.best_val,
            "rng": self.rng.bit_generator.state,
            "env_rng": self.env.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "config": asdict(self.cfg),
            "env_config": self.env_cfg.to_dict(),
        }

    def load_state_dict(self, s: dict[str, Any]) -> None:
        for name in ("actor", "q_r", "q_c", "q_r_targ", "q_c_targ", "opt_actor", "opt_q", "opt_alpha"):
            getattr(self, name).load_state_dict(s[name])
        with torch.no_grad():
            self.log_alpha.copy_(s["log_alpha"])
        self.buffer.load_state_dict(s["buffer"])
        self.norm.load_state_dict(s["norm"])
        self.lam.value = np.asarray(s["lam"])
        self.env_steps, self.episodes, self.best_val = int(s["env_steps"]), int(s["episodes"]), float(s["best_val"])
        self.rng.bit_generator.state = s["rng"]
        self.env.rng.bit_generator.state = s["env_rng"]
        torch.set_rng_state(s["torch_rng"])

    def update(self) -> dict[str, float]:
        cfg = self.cfg
        b = self.buffer.sample(cfg.batch_size, self.rng)
        lam = torch.as_tensor(self.lam.value, dtype=torch.float32)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor.sample(b["next_obs"])
            q_next = self.q_r_targ(b["next_obs"], a2).min(-1).values - alpha * logp2
            y_r = b["rew"] + cfg.gamma * (1 - b["done"]) * q_next
            y_c = b["cost"] + cfg.gamma * (1 - b["done"])[:, None] * self.q_c_targ(b["next_obs"], a2)
        q_loss = ((self.q_r(b["obs"], b["act"]) - y_r[:, None]) ** 2).mean() + (
            (self.q_c(b["obs"], b["act"]) - y_c) ** 2
        ).mean()
        self.opt_q.zero_grad()
        q_loss.backward()
        self.opt_q.step()

        a, logp = self.actor.sample(b["obs"])
        q_r = self.q_r(b["obs"], a).min(-1).values
        q_c = (self.q_c(b["obs"], a) * lam).sum(-1)
        pi_loss = ((alpha * logp - q_r + q_c) / (1.0 + lam.sum())).mean()
        self.opt_actor.zero_grad()
        pi_loss.backward()
        self.opt_actor.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad()
        alpha_loss.backward()
        self.opt_alpha.step()

        with torch.no_grad():
            for net, targ in ((self.q_r, self.q_r_targ), (self.q_c, self.q_c_targ)):
                for p, pt in zip(net.parameters(), targ.parameters(), strict=True):
                    pt.mul_(1 - cfg.tau).add_(cfg.tau * p)
        return {
            "q_loss": q_loss.item(),
            "pi_loss": pi_loss.item(),
            "alpha": alpha.item(),
            "entropy": -logp.mean().item(),
        }

    def validate(self) -> dict[str, float]:
        m = rollout(self.policy(), self.env_cfg, self.val_scen)
        return {
            "val_profit": float(m.profit.mean()),
            "val_c1": float(m.c1_service.mean()),
            "val_c2": float(m.c2_smooth.mean()),
            "val_feasible": float(m.feasible.mean()),
        }

    def run_episode_batch(self) -> dict[str, float]:
        """One episode on every env copy, with gradient updates interleaved once warm-up is over."""
        env, cfg, ecfg = self.env, self.cfg, self.env_cfg
        o = env.reset()
        costs = np.zeros((cfg.n_envs, ecfg.n_constraints))
        profit = np.zeros(cfg.n_envs)
        lost = np.zeros(cfg.n_envs)
        demand = np.zeros(cfg.n_envs)
        stats: dict[str, list[float]] = {}
        warm = self.env_steps < cfg.warmup_steps
        while not env.done:
            if warm:
                self.raw_warmup.append(o)
                a = self.rng.uniform(-1.0, 1.0, size=(cfg.n_envs, ecfg.action_dim)).astype(np.float32)
            else:
                with torch.no_grad():
                    a = self.actor.sample(torch.as_tensor(self.norm(o)))[0].numpy()
            o2, r, c, done, info = env.step(env.scale_action(a))
            self.buffer.add(
                self.norm(o) if not warm else o,
                a,
                r * self.reward_scale,
                c,
                self.norm(o2) if not warm else o2,
                float(done),
            )
            o = o2
            costs += c
            profit += r
            lost += info.lost.sum(axis=1)
            demand += info.demand.sum(axis=1)
            self.env_steps += cfg.n_envs
            if not warm:
                for _ in range(cfg.updates_per_vec_step):
                    for k, v in self.update().items():
                        stats.setdefault(k, []).append(v)
        if warm and self.env_steps >= cfg.warmup_steps:
            self._finish_warmup()
        self.episodes += 1
        j_hat = costs.mean(axis=0) / ecfg.horizon
        lam = self.lam.update(j_hat) if not warm else self.lam.value
        return {
            "profit": float(profit.mean()),
            "fill_rate": float((1 - lost / np.maximum(demand, 1)).mean()),
            "J_c1": float(j_hat[0]),
            "J_c2": float(j_hat[1]),
            "lambda_1": float(lam[0]),
            "lambda_2": float(lam[1]),
            **{k: float(np.mean(v)) for k, v in stats.items()},
        }

    def _finish_warmup(self) -> None:
        """Fit and freeze the normalizer on warm-up observations, then normalize what is already in the buffer."""
        self.norm.update(np.concatenate(self.raw_warmup))
        self.norm.frozen = True
        n = len(self.buffer)
        self.buffer.obs[:n] = self.norm(self.buffer.obs[:n])
        self.buffer.next_obs[:n] = self.norm(self.buffer.next_obs[:n])
        self.raw_warmup = []

    def train(self, resume: bool = True) -> int:
        ckpt_path = self.out_dir / "checkpoint.pt"
        if resume and (state := load_checkpoint(ckpt_path)) is not None:
            self.load_state_dict(state)
            print(f"resumed at {self.env_steps} env steps", flush=True)
        write_json(
            {"algo": "sac_lagrangian", "seed": self.seed, "sac": asdict(self.cfg), "env": self.env_cfg.to_dict()},
            self.out_dir / "config_resolved.json",
        )
        logger = CSVLogger(self.out_dir / "train_log.csv")
        flag = PreemptionFlag()
        while self.env_steps < self.cfg.total_steps:
            t0 = time.time()
            row: dict[str, Any] = {"episode_batch": self.episodes + 1}
            row.update(self.run_episode_batch())
            row["env_steps"] = self.env_steps
            row["seconds"] = time.time() - t0
            if self.norm.frozen and (
                self.episodes % self.cfg.eval_every == 0 or self.env_steps >= self.cfg.total_steps
            ):
                val = self.validate()
                row.update(val)
                score = selection_score(val, self.env_cfg.max_order_change)
                if score > self.best_val or not (self.out_dir / "policy_best.pt").exists():
                    self.best_val = max(self.best_val, score)
                    save_checkpoint(
                        {
                            "actor": self.actor.state_dict(),
                            "norm": self.norm.state_dict(),
                            "episodes": self.episodes,
                            **val,
                        },
                        self.out_dir / "policy_best.pt",
                    )
            logger.log(row)
            if self.episodes % 10 == 0:
                print(
                    " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True
                )
            if self.episodes % self.cfg.ckpt_every == 0 or flag.triggered:
                save_checkpoint(self.state_dict(), ckpt_path)
            if flag.triggered:
                print("preemption signal received, checkpoint saved", flush=True)
                return REQUEUE_EXIT_CODE
        save_checkpoint(self.state_dict(), ckpt_path)
        save_checkpoint(
            {"actor": self.actor.state_dict(), "norm": self.norm.state_dict(), "episodes": self.episodes},
            self.out_dir / "policy_last.pt",
        )
        (self.out_dir / "DONE").touch()
        return 0


def load_sac_policy(path: Path, env_cfg: EnvConfig, hidden: int) -> TorchPolicy:
    state = load_checkpoint(path)
    if state is None:
        raise FileNotFoundError(path)
    actor = SquashedActor(env_cfg.obs_dim, env_cfg.action_dim, hidden)
    actor.load_state_dict(state["actor"])
    norm = RunningNormalizer(env_cfg.obs_dim)
    norm.load_state_dict(state["norm"])
    norm.frozen = True
    return TorchPolicy("sac_lagrangian", actor.deterministic, norm)
