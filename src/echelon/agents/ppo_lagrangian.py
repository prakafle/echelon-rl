"""PPO with a Lagrangian for the constraints (PPO-Lagrangian).

The policy maximizes  L(pi, lambda) = J_r(pi) - sum_k lambda_k (J_ck(pi) - d_k)  and the multipliers follow projected
dual ascent on the measured constraint values. Separate value heads estimate the reward return and each cost return,
GAE gives one advantage per signal, and the policy uses A = (A_r - sum_k lambda_k A_ck) / (1 + sum_k lambda_k).
Rollouts are whole episodes (the horizon is fixed), so episode constraint values are measured exactly.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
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


@dataclass
class PPOConfig:
    n_envs: int = 64
    total_steps: int = 3_000_000
    hidden: int = 128
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 10
    minibatch: int = 1024
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    init_log_std: float = -0.5
    target_kl: float = 0.03
    eval_every: int = 10
    eval_episodes: int = 64
    ckpt_every: int = 10
    lagrange: LagrangeConfig = field(default_factory=LagrangeConfig)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PPOConfig:
        d = dict(d)
        lag = LagrangeConfig(**d.pop("lagrange", {}))
        return cls(**d, lagrange=lag)


class GaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int, init_log_std: float) -> None:
        super().__init__()
        self.mu = mlp(obs_dim, act_dim, hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.mu(obs), self.log_std.exp())

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.mu(obs), -1.0, 1.0)


def gae(rew: np.ndarray, val: np.ndarray, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """GAE for whole episodes: rew (T, N), val (T, N); the state after the last step is terminal."""
    t_len = rew.shape[0]
    adv = np.zeros_like(rew)
    last = np.zeros(rew.shape[1])
    for t in reversed(range(t_len)):
        next_v = val[t + 1] if t + 1 < t_len else 0.0
        delta = rew[t] + gamma * next_v - val[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + val


class PPOLagrangian:
    def __init__(self, env_cfg: EnvConfig, cfg: PPOConfig, seed: int, out_dir: Path) -> None:
        self.env_cfg, self.cfg, self.seed, self.out_dir = env_cfg, cfg, seed, Path(out_dir)
        self.env = VecInventoryEnv(env_cfg, cfg.n_envs, seed=seed)
        obs_dim, act_dim, n_c = env_cfg.obs_dim, env_cfg.action_dim, env_cfg.n_constraints
        self.actor = GaussianActor(obs_dim, act_dim, cfg.hidden, cfg.init_log_std)
        self.critic = mlp(obs_dim, 1 + n_c, cfg.hidden)
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=cfg.lr, eps=1e-5)
        self.norm = RunningNormalizer(obs_dim)
        self.lam = LagrangeMultipliers(cfg.lagrange, env_cfg.constraint_thresholds)
        self.reward_scale = 1.0 / (env_cfg.price * env_cfg.total_base_demand)
        self.iteration = 0
        self.best_val = -np.inf
        self.val_scen = generate_scenarios(env_cfg, cfg.eval_episodes, seed=900_000 + seed)
        self.steps_per_iter = cfg.n_envs * env_cfg.horizon
        self.n_iters = max(1, cfg.total_steps // self.steps_per_iter)

    # ------------------------------------------------------------------ checkpointing
    def state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "opt": self.opt.state_dict(),
            "norm": self.norm.state_dict(),
            "lam": self.lam.value,
            "iteration": self.iteration,
            "best_val": self.best_val,
            "env_rng": self.env.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "config": asdict(self.cfg),
            "env_config": self.env_cfg.to_dict(),
        }

    def load_state_dict(self, s: dict[str, Any]) -> None:
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        self.opt.load_state_dict(s["opt"])
        self.norm.load_state_dict(s["norm"])
        self.lam.value = np.asarray(s["lam"])
        self.iteration = int(s["iteration"])
        self.best_val = float(s["best_val"])
        self.env.rng.bit_generator.state = s["env_rng"]
        torch.set_rng_state(s["torch_rng"])

    def policy(self) -> TorchPolicy:
        return TorchPolicy("ppo_lagrangian", self.actor.deterministic, self.norm)

    # ------------------------------------------------------------------ training
    def collect(self) -> dict[str, np.ndarray]:
        env, t_len, n = self.env, self.env_cfg.horizon, self.cfg.n_envs
        obs_raw = np.zeros((t_len, n, self.env_cfg.obs_dim), dtype=np.float32)
        acts = np.zeros((t_len, n, self.env_cfg.action_dim), dtype=np.float32)
        logp = np.zeros((t_len, n), dtype=np.float32)
        rew = np.zeros((t_len, n))
        cost = np.zeros((t_len, n, self.env_cfg.n_constraints))
        lost = np.zeros(n)
        demand = np.zeros(n)
        o = env.reset()
        for t in range(t_len):
            obs_raw[t] = o
            with torch.no_grad():
                d = self.actor.dist(torch.as_tensor(self.norm(o)))
                u = d.sample()
                logp[t] = d.log_prob(u).sum(-1).numpy()
            acts[t] = u.numpy()
            o, r, c, _, info = env.step(env.scale_action(acts[t]))
            rew[t], cost[t] = r, c
            lost += info.lost.sum(axis=1)
            demand += info.demand.sum(axis=1)
        return {
            "obs_raw": obs_raw,
            "acts": acts,
            "logp": logp,
            "rew": rew,
            "cost": cost,
            "fill": 1.0 - lost / np.maximum(demand, 1.0),
        }

    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        cfg, n_c = self.cfg, self.env_cfg.n_constraints
        self.norm.update(batch["obs_raw"])
        obs = torch.as_tensor(self.norm(batch["obs_raw"]))  # (T, N, D)
        with torch.no_grad():
            values = self.critic(obs).numpy()  # (T, N, 1 + n_c)
        signals = np.concatenate([batch["rew"][..., None] * self.reward_scale, batch["cost"]], axis=-1)
        advs, rets = zip(
            *[gae(signals[..., i], values[..., i], cfg.gamma, cfg.gae_lambda) for i in range(1 + n_c)], strict=True
        )
        adv_all = np.stack(advs, axis=-1)
        ret_all = np.stack(rets, axis=-1)
        lam = self.lam.value
        adv = (adv_all[..., 0] - (adv_all[..., 1:] * lam).sum(-1)) / (1.0 + lam.sum())

        flat = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32).reshape(-1, *x.shape[2:]))  # noqa: E731
        o_f, a_f, lp_f, adv_f, ret_f = (
            flat(obs.numpy()),
            flat(batch["acts"]),
            flat(batch["logp"]),
            flat(adv),
            flat(ret_all),
        )
        n_total = o_f.shape[0]
        stats: dict[str, list[float]] = {"pi_loss": [], "v_loss": [], "entropy": [], "kl": [], "clipfrac": []}
        stop = False
        for _ in range(cfg.epochs):
            perm = torch.randperm(n_total)
            for start in range(0, n_total, cfg.minibatch):
                idx = perm[start : start + cfg.minibatch]
                d = self.actor.dist(o_f[idx])
                new_lp = d.log_prob(a_f[idx]).sum(-1)
                ratio = (new_lp - lp_f[idx]).exp()
                a = adv_f[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pi_loss = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                ent = d.entropy().sum(-1).mean()
                v_loss = ((self.critic(o_f[idx]) - ret_f[idx]) ** 2).mean()
                loss = pi_loss - cfg.entropy_coef * ent + cfg.value_coef * v_loss
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*self.actor.parameters(), *self.critic.parameters()], cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (new_lp - lp_f[idx])).mean().item()
                stats["pi_loss"].append(pi_loss.item())
                stats["v_loss"].append(v_loss.item())
                stats["entropy"].append(ent.item())
                stats["kl"].append(kl)
                stats["clipfrac"].append(((ratio - 1).abs() > cfg.clip).float().mean().item())
                if kl > 1.5 * cfg.target_kl:
                    stop = True
                    break
            if stop:
                break
        return {k: float(np.mean(v)) for k, v in stats.items()}

    def validate(self) -> dict[str, float]:
        m = rollout(self.policy(), self.env_cfg, self.val_scen)
        return {
            "val_profit": float(m.profit.mean()),
            "val_c1": float(m.c1_service.mean()),
            "val_c2": float(m.c2_smooth.mean()),
            "val_feasible": float(m.feasible.mean()),
        }

    def train(self, resume: bool = True) -> int:
        """Train until done or preempted. Returns 0 when finished, REQUEUE_EXIT_CODE when preempted."""
        ckpt_path = self.out_dir / "checkpoint.pt"
        if resume and (state := load_checkpoint(ckpt_path)) is not None:
            self.load_state_dict(state)
            print(f"resumed from iteration {self.iteration}", flush=True)
        write_json(
            {"algo": "ppo_lagrangian", "seed": self.seed, "ppo": asdict(self.cfg), "env": self.env_cfg.to_dict()},
            self.out_dir / "config_resolved.json",
        )
        logger = CSVLogger(self.out_dir / "train_log.csv")
        flag = PreemptionFlag()
        for g in self.opt.param_groups:
            g["initial_lr"] = self.cfg.lr
        while self.iteration < self.n_iters:
            t0 = time.time()
            frac = 1.0 - self.iteration / self.n_iters
            for g in self.opt.param_groups:
                g["lr"] = self.cfg.lr * frac
            batch = self.collect()
            j_hat = batch["cost"].mean(axis=(0, 1))
            info = self.update(batch)
            lam = self.lam.update(j_hat)
            self.iteration += 1
            row: dict[str, Any] = {
                "iteration": self.iteration,
                "env_steps": self.iteration * self.steps_per_iter,
                "profit": float(batch["rew"].sum(axis=0).mean()),
                "fill_rate": float(batch["fill"].mean()),
                "J_c1": float(j_hat[0]),
                "J_c2": float(j_hat[1]),
                "lambda_1": float(lam[0]),
                "lambda_2": float(lam[1]),
                **info,
                "seconds": time.time() - t0,
            }
            if self.iteration % self.cfg.eval_every == 0 or self.iteration == self.n_iters:
                val = self.validate()
                row.update(val)
                # Keep the best validation policy among those that meet both constraints on validation scenarios.
                score = selection_score(val, self.env_cfg.max_order_change)
                if score > self.best_val or not (self.out_dir / "policy_best.pt").exists():
                    self.best_val = max(self.best_val, score)
                    save_checkpoint(
                        {
                            "actor": self.actor.state_dict(),
                            "norm": self.norm.state_dict(),
                            "iteration": self.iteration,
                            **val,
                        },
                        self.out_dir / "policy_best.pt",
                    )
            logger.log(row)
            if self.iteration % 10 == 0:
                print(
                    " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True
                )
            if self.iteration % self.cfg.ckpt_every == 0 or flag.triggered:
                save_checkpoint(self.state_dict(), ckpt_path)
            if flag.triggered:
                print("preemption signal received, checkpoint saved", flush=True)
                return REQUEUE_EXIT_CODE
        save_checkpoint(self.state_dict(), ckpt_path)
        save_checkpoint(
            {"actor": self.actor.state_dict(), "norm": self.norm.state_dict(), "iteration": self.iteration},
            self.out_dir / "policy_last.pt",
        )
        (self.out_dir / "DONE").touch()
        return 0


def load_ppo_policy(path: Path, env_cfg: EnvConfig, hidden: int) -> TorchPolicy:
    state = load_checkpoint(path)
    if state is None:
        raise FileNotFoundError(path)
    actor = GaussianActor(env_cfg.obs_dim, env_cfg.action_dim, hidden, 0.0)
    actor.load_state_dict(state["actor"])
    norm = RunningNormalizer(env_cfg.obs_dim)
    norm.load_state_dict(state["norm"])
    norm.frozen = True
    return TorchPolicy("ppo_lagrangian", actor.deterministic, norm)
