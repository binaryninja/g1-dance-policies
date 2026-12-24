"""Train a Unitree G1-29 standing backflip policy with mjlab on CUDA.

Usage:
    source rl/train/env.sh
    $PY rl/flip/train_flip.py rl/flip/motion.npz rl/flip/runs/backflip_v1 --iters 2000
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import asdict
from pathlib import Path
import sys

os.environ["WANDB_MODE"] = "disabled"

FLIP_DIR = Path(__file__).resolve().parent
TRAIN_DIR = FLIP_DIR.parent / "train"
for d in (str(FLIP_DIR), str(TRAIN_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from flip_task import agent_cfg, flip_env_cfg


def checkpoints(run: Path):
    found = [(int(re.fullmatch(r"model_(\d+)\.pt", p.name)[1]), p) for p in run.glob("model_*.pt")]
    return sorted(found)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("motion")
    a.add_argument("run", type=Path)
    a.add_argument("--iters", type=int, default=2000)
    a.add_argument("--num-envs", type=int, default=4096)
    a.add_argument("--dt", type=float, default=0.005)
    a.add_argument("--rand", type=float, default=0.5)
    a.add_argument("--ankle-damping", type=float, default=0.75)
    a.add_argument("--help-iters", type=int, default=0)
    a.add_argument("--impact-weight", type=float, default=0.25)
    a.add_argument("--impact-limit", type=float, default=5.0)
    a.add_argument("--touchdown-weight", type=float, default=0.0)
    a.add_argument("--fall-penalty", type=float, default=0.0, help="points lost once per early fall (non-timeout)")
    a.add_argument("--real", action="store_true", help="real-robot sensors only (no lin_vel/room_pos, 10-step history + gravity)")
    a.add_argument("--self-col-weight", type=float, default=-1.5)
    a.add_argument("--self-col-thresh", type=float, default=15.0)
    a.add_argument("--max-delay", type=int, default=2)
    a.add_argument("--joint-weight", type=float, default=1.5)
    a.add_argument("--wrist-weight", type=float, default=0.4)
    a.add_argument("--rest-weight", type=float, default=3.0)
    a.add_argument("--root-weight", type=float, default=1.0)
    a.add_argument("--feet-std", type=float, default=0.14)
    a.add_argument("--friction-lo", type=float, default=0.5)
    a.add_argument("--start-share", type=float, default=0.20)
    a.add_argument("--uniform-share", type=float, default=0.30)
    a.add_argument("--focus-share", type=float, default=0.25)
    a.add_argument("--action-rate", type=float, default=-0.025)
    a.add_argument("--anchor-pos", type=float, default=0.45)
    a.add_argument("--anchor-ori", type=float, default=1.15)
    a.add_argument("--ee-pos", type=float, default=0.80)
    a.add_argument("--push", action="store_true")
    a.add_argument("--init", type=Path)
    a.add_argument("--init-std", type=float, default=0.0)
    a.add_argument("--critic-warmup", type=int, default=0, help="freeze actor for first N iters when --init is used")
    a.add_argument("--lr", type=float, default=0.0, help="override PPO learning rate (0 keeps default)")
    a.add_argument("--kl", type=float, default=0.0, help="override PPO desired_kl (0 keeps default)")
    a.add_argument("--entropy-coef", type=float, default=-1.0, help="override PPO entropy_coef (<0 keeps default)")
    a.add_argument("--save-interval", type=int, default=200)
    a.add_argument("--seed", type=int, default=42)
    a = a.parse_args()

    configure_torch_backends()
    cfg = flip_env_cfg(
        a.motion,
        num_envs=a.num_envs,
        play=False,
        state_estimation=not a.real,
        real=a.real,
        rand=a.rand,
        ankle_damping=a.ankle_damping,
        start_share=a.start_share,
        uniform_share=a.uniform_share,
        focus_share=a.focus_share,
        help_iters=a.help_iters,
        impact_weight=a.impact_weight,
        impact_limit_bw=a.impact_limit,
        touchdown_weight=a.touchdown_weight,
        fall_penalty=a.fall_penalty,
        self_col_weight=a.self_col_weight,
        self_col_thresh=a.self_col_thresh,
        max_delay_steps=a.max_delay,
        joint_weight=a.joint_weight,
        wrist_weight=a.wrist_weight,
        rest_weight=a.rest_weight,
        root_weight=a.root_weight,
        feet_std=a.feet_std,
        action_rate_weight=a.action_rate,
        anchor_pos_thresh=a.anchor_pos,
        anchor_ori_thresh=a.anchor_ori,
        ee_pos_thresh=a.ee_pos,
        friction_lo=a.friction_lo,
        push_enabled=a.push,
    )
    cfg.seed = a.seed
    cfg.sim.mujoco.timestep = a.dt
    cfg.decimation = round(0.02 / a.dt)

    agent = agent_cfg(a.run.name, a.iters)
    agent.seed = a.seed
    agent.save_interval = a.save_interval
    if a.lr > 0:
        agent.algorithm.learning_rate = a.lr
    if a.kl > 0:
        agent.algorithm.desired_kl = a.kl
    if a.entropy_coef >= 0:
        agent.algorithm.entropy_coef = a.entropy_coef

    a.run.mkdir(parents=True, exist_ok=True)
    have = checkpoints(a.run)
    if have and have[-1][0] >= a.iters - 1:
        print("already trained to", have[-1][0])
        return

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=8.0)
    dump_yaml(a.run / "params/env.yaml", asdict(cfg))
    dump_yaml(a.run / "params/agent.yaml", asdict(agent))
    runner = MjlabOnPolicyRunner(env, asdict(agent), str(a.run), "cuda:0")
    start = 0
    if have:
        start, path = have[-1]
        print("resuming from", path, flush=True)
        runner.load(str(path))
    elif a.init:
        print("initialising from", a.init, flush=True)
        runner.load(str(a.init))
        runner.current_learning_iteration = 0
        env.unwrapped.common_step_counter = 0
        if a.init_std:
            q = [p for n, p in runner.alg.actor.named_parameters() if "std" in n]
            assert len(q) == 1
            q[0].data.fill_(a.init_std)
            print("exploration noise set to", a.init_std, flush=True)
        if a.critic_warmup > 0:
            print(f"Critic warmup for {a.critic_warmup} iterations (actor frozen)...", flush=True)
            for p in runner.alg.actor.parameters():
                p.requires_grad_(False)
            runner.learn(num_learning_iterations=a.critic_warmup, init_at_random_ep_len=True)
            for p in runner.alg.actor.parameters():
                p.requires_grad_(True)
            # Reset adaptive LR & Adam state (kl=0 during warmup inflated lr to 1e-2!)
            init_lr = a.lr if a.lr > 0 else 3e-4
            runner.alg.learning_rate = init_lr
            runner.alg.optimizer.state.clear()
            for pg in runner.alg.optimizer.param_groups:
                pg["lr"] = init_lr
            start = a.critic_warmup
            print(f"Critic warmup complete; unfroze actor with clean lr={init_lr}!", flush=True)
    runner.learn(num_learning_iterations=max(0, a.iters - start), init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
