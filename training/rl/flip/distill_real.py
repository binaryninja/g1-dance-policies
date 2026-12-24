"""Fast GPU Teacher-Student DAgger distillation from a finished state-estimation backflip policy
(e.g. backflip_v4_soft/model_899.pt, 277 privileged inputs) into a real-sensor history backflip
policy (1165 real-sensor inputs: no base_lin_vel, no motion_anchor_pos_b, +gravity + 10-step history).

Because mjlab's critic observation already contains every privileged input the teacher needs,
teacher and student run simultaneously in one batched GPU mjlab environment with real sensor noise!

Usage:
    source rl/train/env.sh
    $PY rl/flip/distill_real.py \
        --teacher rl/flip/runs/backflip_v4_soft/model_899.pt \
        --teacher-json rl/flip/runs/backflip_v4_soft/export_model_899/policy.json \
        --student-init out/real_init.pt \
        --motion rl/flip/motion_v3.npz \
        --out out/taught/model_0.pt
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

os.environ["WANDB_MODE"] = "disabled"

FLIP_DIR = Path(__file__).resolve().parent
TRAIN_DIR = FLIP_DIR.parent / "train"
for d in (str(FLIP_DIR), str(TRAIN_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

import torch
import torch.nn.functional as F

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.utils.torch import configure_torch_backends

from flip_task import agent_cfg, flip_env_cfg


def build_teacher_forward(teacher_sd: dict, device: torch.device):
    """Pure-PyTorch deterministic teacher actor forward matching rsl_rl MLPModel."""
    mean = teacher_sd["obs_normalizer._mean"].to(device)
    std = teacher_sd["obs_normalizer._std"].to(device)
    W0, b0 = teacher_sd["mlp.0.weight"].to(device), teacher_sd["mlp.0.bias"].to(device)
    W2, b2 = teacher_sd["mlp.2.weight"].to(device), teacher_sd["mlp.2.bias"].to(device)
    W4, b4 = teacher_sd["mlp.4.weight"].to(device), teacher_sd["mlp.4.bias"].to(device)
    W6, b6 = teacher_sd["mlp.6.weight"].to(device), teacher_sd["mlp.6.bias"].to(device)

    @torch.no_grad()
    def fwd(x: torch.Tensor) -> torch.Tensor:
        xn = (x - mean) / (std + 1e-2)
        h = F.elu(F.linear(xn, W0, b0))
        h = F.elu(F.linear(h, W2, b2))
        h = F.elu(F.linear(h, W4, b4))
        return F.linear(h, W6, b6)

    return fwd


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--teacher", type=Path, required=True)
    a.add_argument("--teacher-json", type=Path, required=True)
    a.add_argument("--student-init", type=Path, required=True)
    a.add_argument("--motion", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--num-envs", type=int, default=512)
    a.add_argument("--rounds", type=int, default=14)
    a.add_argument("--steps-per-round", type=int, default=120)
    a.add_argument("--epochs", type=int, default=8)
    a.add_argument("--batch-size", type=int, default=4096)
    a.add_argument("--lr", type=float, default=6e-4)
    a.add_argument("--max-delay", type=int, default=3)
    a.add_argument("--rand", type=float, default=0.7)
    a = a.parse_args()

    t0 = time.perf_counter()
    configure_torch_backends()
    device = torch.device("cuda:0")

    cfg = flip_env_cfg(
        str(a.motion),
        num_envs=a.num_envs,
        play=False,
        real=True,
        rand=a.rand,
        max_delay_steps=a.max_delay,
        start_share=0.35,
        uniform_share=0.30,
        focus_share=0.25,
        anchor_pos_thresh=0.75,
        root_weight=0.4,
    )
    cfg.seed = 42
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw, clip_actions=None)

    # Build exact index map from obs["critic"] -> teacher's 277-dim actor observation!
    om = raw.observation_manager
    critic_slices = {}
    at = 0
    for name, dim in zip(om.active_terms["critic"], om.group_obs_term_dim["critic"]):
        sz = int(torch.tensor(dim).prod())
        critic_slices[name] = (at, at + sz)
        at += sz
    t_meta = json.loads(a.teacher_json.read_text())
    t_idx = []
    for term in t_meta["observation"]:
        s0, s1 = critic_slices[term["name"]]
        assert s1 - s0 == term["size"], f"Teacher term {term['name']} size mismatch"
        t_idx.extend(range(s0, s1))
    t_idx_t = torch.tensor(t_idx, dtype=torch.long, device=device)
    print(f"Mapped {len(t_idx)} teacher dims cleanly from {at}-dim critic obs.", flush=True)

    teacher_ck = torch.load(a.teacher, map_location="cpu", weights_only=False)
    teacher_fwd = build_teacher_forward(teacher_ck["actor_state_dict"], device)

    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg("distill_real", 1)), None, "cuda:0")
    runner.load(str(a.student_init), map_location="cuda:0")
    actor = runner.alg.actor
    actor.train()

    opt = torch.optim.AdamW(actor.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.rounds * a.epochs, eta_min=5e-5)

    # Replay buffer (rolling cap to stay fast and fresh)
    X_buf: list[torch.Tensor] = []
    Y_buf: list[torch.Tensor] = []
    max_chunks = 6

    obs, _ = env.reset()
    for rd in range(1, a.rounds + 1):
        # Beta schedule: pure teacher for rounds 1-3, rapid DAgger handover to 90% student by round 10+
        beta = max(0.05, 1.0 - max(0, rd - 2) * 0.14)
        xs, ys = [], []
        done_non_to = 0
        done_to = 0
        with torch.no_grad():
            actor.eval()
            for _ in range(a.steps_per_round):
                x_s = obs["actor"]
                x_t = obs["critic"][:, t_idx_t]
                y_t = teacher_fwd(x_t)
                # Update student's running obs normalizer on real noisy observations!
                actor.obs_normalizer.update(x_s)
                y_s = actor(obs, stochastic_output=False)
                xs.append(x_s.clone())
                ys.append(y_t.clone())
                use_t = (torch.rand(a.num_envs, 1, device=device) < beta)
                act = torch.where(use_t, y_t, y_s)
                obs, _, dones, extras = env.step(act)
                if dones.any():
                    to = extras.get("time_outs", torch.zeros_like(dones))
                    done_to += int((dones.bool() & to.bool()).sum())
                    done_non_to += int((dones.bool() & ~to.bool()).sum())

        X_rd = torch.cat(xs, dim=0)
        Y_rd = torch.cat(ys, dim=0)
        with torch.no_grad():
            actor.eval()
            xn = actor.obs_normalizer(X_rd)
            pre_mse = float(F.mse_loss(actor.mlp(xn), Y_rd).item())

        X_buf.append(X_rd)
        Y_buf.append(Y_rd)
        if len(X_buf) > max_chunks:
            X_buf.pop(0)
            Y_buf.pop(0)

        X_all = torch.cat(X_buf, dim=0)
        Y_all = torch.cat(Y_buf, dim=0)
        N = len(X_all)

        actor.train()
        last_loss = 0.0
        for _ in range(a.epochs):
            perm = torch.randperm(N, device=device)
            tot_l, nb = 0.0, 0
            for s0 in range(0, N, a.batch_size):
                idx = perm[s0 : s0 + a.batch_size]
                xn = actor.obs_normalizer(X_all[idx])
                pred = actor.mlp(xn)
                loss = F.mse_loss(pred, Y_all[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                opt.step()
                tot_l += float(loss.item())
                nb += 1
            last_loss = tot_l / max(1, nb)
            sched.step()

        print(
            f"DAgger round {rd:2d}/{a.rounds} (beta={beta:.2f}) | pre_MSE={pre_mse:.5f} post_MSE={last_loss:.5f} "
            f"| fails={done_non_to:4d} timeouts={done_to:4d} | buf={N:,} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    # Save into standard rsl_rl checkpoint format (keeping critic_state_dict!)
    out_ck = torch.load(a.student_init, map_location="cpu", weights_only=False)
    out_ck["actor_state_dict"] = {k: v.cpu() for k, v in actor.state_dict().items()}
    if "optimizer_state_dict" in out_ck:
        out_ck["optimizer_state_dict"]["state"] = {}
    out_ck["iter"] = 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, a.out)
    print(f"Saved distilled real-sensor checkpoint -> {a.out} in {time.perf_counter()-t0:.1f}s!", flush=True)
    env.close()


if __name__ == "__main__":
    main()
