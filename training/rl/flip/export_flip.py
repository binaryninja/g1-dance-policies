"""Export a trained flip checkpoint to ONNX + policy.json + optional mjlab_rollout.npz.

Usage:
    source rl/train/env.sh
    $PY rl/flip/export_flip.py rl/flip/runs/backflip_v1 --motion rl/flip/motion.npz --mjlab-rollout
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import torch

FLIP_DIR = Path(__file__).resolve().parent
TRAIN_DIR = FLIP_DIR.parent / "train"
for d in (str(FLIP_DIR), str(TRAIN_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner

from flip_task import FLIP_PREVIEW, HISTORY, HISTORY_TERMS, JOINTS, agent_cfg, flip_env_cfg
from train_flip import checkpoints


def main():
    a = argparse.ArgumentParser()
    a.add_argument("run", type=Path)
    a.add_argument("--motion", type=Path, required=True)
    a.add_argument("--checkpoint")
    a.add_argument("--real", action="store_true", help="export real-sensor history model")
    a.add_argument("--ankle-damping", type=float, default=0.75)
    a.add_argument("--mjlab-rollout", action="store_true")
    a.add_argument("--out", type=Path)
    a.add_argument("--device", default="cpu")
    a = a.parse_args()

    path = a.run / a.checkpoint if a.checkpoint else checkpoints(a.run)[-1][1]
    cfg = flip_env_cfg(
        str(a.motion),
        num_envs=1,
        play=True,
        state_estimation=not a.real,
        real=a.real,
        ankle_damping=a.ankle_damping,
    )
    cfg.terminations = {}
    raw = ManagerBasedRlEnv(cfg=cfg, device=a.device)
    env = RslRlVecEnvWrapper(raw)
    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg("export", 1)), None, a.device)
    runner.load(str(path), map_location=a.device)

    out = a.out or (a.run / "export")
    out.mkdir(parents=True, exist_ok=True)
    runner.export_policy_to_onnx(str(out))
    policy = runner.get_inference_policy(device=a.device)

    robot = raw.scene["robot"]
    assert list(robot.joint_names) == JOINTS
    om = raw.observation_manager
    layout, at = [], 0
    for name, dim in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
        n = int(np.prod(dim))
        layout.append(dict(name=name, start=at, size=n))
        at += n

    act = raw.action_manager.get_term("joint_pos")
    m = raw.sim.mj_model
    kp, kd, effort = np.empty(29), np.empty(29), np.empty(29)
    for i in range(m.nu):
        j = m.actuator_trnid[i, 0] - 1
        kp[j], kd[j] = m.actuator_gainprm[i, 0], -m.actuator_biasprm[i, 2]
        effort[j] = m.actuator_forcerange[i, 1]
    vec = lambda x: np.broadcast_to(np.asarray(torch.as_tensor(x).cpu(), float).reshape(-1), 29).tolist()

    meta = dict(
        checkpoint=str(path.name),
        task="flip_task.flip_env_cfg",
        state_estimation=not a.real,
        real=a.real,
        history={k: HISTORY for k in HISTORY_TERMS} if a.real else {},
        observation_size=at,
        observation=layout,
        joint_names=JOINTS,
        default_joint_pos=vec(robot.data.default_joint_pos[0]),
        action_offset=vec(act._offset[0] if torch.is_tensor(act._offset) else act._offset),
        action_scale=vec(act._scale[0] if torch.is_tensor(act._scale) else act._scale),
        kp=kp.tolist(),
        kd=kd.tolist(),
        effort_limit=effort.tolist(),
        policy_hz=50,
        flip_preview_frames=list(FLIP_PREVIEW),
        anchor_body="torso_link",
    )
    (out / "policy.json").write_text(json.dumps(meta, indent=1))

    sess = ort.InferenceSession(str(out / "policy.onnx"), providers=["CPUExecutionProvider"])
    obs, _ = env.reset()
    frames = raw.command_manager.get_term("motion").motion.time_step_total - 1
    qpos, qvel, observations, actions, worst = [], [], [], [], 0.0
    steps = frames - 1 if a.mjlab_rollout else 5
    with torch.inference_mode():
        for _ in range(steps):
            u = policy(obs)
            x = obs["actor"].cpu().numpy().astype(np.float32)
            worst = max(worst, float(abs(sess.run(None, {sess.get_inputs()[0].name: x})[0] - u.cpu().numpy()).max()))
            qpos.append(raw.sim.data.qpos[0].cpu().numpy().copy())
            qvel.append(raw.sim.data.qvel[0].cpu().numpy().copy())
            observations.append(x[0])
            actions.append(u[0].cpu().numpy())
            obs = env.step(u)[0]
    print(f"ONNX vs torch max diff: {worst:.2e}")
    assert worst < 1e-4
    if a.mjlab_rollout:
        origin = raw.scene.env_origins[0].cpu().numpy()
        qpos = np.array(qpos, float)
        qpos[:, :3] -= origin
        np.savez(out / "mjlab_rollout.npz", qpos=qpos, qvel=qvel, obs=observations, action=actions)
    print(f"Exported {path} -> {out}")


if __name__ == "__main__":
    main()
