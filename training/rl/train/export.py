"""Export a checkpoint for use outside mjlab.  export.py RUN_DIR [--checkpoint model_N.pt] [--mjlab-rollout]

Writes RUN_DIR/export/policy.onnx (raw observation -> action; normalization is inside) and
policy.json (observation layout, action offset/scale, gains, limits, joint order, rates).
--mjlab-rollout also plays the whole motion once in mjlab's own physics and saves qpos/qvel for the
sim-to-sim comparison.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from shuffle_task import DAMPING, JOINTS, PREVIEW, agent_cfg, env_cfg
from train import checkpoints

DESCRIBE = {
    "command": "reference joint_pos (rad) then joint_vel (rad/s) at the END of this control step",
    "motion_anchor_pos_b": "reference torso position in the robot torso frame (NOT measurable on a G1)",
    "motion_anchor_ori_b": "first two columns, row by row, of R(robot torso)^T R(reference torso)",
    "base_lin_vel": "pelvis linear velocity, body frame (NOT measurable on a G1)",
    "base_ang_vel": "pelvis gyro, body frame",
    "joint_pos": "encoder position minus default_joint_pos",
    "joint_vel": "encoder velocity",
    "preview": "reference only, at preview_frames after the commanded frame: 29 joints, pelvis height, pelvis xy velocity in the reference torso heading frame, both ankle heights",
    "actions": "previous raw policy output (zeros at the start)",
}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("run", type=Path)
    a.add_argument("--motion", type=Path)
    a.add_argument("--checkpoint")
    a.add_argument("--state-estimation", action="store_true")
    a.add_argument("--preview", action="store_true")
    a.add_argument("--ankle-damping", type=float, default=DAMPING, help="the value used in training")
    a.add_argument("--stock", action="store_true")
    a.add_argument("--mjlab-rollout", action="store_true")
    a.add_argument("--device", default="cpu")
    a = a.parse_args()
    path = a.run / a.checkpoint if a.checkpoint else checkpoints(a.run)[-1][1]
    motion = str(a.motion or a.run / "motion.npz")
    cfg = env_cfg(motion, 1, True, a.state_estimation, not a.stock, preview=a.preview, ankle_damping=a.ankle_damping)
    cfg.terminations = {}
    raw = ManagerBasedRlEnv(cfg=cfg, device=a.device)
    env = RslRlVecEnvWrapper(raw)
    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg("export", 1)), None, a.device)
    runner.load(str(path), map_location=a.device)
    out = a.run / "export"
    out.mkdir(exist_ok=True)
    runner.export_policy_to_onnx(str(out))
    policy = runner.get_inference_policy(device=a.device)

    robot = raw.scene["robot"]
    assert list(robot.joint_names) == JOINTS
    om = raw.observation_manager
    layout, at = [], 0
    for name, dim in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
        n = int(np.prod(dim))
        layout.append(dict(name=name, start=at, size=n, meaning=DESCRIBE[name]))
        at += n
    act = raw.action_manager.get_term("joint_pos")
    m = raw.sim.mj_model
    kp, kd, effort = np.empty(29), np.empty(29), np.empty(29)
    for i in range(m.nu):
        j = m.actuator_trnid[i, 0] - 1
        kp[j], kd[j] = m.actuator_gainprm[i, 0], -m.actuator_biasprm[i, 2]
        effort[j] = m.actuator_forcerange[i, 1]
    vec = lambda x: np.broadcast_to(np.asarray(torch.as_tensor(x).cpu(), float).reshape(-1), 29).tolist()  # noqa: E731
    order = [JOINTS.index(n) for n in act.target_names]
    assert order == list(range(29)), "actions are not in joint order"
    meta = dict(
        checkpoint=str(path.name),
        task="shuffle_task.env_cfg",
        state_estimation=a.state_estimation,
        observation_size=at,
        observation=layout,
        normalization="inside policy.onnx",
        joint_names=JOINTS,
        default_joint_pos=vec(robot.data.default_joint_pos[0]),
        action_offset=vec(act._offset[0] if torch.is_tensor(act._offset) else act._offset),
        action_scale=vec(act._scale[0] if torch.is_tensor(act._scale) else act._scale),
        kp=kp.tolist(),
        kd=kd.tolist(),
        effort_limit=effort.tolist(),
        control_law="tau = clip(kp*(offset + scale*action - q) - kd*dq, +-effort_limit), at the physics rate",
        policy_hz=50,
        preview_frames=list(PREVIEW),
        anchor_body="torso_link",
        reference_velocity="central difference of the 50 Hz reference (numpy.gradient)",
    )
    (out / "policy.json").write_text(json.dumps(meta, indent=1))

    # The ONNX must agree with the network in torch on real observations.
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out / "policy.onnx"), providers=["CPUExecutionProvider"])
    obs, _ = env.reset()
    frames = raw.command_manager.get_term("motion").motion.time_step_total - 1
    qpos, qvel, observations, actions, worst = [], [], [], [], 0.0
    steps = frames - 1 if a.mjlab_rollout else 5
    with torch.inference_mode():
        for _ in range(steps):
            u = policy(obs)
            x = obs["actor"].cpu().numpy().astype(np.float32)
            worst = max(worst, abs(sess.run(None, {sess.get_inputs()[0].name: x})[0] - u.cpu().numpy()).max())
            qpos.append(raw.sim.data.qpos[0].cpu().numpy().copy())
            qvel.append(raw.sim.data.qvel[0].cpu().numpy().copy())
            observations.append(x[0]), actions.append(u[0].cpu().numpy())
            obs = env.step(u)[0]
    print("ONNX against torch, max difference", worst)
    assert worst < 1e-4
    if a.mjlab_rollout:
        origin = raw.scene.env_origins[0].cpu().numpy()
        qpos = np.array(qpos, float)
        qpos[:, :3] -= origin
        np.savez(out / "mjlab_rollout.npz", qpos=qpos, qvel=qvel, obs=observations, action=actions)
    print("exported", path, "->", out)


if __name__ == "__main__":
    main()
