"""Run one exported dance policy. Input: exact robot state. Output: 29 motor torques."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort


def poses(model, qpos, names):
    d = mj.MjData(model)
    ids = [model.body(n).id for n in names]
    p, r = np.empty((len(qpos), len(ids), 3)), np.empty((len(qpos), len(ids), 3, 3))
    for i, q in enumerate(qpos):
        d.qpos[:] = q
        mj.mj_kinematics(model, d)
        p[i], r[i] = d.xpos[ids], d.xmat[ids].reshape(-1, 3, 3)
    return p, r


class Policy:
    """folder holds policy.onnx, policy.json (observation layout, gains, limits) and reference.npz (the dance)."""

    def __init__(self, folder, model, late_ms=0):
        """late_ms: how long the network's targets take to reach the joint loop. The loop itself stays on time."""
        folder = Path(folder)
        self.meta = c = json.loads((folder / "policy.json").read_text())
        self.reference = dict(np.load(folder / "reference.npz"))
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(folder / "policy.onnx"), opt, providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name
        for k in ("kp", "kd", "action_offset", "action_scale", "default_joint_pos", "effort_limit"):
            setattr(self, k, np.array(c[k]))
        self.q = np.asarray(self.reference["qpos"], float)
        self.dq = np.gradient(self.q[:, 7:], 1 / c["policy_hz"], axis=0)
        p, r = poses(model, self.q, [c["anchor_body"]])
        self.anchor_p, self.anchor_r = p[:, 0], r[:, 0]
        fp, _ = poses(model, self.q, ["pelvis", "left_ankle_roll_link", "right_ankle_roll_link"])
        v = np.gradient(self.q[:, :3], 1 / c["policy_hz"], axis=0)
        yaw = np.arctan2(self.anchor_r[:, 1, 0], self.anchor_r[:, 0, 0])
        cs, sn = np.cos(yaw), np.sin(yaw)
        self.ahead = np.c_[self.q[:, 7:], fp[:, 0, 2], cs * v[:, 0] + sn * v[:, 1],
                           cs * v[:, 1] - sn * v[:, 0], fp[:, 1:, 2]]
        self.model, self.data = model, mj.MjData(model)
        self.anchor = model.body(c["anchor_body"]).id
        self.decimation = round(1 / c["policy_hz"] / model.opt.timestep)
        self.tick, self.last, self.late = 0, np.zeros(29), late_ms
        self.past, self.coming, self.target = {}, [], self.q[0, 7:].copy()

    def observe(self, qpos, qvel, step):
        d = self.data
        d.qpos[:] = qpos
        mj.mj_kinematics(self.model, d)
        R = d.xmat[self.anchor].reshape(3, 3)
        k = min(step + 1, len(self.q) - 1)  # the state wanted after this step
        r = np.empty(9)
        mj.mju_quat2Mat(r, np.asarray(qpos[3:7], float))
        parts = {
            "command": np.r_[self.q[k, 7:], self.dq[k]],
            "motion_anchor_pos_b": R.T @ (self.anchor_p[k] - d.xpos[self.anchor]),
            "motion_anchor_ori_b": (R.T @ self.anchor_r[k])[:, :2].ravel(),
            "base_lin_vel": r.reshape(3, 3).T @ qvel[:3] + np.cross(qvel[3:6], [0.04525, 0.0, -0.08339]),
            "base_ang_vel": qvel[3:6],
            "joint_pos": qpos[7:] - self.default_joint_pos,
            "joint_vel": qvel[6:],
            "actions": self.last,
            "preview": np.concatenate([self.ahead[min(k + j, len(self.q) - 1)] for j in self.meta["preview_frames"]]),
        }
        parts["gravity"] = -r.reshape(3, 3)[2]  # which way is down, seen from the pelvis
        for name, n in self.meta.get("history", {}).items():  # last n readings, oldest first
            h = self.past.get(name) or [parts[name]] * n
            self.past[name] = h = [*h[1:], parts[name].copy()]
            parts[name] = np.concatenate(h)
        return np.concatenate([parts[t["name"]] for t in self.meta["observation"]])

    def torque(self, qpos, qvel):
        """Call every physics step. The network itself runs at 50 Hz."""
        if self.tick % self.decimation == 0:
            x = self.observe(qpos, qvel, self.tick // self.decimation).astype(np.float32)
            self.last = self.net.run(None, {self.input: x[None]})[0][0].astype(float)
            self.coming.append((self.tick + self.late, self.action_offset + self.action_scale * self.last))
        while self.coming and self.coming[0][0] <= self.tick:
            self.target = self.coming.pop(0)[1]
        self.tick += 1
        return np.clip(self.kp * (self.target - qpos[7:]) - self.kd * qvel[6:], -self.effort_limit, self.effort_limit)
