"""Local-only replacement for mjlab.scripts.csv_to_npz: no network, no W&B, same npz schema.

  convert.py REFERENCE.(npz|csv) OUT.npz [--input-fps 50] [--robot plant|stock]

Kinematics come from the same mjlab scene the task trains in (CPU), so body order and frames are
those the tracking command indexes. Input: contract reference.npz, or its CSV (pelvis xyz, quat
XYZW, 29 hinges). Output is 50 fps; a 50 fps input is passed through without interpolation.
"""

import argparse
import numpy as np
import torch
import mujoco
from mjlab.scene import Scene
from mjlab.scripts.csv_to_npz import MotionLoader
from shuffle_task import JOINTS, env_cfg


class Loader(MotionLoader):
    def __init__(self, table, fps, out_fps):
        self.table = table
        super().__init__("", fps, out_fps, "cpu")

    def _load_motion(self):
        x = torch.as_tensor(self.table, dtype=torch.float32)
        self.motion_base_poss_input = x[:, :3]
        self.motion_base_rots_input = x[:, [6, 3, 4, 5]]
        self.motion_dof_poss_input = x[:, 7:]
        self.input_frames = len(x)
        self.duration = (self.input_frames - 1) * self.input_dt

    def _interpolate_motion(self):
        if self.input_fps != self.output_fps:
            return super()._interpolate_motion()
        # Stock drops the last frame and blends by float phase; keep every frame exactly.
        self.motion_base_poss = self.motion_base_poss_input
        self.motion_base_rots = self.motion_base_rots_input
        self.motion_dof_poss = self.motion_dof_poss_input
        self.output_frames = self.input_frames


def read(path, input_fps):
    if path.endswith(".csv"):
        return np.loadtxt(path, delimiter=","), input_fps
    d = np.load(path, allow_pickle=True)
    names = [str(n).removesuffix("_joint") + "_joint" for n in d["joint_names"]]
    if names != JOINTS:
        raise ValueError(f"unexpected joint order: {names}")
    q = d["qpos"]
    return np.c_[q[:, :3], q[:, [4, 5, 6, 3]], q[:, 7:]], float(d["fps"])


def convert(table, fps, robot="plant", out_fps=50.0):
    if table.shape[1] != 36 or not np.isfinite(table).all():
        raise ValueError("expected finite (T, 36)")
    mo = Loader(table, fps, out_fps)
    model = Scene(env_cfg("", plant_robot=robot == "plant").scene, device="cpu").compile()
    data = mujoco.MjData(model)
    prefix = "robot/"
    assert model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE and model.nq == 36
    order = [model.joint(j).name.removeprefix(prefix) for j in range(1, 30)]
    if order != JOINTS:
        raise ValueError("mjlab joint order differs from the contract")
    # The entity's bodies: everything below the free joint, in model order.
    bodies = [b for b in range(1, model.nbody) if model.body_rootid[b] == model.jnt_bodyid[0]]
    n = mo.output_frames
    out = {k: np.empty((n, 29), np.float32) for k in ("joint_pos", "joint_vel")}
    out |= {
        f"body_{k}_w": np.empty((n, len(bodies), s), np.float32)
        for k, s in (("pos", 3), ("quat", 4), ("lin_vel", 3), ("ang_vel", 3))
    }
    vel = np.empty(6)
    for i in range(n):
        R = np.empty(9)
        quat = mo.motion_base_rots[i].numpy().astype(float)
        quat /= np.linalg.norm(quat)
        mujoco.mju_quat2Mat(R, quat)
        data.qpos[:] = np.r_[mo.motion_base_poss[i].numpy(), quat, mo.motion_dof_poss[i].numpy()]
        data.qvel[:] = np.r_[
            mo.motion_base_lin_vels[i].numpy(),
            R.reshape(3, 3).T @ mo.motion_base_ang_vels[i].numpy(),
            mo.motion_dof_vels[i].numpy(),
        ]
        mujoco.mj_forward(model, data)
        out["joint_pos"][i], out["joint_vel"][i] = data.qpos[7:], data.qvel[6:]
        out["body_pos_w"][i], out["body_quat_w"][i] = data.xpos[bodies], data.xquat[bodies]
        for k, b in enumerate(bodies):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, b, vel, 0)
            out["body_ang_vel_w"][i, k], out["body_lin_vel_w"][i, k] = vel[:3], vel[3:]
    return dict(fps=[out_fps], **out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("reference")
    a.add_argument("output")
    a.add_argument("--input-fps", type=float, default=50.0)
    a.add_argument("--robot", choices=["plant", "stock"], default="plant")
    a = a.parse_args()
    r = convert(*read(a.reference, a.input_fps), a.robot)
    np.savez(a.output, **r)
    print(f"wrote {a.output}: {len(r['joint_pos'])} frames, {r['body_pos_w'].shape[1]} bodies")
