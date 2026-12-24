"""Run an exported policy in the common evaluation plant on the CPU. Needs no mjlab.

  source env.sh; python rl/train/policy_runner.py EXPORT_DIR REFERENCE.npz OUT.npz

`Policy.torque(qpos, qvel)` is called every physics step (1 kHz) and returns 29 motor torques. The
network runs every 20 ms. It reads only joints, pelvis gyro and torso orientation, unless the export
says state_estimation.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

BODIES = ("pelvis left_hip_roll_link left_knee_link left_ankle_roll_link right_hip_roll_link "
          "right_knee_link right_ankle_roll_link torso_link left_shoulder_roll_link left_elbow_link "
          "left_wrist_yaw_link right_shoulder_roll_link right_elbow_link right_wrist_yaw_link").split()


def poses(model, qpos, names):
    """World positions and rotation matrices of bodies for a (T, 36) motion."""
    d = mj.MjData(model)
    ids = [model.body(n).id for n in names]
    p, r = np.empty((len(qpos), len(ids), 3)), np.empty((len(qpos), len(ids), 3, 3))
    for i, q in enumerate(qpos):
        d.qpos[:] = q
        mj.mj_kinematics(model, d)
        p[i], r[i] = d.xpos[ids], d.xmat[ids].reshape(-1, 3, 3)
    return p, r


class Policy:
    def __init__(self, export, reference, model):
        """model: any MjModel of the G1 (used for torso kinematics only)."""
        export = Path(export)
        self.meta = c = json.loads((export / "policy.json").read_text())
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(export / "policy.onnx"), opt, providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name
        names = [str(n).removesuffix("_joint") + "_joint" for n in reference["joint_names"]]
        if names != c["joint_names"] or float(reference["fps"]) != c["policy_hz"]:
            raise ValueError("reference joint order or rate differs from the policy's")
        for k in ("kp", "kd", "action_offset", "action_scale", "default_joint_pos", "effort_limit"):
            setattr(self, k, np.array(c[k]))
        self.q = np.asarray(reference["qpos"], float)
        self.dq = np.gradient(self.q[:, 7:], 1 / c["policy_hz"], axis=0)
        p, r = poses(model, self.q, [c["anchor_body"]])
        self.anchor_p, self.anchor_r = p[:, 0], r[:, 0]
        if any(t["name"] == "preview" for t in c["observation"]):
            fp, _ = poses(model, self.q, ["pelvis", "left_ankle_roll_link", "right_ankle_roll_link"])
            v = np.gradient(self.q[:, :3], 1 / c["policy_hz"], axis=0)
            yaw = np.arctan2(self.anchor_r[:, 1, 0], self.anchor_r[:, 0, 0])
            cs, sn = np.cos(yaw), np.sin(yaw)
            self.ahead = np.c_[self.q[:, 7:], fp[:, 0, 2], cs * v[:, 0] + sn * v[:, 1], cs * v[:, 1] - sn * v[:, 0], fp[:, 1:, 2]]
        self.model, self.data = model, mj.MjData(model)
        self.anchor = model.body(c["anchor_body"]).id
        self.decimation = round(1 / c["policy_hz"] / model.opt.timestep)
        self.reset()

    def reset(self):
        self.tick = 0
        self.last = np.zeros(29)
        self.target = self.q[0, 7:].copy()

    def observe(self, qpos, qvel, step):
        d = self.data
        d.qpos[:] = qpos
        mj.mj_kinematics(self.model, d)
        R = d.xmat[self.anchor].reshape(3, 3)
        k = min(step + 1, len(self.q) - 1)  # mjlab commands the state wanted after this step
        parts = {
            "command": np.r_[self.q[k, 7:], self.dq[k]],
            "motion_anchor_pos_b": R.T @ (self.anchor_p[k] - d.xpos[self.anchor]),
            "motion_anchor_ori_b": (R.T @ self.anchor_r[k])[:, :2].ravel(),
            "base_ang_vel": qvel[3:6],
            "joint_pos": qpos[7:] - self.default_joint_pos,
            "joint_vel": qvel[6:],
            "actions": self.last,
        }
        if self.meta["state_estimation"]:
            r = np.empty(9)
            mj.mju_quat2Mat(r, np.asarray(qpos[3:7], float))
            r = r.reshape(3, 3)
            at = np.array([0.04525, 0.0, -0.08339])  # velocimeter site
            parts["base_lin_vel"] = r.T @ qvel[:3] + np.cross(qvel[3:6], at)
        if hasattr(self, "ahead"):
            parts["preview"] = np.concatenate([self.ahead[min(k + j, len(self.q) - 1)] for j in self.meta["preview_frames"]])
        x = np.concatenate([parts[t["name"]] for t in self.meta["observation"]])
        assert len(x) == self.meta["observation_size"]
        return x

    def torque(self, qpos, qvel):
        if self.tick % self.decimation == 0:
            x = self.observe(qpos, qvel, self.tick // self.decimation).astype(np.float32)
            self.last = self.net.run(None, {self.input: x[None]})[0][0].astype(float)
            self.target = self.action_offset + self.action_scale * self.last
        self.tick += 1
        u = self.kp * (self.target - qpos[7:]) - self.kd * qvel[6:]
        return np.clip(u, -self.effort_limit, self.effort_limit)


NOMINAL = dict(delay_ms=2, lag_ms=3.0)  # Drive() in dance/physics/rollout.py


def rollout(export, reference, env=None, delay_ms=2, lag_ms=3.0, motor_model=True):
    """Common plant v2, same loop as rl/evaluate/stress.py. Returns (50 Hz rollout, 1 kHz dense log).

    From rest at reference frame 0. Command delay, first-order lag, torque-speed curve and the shared
    ankle/waist budgets act on every motor. The policy reads the exact simulated state.
    """
    from dance.physics.plant import Environment, Plant
    from dance.physics.rollout import Drive, bounded

    plant = Plant(env or Environment(use_rotor_model=True))
    m, d = plant.model, plant.data
    drive = Drive(envelope=motor_model, paired=motor_model)
    pi = Policy(export, reference, plant.model)
    T, sub, h = len(pi.q), pi.decimation, m.opt.timestep
    plant.initialize(pi.q[0])
    alpha = 1.0 - np.exp(-h / (lag_ms / 1000)) if lag_ms else 1.0
    pending, motor = [np.zeros(29)] * round(delay_ms / 1000 / h), np.zeros(29)
    n = (T - 1) * sub + 1
    out = dict(qpos=np.empty((T, 36)), qvel=np.empty((T, 35)), tau=np.empty((T, 29)), foot_force=np.zeros((T, 2)))
    dense = dict(qpos=np.empty((n + 1, 36)), qvel=np.empty((n + 1, 35)), torque=np.empty((n, 29)), foot_force=np.zeros((n, 2)))
    dense["qpos"][0], dense["qvel"][0] = d.qpos, d.qvel
    fall, wrench, limited = np.nan, np.empty(6), np.zeros(n, bool)
    for i in range(n):
        pending.append(pi.torque(d.qpos, d.qvel))
        want = pending.pop(0)
        motor = motor + alpha * (bounded(want, d.qvel[6:], plant.limit, drive) - motor)
        u = bounded(motor, d.qvel[6:], plant.limit, drive)
        limited[i] = abs(bounded(want, d.qvel[6:], plant.limit, drive) - want).max() > 1e-6
        if i % sub == 0:
            out["qpos"][i // sub], out["qvel"][i // sub], out["tau"][i // sub] = d.qpos, d.qvel, u
        plant.step(u)
        dense["qpos"][i + 1], dense["qvel"][i + 1], dense["torque"][i] = d.qpos, d.qvel, u
        for c in range(d.ncon):
            g = d.contact[c].geom
            if plant.floor in g:
                k = plant.foot_map[g[0] if g[1] == plant.floor else g[1]]
                if k != -1:
                    mj.mj_contactForce(m, d, c, wrench)
                    dense["foot_force"][i, k // 4 if k >= 0 else -2 - k] += wrench[0]
        if i % sub == 0:
            out["foot_force"][i // sub] = dense["foot_force"][i]
        if np.isnan(fall) and (d.qpos[2] < 0.46 or d.xmat[plant.base, 8] < 0.5):
            fall = d.time
        if any(w.number for w in d.warning):
            raise RuntimeError("MuJoCo warning during rollout")
    keep = {k: reference[k] for k in ("dance_start", "dance_end", "beats")}
    out.update(
        fps=50.0, time=np.arange(T) / 50.0, ref_qpos=pi.q, **keep, fell=not np.isnan(fall), fall_time=fall,
        joint_names=np.array(pi.meta["joint_names"]), delay_ms=delay_ms, lag_ms=lag_ms, rotor_inertia=plant.env.use_rotor_model,
        motor_model="limits, torque-speed curve, shared ankle/waist budgets" if motor_model else "limits only",
        state_read="exact simulated state: " + ", ".join(t["name"] for t in pi.meta["observation"]),
        motor_limited_fraction=limited.mean(),
    )
    dense["time"] = np.arange(n + 1) * h
    return out, dense


def buzz(dense):
    """RMS joint speed above 8 Hz during the whole take, rad/s, per joint."""
    from scipy.signal import butter, sosfiltfilt

    v = dense["qvel"][:, 6:]
    return np.sqrt(((v - sosfiltfilt(butter(4, 8, fs=1000, output="sos"), v, axis=0)) ** 2).mean(0))


def score(model, qpos, ref):
    """Tracking errors of a 50 Hz trajectory; both simulators are scored by this one function."""
    n = min(len(qpos), len(ref))
    (p, r), (pr, rr) = poses(model, qpos[:n], BODIES), poses(model, ref[:n], BODIES)
    t = BODIES.index("torso_link")
    feet = [BODIES.index(f"{s}_ankle_roll_link") for s in ("left", "right")]
    D = r[:, t] @ rr[:, t].transpose(0, 2, 1)
    yaw = np.arctan2(D[:, 1, 0] - D[:, 0, 1], D[:, 0, 0] + D[:, 1, 1])
    c, s = np.cos(yaw), np.sin(yaw)
    x = pr - pr[:, t : t + 1]
    local = np.stack([c[:, None] * x[..., 0] - s[:, None] * x[..., 1], s[:, None] * x[..., 0] + c[:, None] * x[..., 1], x[..., 2]], -1)
    base = p[:, t].copy()
    base[:, 2] = pr[:, t, 2]
    e = np.linalg.norm(base[:, None] + local - p, axis=-1)
    g = np.linalg.norm(p - pr, axis=-1)
    drift = np.linalg.norm((p - pr)[:, 0, :2], axis=-1)
    return {
        "local_body_cm": 100 * e.mean(), "local_feet_cm": 100 * e[:, feet].mean(),
        "local_feet_max_cm": 100 * e[:, feet].max(), "global_body_cm": 100 * g.mean(),
        "pelvis_drift_max_cm": 100 * drift.max(), "pelvis_drift_end_cm": 100 * drift[-1],
        "yaw_error_max_deg": np.rad2deg(abs(yaw).max()),
        "joint_rms_rad": np.sqrt(((qpos[:n, 7:] - ref[:n, 7:]) ** 2).mean()),
    }


def main():
    from dance.physics.plant import Environment, nominal

    a = argparse.ArgumentParser()
    a.add_argument("export", type=Path)
    a.add_argument("reference")
    a.add_argument("output", type=Path)
    a.add_argument("--sweep", action="store_true", help="also try other plants, starts and delays")
    a = a.parse_args()
    ref = dict(np.load(a.reference, allow_pickle=True))
    model = nominal().model
    show = lambda k, s, extra="": print(f"{k:24s}" + " ".join(f"{n}={v:.2f}" for n, v in s.items()) + " " + extra)  # noqa: E731
    inside = a.export / "mjlab_rollout.npz"
    result = {}
    if inside.exists():
        # Same state, same observation: catches any difference in layout, frames or timing.
        z, pi = np.load(inside), Policy(a.export, ref, model)
        gap = np.zeros(pi.meta["observation_size"])
        for i in range(len(z["qpos"])):
            gap = np.maximum(gap, abs(pi.observe(z["qpos"][i], z["qvel"][i], i) - z["obs"][i]))
            pi.last = z["action"][i].astype(float)
        print("observation difference to mjlab:", ", ".join(f"{t['name']} {gap[t['start']:t['start'] + t['size']].max():.1e}" for t in pi.meta["observation"]))
        result["mjlab"] = score(model, np.load(inside)["qpos"], ref["qpos"])
        show("mjlab", result["mjlab"])
    runs = {"plant v2": {}}
    if a.sweep:
        def E(**k):
            return dict(env=Environment(use_rotor_model=True, **k))

        runs |= {
            "v2, ideal motors": dict(delay_ms=0, lag_ms=0, motor_model=False),
            "v2, armature 0.01": dict(env=Environment()),
            "delay 4 lag 5 ms": dict(delay_ms=4, lag_ms=5.0),
            "delay 6 lag 6 ms": dict(delay_ms=6, lag_ms=6.0),
            "friction 0.5": E(friction=0.5),
            "friction 1.0": E(friction=1.0),
            "motors 85%": E(motor_strength=0.85),
            "mass +4%": E(mass_factor=1.04),
            "torso COM +2 cm fwd": E(torso_forward=0.02),
            "torso COM +2 cm side": E(torso_side=0.02),
            "flat sole pads": E(pad_contact=True),
        }
    for name, kw in runs.items():
        z, dense = rollout(a.export, ref, **kw)
        s = score(model, z["qpos"], ref["qpos"])
        s |= {"buzz_rads": np.sqrt((buzz(dense) ** 2).mean()), "motor_limited": float(z["motor_limited_fraction"])}
        show(name, s, f"FELL at {z['fall_time']:.2f}s" if z["fell"] else "ok")
        result[name] = s | {"fell": bool(z["fell"]), "fall_time": float(z["fall_time"])}
        if name == "plant v2":
            worst = np.argsort(-buzz(dense))[:4]
            print("   most buzz:", ", ".join(f"{z['joint_names'][j]} {buzz(dense)[j]:.2f}" for j in worst))
            (a.output.parent / "dense").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.output, **z)
            np.savez_compressed(a.output.parent / "dense" / a.output.name, **dense)
    (a.export / "sim2sim.json").write_text(json.dumps(result, indent=1, default=float))
    print("wrote", a.output)


if __name__ == "__main__":
    main()
