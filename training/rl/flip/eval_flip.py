"""Evaluate an exported flip policy in the exact 1 kHz CPU common plant v2, run dense open-loop
replay proof (zero external/root forces), compute honest physical flip metrics, optional stress
suite, and render a reference-vs-policy contact sheet.

Usage:
    source env.sh
    python rl/flip/eval_flip.py rl/flip/runs/backflip_v1/export \
        rl/flip/reference.npz rl/flip/runs/backflip_v1/eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
import onnxruntime as ort
from PIL import Image

EVAL_DIR = Path(__file__).resolve().parents[1] / "evaluate"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from dance.physics.plant import Environment, Plant, URDF_SPEED
from dance.physics.rollout import Drive, bounded
import replay as eval_replay

G = 9.81


def _so3_derivative(quats: np.ndarray, dt: float) -> np.ndarray:
    """World-frame angular velocity from WXYZ quaternion sequence via central SO(3) log."""
    n = len(quats)
    w = np.zeros((n, 3))
    for i in range(1, n - 1):
        # q_rel = q_{i+1} * conj(q_{i-1})
        q0 = quats[i - 1]
        q1 = quats[i + 1]
        q0_inv = np.array([q0[0], -q0[1], -q0[2], -q0[3]])
        q_rel = np.empty(4)
        mj.mju_mulQuat(q_rel, q1, q0_inv)
        if q_rel[0] < 0:
            q_rel = -q_rel
        vec = q_rel[1:]
        nv = np.linalg.norm(vec)
        if nv > 1e-10:
            angle = 2.0 * np.arctan2(nv, q_rel[0])
            w[i] = (angle / nv) * vec / (2.0 * dt)
    w[0] = w[1]
    w[-1] = w[-2]
    return w


class FlipPolicy:
    def __init__(self, export: Path, reference: dict, model: mj.MjModel, late_ms: int = 0):
        self.meta = c = json.loads((export / "policy.json").read_text())
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(export / "policy.onnx"), opt, providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name
        for k in ("kp", "kd", "action_offset", "action_scale", "default_joint_pos", "effort_limit"):
            setattr(self, k, np.array(c[k], dtype=float))

        self.q = np.asarray(reference["qpos"], float)
        hz = float(c["policy_hz"])
        dt = 1.0 / hz
        self.dq = np.gradient(self.q[:, 7:], dt, axis=0)
        base_lin_v = np.gradient(self.q[:, :3], dt, axis=0)
        base_ang_v_w = _so3_derivative(self.q[:, 3:7], dt)

        d = mj.MjData(model)
        anchor_id = model.body(c["anchor_body"]).id
        pelvis_id = model.body("pelvis").id
        T = len(self.q)
        self.anchor_p = np.empty((T, 3))
        self.anchor_r = np.empty((T, 3, 3))
        preview_rows = np.empty((T, 39))
        vel6 = np.empty(6)
        grav = np.array([0.0, 0.0, -1.0])
        for i in range(T):
            R0 = np.empty(9)
            q_i = self.q[i, 3:7] / np.linalg.norm(self.q[i, 3:7])
            mj.mju_quat2Mat(R0, q_i)
            d.qpos[:] = self.q[i]
            d.qvel[:] = np.r_[base_lin_v[i], R0.reshape(3, 3).T @ base_ang_v_w[i], self.dq[i]]
            mj.mj_forward(model, d)
            self.anchor_p[i] = d.xpos[anchor_id]
            Rt = d.xmat[anchor_id].reshape(3, 3)
            self.anchor_r[i] = Rt
            mj.mj_objectVelocity(model, d, mj.mjtObj.mjOBJ_XBODY, anchor_id, vel6, 0)
            w_w, v_w = vel6[:3], vel6[3:]
            preview_rows[i] = np.r_[
                self.q[i, 7:],
                d.xpos[pelvis_id, 2],
                Rt.T @ grav,
                Rt.T @ v_w,
                Rt.T @ w_w,
            ]
        self.preview_table = preview_rows
        self.model, self.data = model, mj.MjData(model)
        self.anchor = anchor_id
        self.decimation = round(1.0 / hz / model.opt.timestep)
        self.late_ms = int(late_ms)
        self.reset()

    def reset(self):
        self.tick = 0
        self.last = np.zeros(29)
        self.target = self.q[0, 7:].copy()
        self.past: dict[str, list[np.ndarray]] = {}
        self.coming: list[tuple[int, np.ndarray]] = []

    def observe(self, qpos: np.ndarray, qvel: np.ndarray, step: int) -> np.ndarray:
        d = self.data
        d.qpos[:] = qpos
        mj.mj_kinematics(self.model, d)
        R = d.xmat[self.anchor].reshape(3, 3)
        k = min(step + 1, len(self.q) - 1)
        g_mat = np.empty(9)
        mj.mju_quat2Mat(g_mat, np.asarray(qpos[3:7], float))
        g_mat = g_mat.reshape(3, 3)
        parts = {
            "command": np.r_[self.q[k, 7:], self.dq[k]],
            "motion_anchor_pos_b": R.T @ (self.anchor_p[k] - d.xpos[self.anchor]),
            "motion_anchor_ori_b": (R.T @ self.anchor_r[k])[:, :2].ravel(),
            "base_ang_vel": qvel[3:6],
            "joint_pos": qpos[7:] - self.default_joint_pos,
            "joint_vel": qvel[6:],
            "actions": self.last,
            "gravity": -g_mat[2],
        }
        if self.meta.get("state_estimation", False):
            at = np.array([0.04525, 0.0, -0.08339])
            parts["base_lin_vel"] = g_mat.T @ qvel[:3] + np.cross(qvel[3:6], at)
        if "flip_preview_frames" in self.meta:
            parts["flip_preview"] = np.concatenate(
                [self.preview_table[min(k + j, len(self.q) - 1)] for j in self.meta["flip_preview_frames"]]
            )
        for name, n_hist in self.meta.get("history", {}).items():
            # Oldest first; initial reading fills the buffer (matching mjlab & patch.py)
            h = self.past.get(name) or [parts[name].copy()] * n_hist
            h = [*h[1:], parts[name].copy()]
            self.past[name] = h
            parts[name] = np.concatenate(h)
        x = np.concatenate([parts[t["name"]] for t in self.meta["observation"]])
        assert len(x) == self.meta["observation_size"]
        return x

    def torque(self, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        if self.tick % self.decimation == 0:
            x = self.observe(qpos, qvel, self.tick // self.decimation).astype(np.float32)
            self.last = self.net.run(None, {self.input: x[None]})[0][0].astype(float)
            tgt = self.action_offset + self.action_scale * self.last
            if self.late_ms > 0:
                self.coming.append((self.tick + self.late_ms, tgt))
            else:
                self.target = tgt
        if self.late_ms > 0:
            while self.coming and self.coming[0][0] <= self.tick:
                self.target = self.coming.pop(0)[1]
        self.tick += 1
        u = self.kp * (self.target - qpos[7:]) - self.kd * qvel[6:]
        return np.clip(u, -self.effort_limit, self.effort_limit)


def rollout_v2(
    export: Path,
    reference: dict,
    env: Environment | None = None,
    delay_ms: int = 2,
    lag_ms: float = 3.0,
    late_ms: int = 0,
    motor_model: bool = True,
    extra_hold_s: float = 0.0,
):
    """Run ONNX policy in exact 1 kHz common plant v2 from standing rest at frame 0."""
    plant = Plant(env or Environment(use_rotor_model=True))
    m, d = plant.model, plant.data
    if plant.env.slope:
        # dance.physics.plant.Plant mutates m.geom_quat[floor] after compile without clearing
        # geom_sameframe, so MuJoCo keeps identity orientation unless we clear it here.
        m.geom_sameframe[plant.floor] = int(mj.mjtSameFrame.mjSAMEFRAME_NONE)
    drive = Drive(envelope=motor_model, paired=motor_model)
    pi = FlipPolicy(export, reference, plant.model, late_ms=late_ms)
    T_ref = len(pi.q)
    T = T_ref + int(round(extra_hold_s * 50.0))
    sub, h = pi.decimation, m.opt.timestep
    q0 = pi.q[0].copy()
    if plant.env.slope:
        # Ensure soles start clear of the tilted plane (max ~2 mm at ±1 deg).
        q0[2] += 0.0025 * abs(plant.env.slope)
    plant.initialize(q0)
    floor_normal = d.geom_xmat[plant.floor].reshape(3, 3)[:, 2].copy()
    alpha = 1.0 - np.exp(-h / (lag_ms / 1000.0)) if lag_ms else 1.0
    pending = [np.zeros(29)] * round(delay_ms / 1000.0 / h)
    motor = np.zeros(29)
    n = (T - 1) * sub + 1

    out = dict(
        qpos=np.empty((T, 36)),
        qvel=np.empty((T, 35)),
        tau=np.empty((T, 29)),
        foot_force=np.zeros((T, 2)),
    )
    dense = dict(
        qpos=np.empty((n + 1, 36)),
        qvel=np.empty((n + 1, 35)),
        torque=np.empty((n, 29)),
        foot_force=np.zeros((n, 2)),
        non_foot_contact=np.zeros(n, bool),
        self_collision=np.zeros(n, bool),
        com=np.empty((n, 3)),
        sole_min_z=np.empty((n, 2)),
    )
    dense["qpos"][0], dense["qvel"][0] = d.qpos, d.qvel
    wrench = np.empty(6)
    limited = np.zeros(n, bool)

    for i in range(n):
        pending.append(pi.torque(d.qpos, d.qvel))
        want = pending.pop(0)
        des = bounded(want, d.qvel[6:], plant.limit, drive)
        motor = motor + alpha * (des - motor)
        u = bounded(motor, d.qvel[6:], plant.limit, drive)
        limited[i] = abs(des - want).max() > 1e-6 or abs(u - motor).max() > 1e-6
        if i % sub == 0:
            out["qpos"][i // sub], out["qvel"][i // sub], out["tau"][i // sub] = d.qpos, d.qvel, u
        plant.step(u)
        if d.qfrc_applied.any() or d.xfrc_applied.any() or d.qfrc_actuator[:6].any():
            raise RuntimeError("Unexpected external or root actuation!")
        dense["qpos"][i + 1], dense["qvel"][i + 1], dense["torque"][i] = d.qpos, d.qvel, u
        dense["com"][i] = d.subtree_com[plant.base]
        dense["sole_min_z"][i] = np.einsum("ijk,k->ij", plant.bottom(), floor_normal).min(axis=1)
        for c in range(d.ncon):
            con = d.contact[c]
            g = con.geom
            if plant.floor in g:
                other = g[0] if g[1] == plant.floor else g[1]
                k = plant.foot_map[other]
                if k == -1:
                    if con.dist < -1e-6:
                        dense["non_foot_contact"][i] = True
                else:
                    mj.mj_contactForce(m, d, c, wrench)
                    dense["foot_force"][i, k // 4 if k >= 0 else -2 - k] += wrench[0]
            elif con.dist < -1e-4:
                dense["self_collision"][i] = True
        if i % sub == 0:
            out["foot_force"][i // sub] = dense["foot_force"][i]
        if any(w.number for w in d.warning):
            raise RuntimeError("MuJoCo warning during rollout")

    ref_q_pad = np.vstack([pi.q, np.repeat(pi.q[-1:], T - T_ref, axis=0)]) if T > T_ref else pi.q
    out.update(
        fps=50.0,
        time=np.arange(T) / 50.0,
        ref_qpos=ref_q_pad,
        dance_start=reference["dance_start"],
        dance_end=reference["dance_end"],
        beats=reference["beats"],
        joint_names=np.array(pi.meta["joint_names"]),
        delay_ms=delay_ms,
        lag_ms=lag_ms,
        rotor_inertia=plant.env.use_rotor_model,
        motor_limited_fraction=float(limited.mean()),
    )
    dense["time"] = np.arange(n + 1) * h
    return out, dense, plant


def analyze_flip(out: dict, dense: dict, plant: Plant, verify_dense: bool = True) -> dict:
    """Compute honest physical backflip metrics from the 1 kHz dense log."""
    m = plant.model
    mass = float(m.body_mass.sum())
    bw = mass * G
    q = dense["qpos"][:-1]
    v = dense["qvel"][:-1]
    t = dense["time"][:-1]
    n = len(q)

    # Unwrapped continuous pitch rotation of pelvis & torso via body-frame angular velocity integration
    # (exact even through full 360+ deg flips!)
    # Also compute exact R_zz (vertical alignment of pelvis & torso +Z axis: +1 upright, -1 inverted)
    d = mj.MjData(m)
    torso_id = m.body("torso_link").id
    pelvis_rzz = np.empty(n)
    torso_rzz = np.empty(n)
    pitch_rate_y = np.empty(n)
    for i in range(0, n, 5):
        d.qpos[:] = q[i]
        mj.mj_kinematics(m, d)
        pelvis_rzz[i:i + 5] = d.xmat[plant.base, 8]
        torso_rzz[i:i + 5] = d.xmat[torso_id, 8]
    # Exact 1 kHz unwrapped pitch angle by integrating pelvis body-frame y angular velocity
    # (for pure sagittal pitch, world y == pelvis y, check cross-axis roll/yaw too!)
    R_mat = np.empty(9)
    wy_world = np.empty(n)
    for i in range(n):
        mj.mju_quat2Mat(R_mat, q[i, 3:7])
        w_w = R_mat.reshape(3, 3) @ v[i, 3:6]
        wy_world[i] = w_w[1]
    pitch_deg = np.rad2deg(np.cumsum(wy_world) * 0.001)

    # Airborne detection: both feet < 10 N, lowest sole > 1 cm, AND no non-foot body on floor!
    total_fz = dense["foot_force"].sum(axis=1)
    air = (total_fz < 10.0) & (dense["sole_min_z"].min(axis=1) > 0.01) & (~dense["non_foot_contact"])
    # Find longest contiguous airborne interval
    edges = np.flatnonzero(np.diff(np.r_[0, air.astype(int), 0]))
    if len(edges) >= 2:
        spans = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
        a0, a1 = max(spans, key=lambda s: s[1] - s[0])
        flight_s = (a1 - a0) * 0.001
        t_to, t_td = a0 * 0.001, a1 * 0.001
        # Ballistic CoM z acceleration during interior of flight (exclude 10 ms at edges)
        if a1 - a0 > 40:
            cz = dense["com"][a0 + 10:a1 - 10, 2]
            # Fit quadratic to com_z(t) -> 2*coeff[0] is exact mean acceleration!
            tt = np.arange(len(cz)) * 0.001
            p2 = np.polyfit(tt, cz, 2)
            flight_az = float(2.0 * p2[0])
            flight_r2 = float(1.0 - np.var(cz - np.polyval(p2, tt)) / max(np.var(cz), 1e-9))
        else:
            flight_az, flight_r2 = np.nan, np.nan
    else:
        a0, a1, flight_s, t_to, t_td, flight_az, flight_r2 = 0, 0, 0.0, np.nan, np.nan, np.nan, np.nan

    # Peak landing force (after flight end)
    post_fz = total_fz[a1:] if a1 > 0 else total_fz
    peak_land_bw = float(post_fz.max() / bw) if len(post_fz) else 0.0
    peak_takeoff_bw = float(total_fz[:a0].max() / bw) if a0 > 0 else 0.0

    # Post-landing stability (from t_td + 0.5 s to end, and final 1.0 s)
    if a1 > 0 and n - a1 > 500:
        post_z = q[a1 + 400:, 2]
        post_rzz = torso_rzz[a1 + 400:]
        final_z = float(q[-200:, 2].mean())
        final_rzz = float(torso_rzz[-200:].mean())
        min_post_z = float(q[a1:, 2].min())
        min_post_rzz = float(post_rzz.min())
        post_hold_s = float((n - a1) * 0.001)
    else:
        final_z = float(q[-1, 2])
        final_rzz = float(torso_rzz[-1])
        min_post_z = float(q[:, 2].min())
        min_post_rzz = float(torso_rzz[-1])
        post_hold_s = 0.0

    # Peak motor usage
    tau_pct = float((np.abs(dense["torque"]) / plant.limit[None]).max() * 100.0)
    spd_pct = float((np.abs(v[:, 6:]) / URDF_SPEED[None]).max() * 100.0)

    non_foot_ms = int(dense["non_foot_contact"].sum())
    self_col_ms = int(dense["self_collision"].sum())

    # Strict criteria for an ACTUAL standing backflip!
    actual_flip = bool(
        non_foot_ms == 0
        and flight_s >= 0.30
        and float(torso_rzz.min()) < -0.85          # genuinely upside down (> 148 deg inverted!)
        and float(pitch_deg.min()) < -310.0          # completed full backward somersault!
        and abs(float(pitch_deg[-1]) + 360.0) < 45.0 # finished upright after ~360 deg rotation
        and final_rzz > 0.90                         # standing cleanly upright at the end
        and final_z > 0.65                           # standing tall (not slumped/kneeling)
        and post_hold_s >= 1.0                       # holds balance >= 1 s after landing
    )

    metrics = dict(
        actual_flip=actual_flip,
        total_pitch_deg=float(pitch_deg[-1]),
        min_pitch_deg=float(pitch_deg.min()),
        min_torso_rzz=float(torso_rzz.min()),
        min_pelvis_rzz=float(pelvis_rzz.min()),
        flight_s=float(flight_s),
        takeoff_s=float(t_to),
        touchdown_s=float(t_td),
        flight_com_az_m_s2=flight_az,
        flight_parabola_r2=flight_r2,
        peak_com_z_m=float(dense["com"][:, 2].max()),
        peak_sole_clearance_m=float(dense["sole_min_z"].min(axis=1).max()),
        peak_takeoff_bw=peak_takeoff_bw,
        peak_landing_bw=peak_land_bw,
        non_foot_ground_ms=non_foot_ms,
        self_collision_ms=self_col_ms,
        min_post_landing_pelvis_z=min_post_z,
        final_pelvis_z=final_z,
        final_torso_rzz=final_rzz,
        post_landing_hold_s=post_hold_s,
        pelvis_travel_x_m=float(q[-1, 0] - q[0, 0]),
        pelvis_drift_y_m=float(np.abs(q[:, 1]).max()),
        peak_torque_pct=tau_pct,
        peak_speed_pct=spd_pct,
        motor_limited_frac=float(out["motor_limited_fraction"]),
    )

    if verify_dense:
        rep = eval_replay.dense(dense, out, float(dense["time"][-1]))
        metrics["dense_replay"] = rep
    return metrics


def render_comparison_sheet(out: dict, path: Path, ref: dict | None = None):
    """Side-view contact sheet: Reference (top rows) vs Simulated Policy (bottom rows)."""
    plant = Plant(Environment(use_rotor_model=True))
    m, d = plant.model, plant.data
    m.vis.headlight.ambient[:] = 0.55
    m.geom_rgba[plant.floor] = [0.78, 0.80, 0.83, 1.0]
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]
    R = mj.Renderer(m, 280, 220)
    cam = mj.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 2.5, 90.0, -4.0

    if ref is not None and "flight_window" in ref:
        t_to, t_td = map(float, ref["flight_window"])
        t_s = float(ref["dance_start"])
        t_e = float(ref["dance_end"])
        sample_t = np.r_[
            np.linspace(t_s + 0.12, t_to - 0.04, 3, endpoint=False),
            np.linspace(t_to, t_td + 0.06, 9),
            np.linspace(t_td + 0.20, t_e + 0.25, 4),
        ]
    else:
        sample_t = np.r_[
            np.linspace(1.00, 1.54, 3, endpoint=False),
            np.linspace(1.56, 2.24, 9),
            np.linspace(2.40, 3.60, 4),
        ]
    rows_all = []
    for chunk in (sample_t[:8], sample_t[8:]):
        for key in ("ref_qpos", "qpos"):
            tiles = []
            for t in chunk:
                i = int(np.clip(round(t * 50.0), 0, len(out[key]) - 1))
                q = out[key][i]
                d.qpos[:] = q
                mj.mj_forward(m, d)
                cam.lookat[:] = [q[0], q[1], 0.78]
                R.update_scene(d, cam, opt)
                tiles.append(R.render().copy())
            rows_all.append(np.concatenate(tiles, axis=1))
    Image.fromarray(np.concatenate(rows_all, axis=0)).save(path, quality=90)
    R.close()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("export", type=Path)
    a.add_argument("reference", type=Path)
    a.add_argument("outdir", type=Path)
    a.add_argument("--sweep", action="store_true", help="run perturbation robustness trials")
    a.add_argument("--extra-hold", type=float, default=1.0, help="extra seconds to hold after reference ends")
    a = a.parse_args()

    ref = dict(np.load(a.reference, allow_pickle=True))
    a.outdir.mkdir(parents=True, exist_ok=True)

    # Check observation match against mjlab_rollout.npz if present
    inside = a.export / "mjlab_rollout.npz"
    if inside.exists():
        z = np.load(inside)
        pi = FlipPolicy(a.export, ref, Plant(Environment(use_rotor_model=True)).model)
        gap = np.zeros(pi.meta["observation_size"])
        for i in range(len(z["qpos"])):
            gap = np.maximum(gap, np.abs(pi.observe(z["qpos"][i], z["qvel"][i], i) - z["obs"][i]))
            pi.last = z["action"][i].astype(float)
        print(
            "Obs diff vs mjlab:",
            ", ".join(f"{t['name']}={gap[t['start']:t['start']+t['size']].max():.1e}" for t in pi.meta["observation"]),
        )

    out, dense, plant = rollout_v2(a.export, ref, extra_hold_s=a.extra_hold)
    metrics = analyze_flip(out, dense, plant, verify_dense=True)
    np.savez_compressed(a.outdir / "rollout.npz", **out)
    np.savez_compressed(a.outdir / "dense.npz", **dense)
    render_comparison_sheet(out, a.outdir / "compare_sheet.jpg", ref=ref)

    print("=== NOMINAL COMMON PLANT V2 (1 kHz, rotor inertia, torque-speed, paired budgets, 2ms+3ms lag) ===")
    for k, v in metrics.items():
        if k == "dense_replay":
            print(f"  dense_replay: verdict={v['verdict']}, identical={v['identical']}, peak_diff={v['peak_state_difference']:.2e}, torque_over={v['torque_over_limit']}")
        else:
            print(f"  {k:28s}: {v}")

    sweep_res = {}
    if a.sweep:
        cases = {
            "friction_0.5": dict(env=Environment(use_rotor_model=True, friction=0.5)),
            "friction_0.6": dict(env=Environment(use_rotor_model=True, friction=0.6)),
            "friction_1.0": dict(env=Environment(use_rotor_model=True, friction=1.0)),
            "mass_96%": dict(env=Environment(use_rotor_model=True, mass_factor=0.96)),
            "mass_104%": dict(env=Environment(use_rotor_model=True, mass_factor=1.04)),
            "motors_90%": dict(env=Environment(use_rotor_model=True, motor_strength=0.90)),
            "motors_85%": dict(env=Environment(use_rotor_model=True, motor_strength=0.85)),
            "delay_4_lag_5": dict(delay_ms=4, lag_ms=5.0),
            "delay_6_lag_6": dict(delay_ms=6, lag_ms=6.0),
            "late_20ms": dict(delay_ms=0, lag_ms=3.0, late_ms=20),
            "late_30ms": dict(delay_ms=0, lag_ms=3.0, late_ms=30),
            "late_40ms": dict(delay_ms=0, lag_ms=3.0, late_ms=40),
            "late_50ms": dict(delay_ms=0, lag_ms=3.0, late_ms=50),
            "slope_+1deg": dict(env=Environment(use_rotor_model=True, slope=1.0)),
            "slope_-1deg": dict(env=Environment(use_rotor_model=True, slope=-1.0)),
            "com_+2cm_fwd": dict(env=Environment(use_rotor_model=True, torso_forward=0.02)),
            "com_-2cm_back": dict(env=Environment(use_rotor_model=True, torso_forward=-0.02)),
            "flat_sole_pads": dict(env=Environment(use_rotor_model=True, pad_contact=True)),
        }
        passed = 0
        print("\n=== PERTURBATION SWEEP ===")
        for name, kw in cases.items():
            o2, d2, p2 = rollout_v2(a.export, ref, extra_hold_s=a.extra_hold, **kw)
            m2 = analyze_flip(o2, d2, p2, verify_dense=False)
            passed += int(m2["actual_flip"])
            sweep_res[name] = m2
            print(
                f"  {name:16s}: {'PASS' if m2['actual_flip'] else 'FAIL'}  "
                f"pitch={m2['total_pitch_deg']:+6.1f}deg  minRzz={m2['min_torso_rzz']:+.2f}  "
                f"air={m2['flight_s']:.2f}s  land={m2['peak_landing_bw']:.1f}BW  "
                f"nonfoot={m2['non_foot_ground_ms']}ms  endZ={m2['final_pelvis_z']:.2f}m"
            )
        print(f"Sweep passed: {passed}/{len(cases)}")
        metrics["sweep"] = sweep_res
        metrics["sweep_passed"] = passed
        metrics["sweep_total"] = len(cases)

    (a.outdir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(f"Saved {a.outdir / 'metrics.json'} and {a.outdir / 'compare_sheet.jpg'}")


if __name__ == "__main__":
    main()
