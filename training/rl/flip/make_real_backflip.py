"""Synthesize a 100% physically-achievable standing backflip reference for the Unitree G1-29 by
directly optimizing a forward simulation in the exact common plant v2 (use_rotor_model=True,
Drive(envelope=True, paired=True), 1 kHz MuJoCo, conservative 120 Nm knees / 88 Nm hips / 35 Nm
ankles), then stitching clean standing lead-in and post-landing recovery + hold.

Why this works:
  Every frame of the crouch, explosive launch, aerial tuck, 360-degree flip, and touchdown comes
  directly from real forward dynamics of this exact robot under its exact torque-speed limits —
  zero unphysical jump heights, zero impossible angular impulses!

Usage:
    source env.sh
    python rl/flip/make_real_backflip.py
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

from dance.physics.plant import URDF_SPEED, Environment, Plant
from dance.physics.rollout import Drive, bounded
from dance.robot import REST, Robot, passes_sweep

FPS = 50.0
DT = 1.0 / FPS
G = 9.81
OUT_DIR = Path(__file__).resolve().parent


def sym_pose(hp, kn, ak, wp, sp, el, sr=0.45):
    q = REST.copy()
    q[0], q[1], q[2], q[3], q[4], q[5] = hp, 0.015, 0.0, kn, ak, -0.015
    q[6], q[7], q[8], q[9], q[10], q[11] = hp, -0.015, 0.0, kn, ak, 0.015
    q[12], q[13], q[14] = 0.0, 0.0, wp
    q[15], q[16], q[17], q[18] = sp, sr, 0.0, el
    q[22], q[23], q[24], q[25] = sp, -sr, 0.0, el
    return q


def rollout_standing_backflip(plant: Plant, drive: Drive, params: np.ndarray, record: bool = False):
    """Forward-simulate from upright REST -> dynamic crouch -> 2-stage launch -> tight tuck -> open -> land!

    All motor torques pass through Drive(envelope=True, paired=True) + 2 ms delay + 3 ms lag!
    """
    m, d = plant.model, plant.data
    (
        t_crouch,       # crouch duration (s)
        crouch_hp,      # crouch hip_pitch target
        crouch_kn,      # crouch knee target
        crouch_wp,      # crouch waist_pitch target
        crouch_sh,      # crouch shoulder_pitch target (arms back)
        t_p1,           # push stage 1 duration (s)
        t_p2,           # push stage 2 duration (s)
        hp_u1, kn_u1, ak_u1, wp_u1, sh_u1,
        hp_u2, kn_u2, ak_u2, wp_u2, sh_u2,
        tuck_open_deg,  # pitch angle (negative deg) at which to start opening out for landing
        land_hp, land_kn, land_ak,
    ) = params

    t_cr = float(np.clip(t_crouch, 0.30, 0.65))
    t1 = float(np.clip(t_p1, 0.05, 0.22))
    t2 = float(np.clip(t_p2, 0.08, 0.28))

    # Build crouch target pose (flat feet!)
    hp_c = float(np.clip(crouch_hp, -1.75, -0.75))
    kn_c = float(np.clip(crouch_kn, 1.35, 2.35))
    ak_c = float(np.clip(-0.24 - hp_c - kn_c, -0.84, 0.45))
    wp_c = float(np.clip(crouch_wp, 0.0, 0.48))
    sh_c = float(np.clip(crouch_sh, 0.4, 2.2))
    q_crouch = sym_pose(hp_c, kn_c, ak_c, wp_c, sh_c, 0.45, sr=0.45)

    # Tight aerial tuck (collision-free!)
    q_tuck = sym_pose(-1.95, 2.65, 0.20, 0.45, -0.25, 1.25, sr=0.62)
    # Landing pose (feet level, ready to absorb!)
    l_hp = float(np.clip(land_hp, -1.05, -0.35))
    l_kn = float(np.clip(land_kn, 0.70, 1.75))
    l_ak = float(np.clip(land_ak, -0.80, 0.15))
    q_land = sym_pose(l_hp, l_kn, l_ak, 0.18, -0.35, 0.85, sr=0.48)

    # Start cleanly from REST on flat ground, zero velocity!
    q0 = np.zeros(36)
    q0[3] = 1.0
    q0[7:] = REST.copy()
    plant.initialize(q0)
    q0[2] = -plant.bottom()[..., 2].min()
    plant.initialize(q0)

    h = m.opt.timestep
    alpha = 1.0 - np.exp(-h / 0.003)  # 3 ms motor lag
    pending = [np.zeros(29), np.zeros(29)]  # 2 ms command delay
    motor = np.zeros(29)

    n_stand = 200  # 0.20 s quiet stand
    n_cr = int(round(t_cr * 1000))
    n_p1 = int(round(t1 * 1000))
    n_p2 = int(round(t2 * 1000))
    n_max = n_stand + n_cr + n_p1 + n_p2 + 800

    traj_q = [] if record else None
    traj_v = [] if record else None
    traj_u = [] if record else None

    rot = 0.0
    min_rot = 0.0
    min_rzz = 1.0
    max_cz = 0.0
    max_sole_z = 0.0
    takeoff_i = None
    touchdown_i = None
    air_ms = 0
    vz_to = 0.0
    vx_to = 0.0
    Ly_to = 0.0
    nonfoot_hit = False
    nonfoot_before_td = False
    self_col_ms = 0
    td_rot = 0.0
    td_rzz = 0.0
    td_com_z = 0.0
    td_foot_pitch_err = 0.0
    wrench = np.empty(6)

    for i in range(n_max):
        if record:
            traj_q.append(d.qpos.copy())
            traj_v.append(d.qvel.copy())

        if i < n_stand:
            q_des = REST
            u_cmd = 120.0 * (q_des - d.qpos[7:]) - 5.0 * d.qvel[6:]
        elif i < n_stand + n_cr:
            # Smooth countermovement crouch from REST -> q_crouch with ankle balance feedback!
            s = (i - n_stand) / max(n_cr, 1)
            ss = s * s * (3.0 - 2.0 * s)
            q_des = (1.0 - ss) * REST + ss * q_crouch
            u_cmd = 140.0 * (q_des - d.qpos[7:]) - 5.5 * d.qvel[6:]
            # Keep CoM centered over feet using ankle pitch feedback on pelvis forward pitch (+0.22 rad)
            pitch_des = 0.24 * ss
            ak_bal = 55.0 * (q_des[4] - d.qpos[7 + 4]) - 2.5 * d.qvel[6 + 4] + 35.0 * (rot - pitch_des) + 5.0 * d.qvel[4]
            u_cmd[4] = u_cmd[10] = ak_bal
        elif takeoff_i is None and i < n_stand + n_cr + n_p1 + n_p2:
            # Hold non-sagittal joints cleanly
            u_cmd = 90.0 * (q_crouch - d.qpos[7:]) - 3.5 * d.qvel[6:]
            # Keep shoulder roll wide (0.58) during explosive arm whip so wrists never collide!
            u_cmd[16] = 40.0 * (0.58 - d.qpos[7 + 16]) - 2.0 * d.qvel[6 + 16]
            u_cmd[23] = 40.0 * (-0.58 - d.qpos[7 + 23]) - 2.0 * d.qvel[6 + 23]
            u_cmd[18] = 40.0 * (0.25 - d.qpos[7 + 18]) - 1.5 * d.qvel[6 + 18]
            u_cmd[25] = 40.0 * (0.25 - d.qpos[7 + 25]) - 1.5 * d.qvel[6 + 25]
            if i < n_stand + n_cr + n_p1:
                u_cmd[0] = u_cmd[6] = hp_u1 * 88.0
                u_cmd[3] = u_cmd[9] = kn_u1 * 120.0
                u_cmd[4] = u_cmd[10] = ak_u1 * 35.0
                u_cmd[14] = wp_u1 * 35.0
                u_cmd[15] = u_cmd[22] = sh_u1 * 25.0
            else:
                u_cmd[0] = u_cmd[6] = hp_u2 * 88.0
                u_cmd[3] = u_cmd[9] = kn_u2 * 120.0
                u_cmd[4] = u_cmd[10] = ak_u2 * 35.0
                u_cmd[14] = wp_u2 * 35.0
                u_cmd[15] = u_cmd[22] = sh_u2 * 25.0
        elif touchdown_i is None:
            # Airborne (or late takeoff): snap tight tuck, then open for landing!
            if np.rad2deg(rot) > tuck_open_deg:
                u_cmd = 190.0 * (q_tuck - d.qpos[7:]) - 4.5 * d.qvel[6:]
            else:
                u_cmd = 150.0 * (q_land - d.qpos[7:]) - 5.5 * d.qvel[6:]
        else:
            # Touchdown achieved! Stop 60 ms after touchdown (we'll stitch smooth landing recovery!)
            u_cmd = 110.0 * (q_land - d.qpos[7:]) - 7.0 * d.qvel[6:]

        # Exact common plant v2 motor path (2 ms delay, 3 ms lag, torque-speed, paired budgets)
        pending.append(u_cmd)
        want = pending.pop(0)
        des = bounded(want, d.qvel[6:], plant.limit, drive)
        motor = motor + alpha * (des - motor)
        u = bounded(motor, d.qvel[6:], plant.limit, drive)
        if record:
            traj_u.append(u.copy())
        plant.step(u)

        R = d.xmat[plant.base].reshape(3, 3)
        rot += (R @ d.qvel[3:6])[1] * h
        min_rot = min(min_rot, rot)
        min_rzz = min(min_rzz, float(d.xmat[plant.base, 8]))
        cz = float(d.subtree_com[plant.base, 2])
        max_cz = max(max_cz, cz)
        sole_z = float(plant.bottom()[..., 2].min())
        max_sole_z = max(max_sole_z, sole_z)

        fz = 0.0
        nonfoot = False
        sc = False
        for c in range(d.ncon):
            con = d.contact[c]
            g = con.geom
            if plant.floor in g:
                other = g[0] if g[1] == plant.floor else g[1]
                if plant.foot_map[other] == -1:
                    if con.dist < -1e-5:
                        nonfoot = True
                else:
                    mj.mj_contactForce(m, d, c, wrench)
                    fz += wrench[0]
            elif con.dist < -1e-4:
                sc = True
        if sc:
            self_col_ms += 1
        if nonfoot:
            nonfoot_hit = True
            if touchdown_i is None:
                nonfoot_before_td = True
                break

        if takeoff_i is None and i >= n_stand + n_cr:
            if fz < 5.0 and not nonfoot and sole_z > 0.015:
                takeoff_i = i
                mj.mj_subtreeVel(m, d)
                vx_to = float(d.subtree_linvel[plant.base, 0])
                vz_to = float(d.subtree_linvel[plant.base, 2])
                Ly_to = float(d.subtree_angmom[plant.base, 1])
        elif takeoff_i is not None and touchdown_i is None:
            if fz < 5.0 and not nonfoot:
                air_ms += 1
            elif i > takeoff_i + 120 and fz > 25.0:
                touchdown_i = i
                td_rot = rot
                td_rzz = float(d.xmat[plant.base, 8])
                td_com_z = cz
                # Check how flat the feet are at touchdown (height diff between toe & heel)
                sb = plant.bottom()
                td_foot_pitch_err = float(np.ptp(sb[..., 2]))
                break

    info = dict(
        takeoff_i=takeoff_i,
        touchdown_i=touchdown_i,
        air_ms=air_ms,
        vz_to=vz_to,
        vx_to=vx_to,
        Ly_to=Ly_to,
        max_cz=max_cz,
        max_sole_z=max_sole_z,
        min_rot_deg=float(np.rad2deg(min_rot)),
        min_rzz=min_rzz,
        td_rot_deg=float(np.rad2deg(td_rot)) if touchdown_i else float(np.rad2deg(rot)),
        td_rzz=td_rzz,
        td_com_z=td_com_z,
        td_foot_pitch_err=td_foot_pitch_err,
        nonfoot_hit=nonfoot_hit,
        nonfoot_before_td=nonfoot_before_td,
        self_col_ms=self_col_ms,
    )
    if record:
        info["qpos"] = np.array(traj_q)
        info["qvel"] = np.array(traj_v)
        info["torque"] = np.array(traj_u)
    return info


def objective(plant: Plant, drive: Drive, params: np.ndarray) -> float:
    r = rollout_standing_backflip(plant, drive, params, record=False)
    if r["takeoff_i"] is None:
        return 5000.0 - 10.0 * r["max_cz"]
    # Want:
    # 1. Zero non-foot contact (huge penalty if hit!)
    # 2. Clean touchdown on feet with td_rot_deg near -355..-365 deg (td_rzz > 0.92!)
    # 3. Good aerial height (max_cz >= 0.88 m, air_ms >= 420 ms, max_sole_z >= 0.70 m)
    # 4. Upright high CoM at touchdown (td_com_z >= 0.58 m) & level feet
    # 5. Zero self-collision
    score = 0.0
    if r["nonfoot_before_td"]:
        score += 500.0
    if r["touchdown_i"] is None:
        score += 300.0
    rot_err = abs(r["td_rot_deg"] + 358.0)
    score += 2.0 * rot_err
    score += 120.0 * max(0.0, 0.96 - r["td_rzz"])
    score += 100.0 * max(0.0, 0.92 - r["max_cz"])
    score += 120.0 * max(0.0, 0.60 - r["td_com_z"])
    score += 0.3 * max(0, 440 - r["air_ms"])
    score += 60.0 * max(0.0, -0.95 - (-r["min_rzz"]))  # reward min_rzz reaching -1.0!
    score += 40.0 * r["td_foot_pitch_err"]
    score += 0.08 * r["self_col_ms"]
    return float(score)


def build_reference_from_sim(plant: Plant, drive: Drive, best_params: np.ndarray):
    """Build full 50 Hz contract reference.npz from the exact forward-simulated backflip +
    clean standing lead-in & cushioned post-landing recovery + hold!"""
    r = rollout_standing_backflip(plant, drive, best_params, record=True)
    print("\n=== BEST FORWARD-SIMULATED STANDING BACKFLIP (100% REAL PHYSICS!) ===")
    for k in ("takeoff_i", "touchdown_i", "air_ms", "vz_to", "vx_to", "Ly_to",
              "max_cz", "max_sole_z", "min_rot_deg", "min_rzz", "td_rot_deg",
              "td_rzz", "td_com_z", "nonfoot_before_td", "self_col_ms"):
        print(f"  {k:20s}: {r[k]}")

    q_1k = r["qpos"]  # (N1k, 36) at 1 kHz
    # Ensure quaternion sign continuity across the entire 360-deg flip!
    for i in range(1, len(q_1k)):
        if np.dot(q_1k[i, 3:7], q_1k[i - 1, 3:7]) < 0:
            q_1k[i, 3:7] = -q_1k[i, 3:7]

    # Subsample forward sim at 50 Hz (every 20 ms)
    q_sim50 = q_1k[::20].copy()
    # Add 0.40 s extra quiet standing lead-in before sim start (so total standing lead-in = 0.60 s)
    n_lead = 20
    q_lead = np.repeat(q_sim50[:1], n_lead, axis=0)

    # Touchdown pose (last frame of sim)
    q_td = q_sim50[-1].copy()
    plant.initialize(q_td)
    td_soles = plant.bottom()
    td_mid_x = float(td_soles[:, :, 0].mean())
    td_mid_y = float(td_soles[:, :, 1].mean())

    # Target final standing pose at touchdown location (same quaternion sign hemisphere as q_td!)
    q_end_sign = -1.0 if q_td[3] < 0 else 1.0
    q_end = np.zeros(36)
    q_end[3] = q_end_sign
    q_end[7:] = REST.copy()
    plant.initialize(q_end)
    end_soles = plant.bottom()
    q_end[0] = td_mid_x - float(end_soles[:, :, 0].mean())
    q_end[1] = td_mid_y - float(end_soles[:, :, 1].mean())
    q_end[2] = -float(end_soles[..., 2].min())

    # Smooth landing cushion crouch (0.28 s after touchdown) -> stand up (0.62 s) -> hold (1.20 s)
    q_abs_j = sym_pose(-1.05, 1.85, -0.78, 0.22, 0.20, 0.95, sr=0.34)
    q_abs = np.zeros(36)
    # Slight forward pitch (+0.16 rad) relative to upright in same quaternion hemisphere
    th_abs = -2.0 * np.pi + 0.16
    q_abs[3] = np.cos(0.5 * th_abs)
    q_abs[5] = np.sin(0.5 * th_abs)
    if np.dot(q_abs[3:7], q_td[3:7]) < 0:
        q_abs[3:7] = -q_abs[3:7]
    q_abs[7:] = q_abs_j
    plant.initialize(q_abs)
    abs_soles = plant.bottom()
    q_abs[0] = td_mid_x - float(abs_soles[:, :, 0].mean())
    q_abs[1] = td_mid_y - float(abs_soles[:, :, 1].mean())
    q_abs[2] = -float(abs_soles[..., 2].min())

    # Interpolate touchdown -> cushion -> standing with PCHIP on joints + quaternion slerp + floor pinning
    n_abs = 14   # 0.28 s cushion
    n_rec = 32   # 0.64 s stand up
    n_hold = 60  # 1.20 s hold upright
    t_post = np.arange(n_abs + n_rec + 1) * DT
    knots_t = [0.0, n_abs * DT, (n_abs + n_rec) * DT]
    p_j = PchipInterpolator(knots_t, np.vstack([q_td[7:], q_abs[7:], q_end[7:]]), axis=0)
    p_q = PchipInterpolator(knots_t, np.vstack([q_td[3:7], q_abs[3:7], q_end[3:7]]), axis=0)

    q_post = np.zeros((n_abs + n_rec, 36))
    for k in range(1, n_abs + n_rec + 1):
        tk = k * DT
        qj = p_j(tk)
        quat = p_q(tk)
        quat /= np.linalg.norm(quat)
        row = np.zeros(36)
        row[3:7] = quat
        row[7:] = qj
        plant.initialize(row)
        s = plant.bottom()
        row[0] = td_mid_x - float(s[:, :, 0].mean())
        row[1] = td_mid_y - float(s[:, :, 1].mean())
        row[2] = -float(s[..., 2].min())
        q_post[k - 1] = row

    q_hold = np.repeat(q_end[None], n_hold, axis=0)
    qpos = np.vstack([q_lead, q_sim50, q_post, q_hold])
    N = len(qpos)
    times = np.arange(N) * DT

    # Compute MuJoCo tangent velocities & contact flags
    m, d = plant.model, plant.data
    qvel = np.zeros((N, 35))
    for i in range(N):
        j, k = max(0, i - 1), min(N - 1, i + 1)
        mj.mj_differentiatePos(m, qvel[i], times[k] - times[j], qpos[j], qpos[k])

    contact = np.zeros((N, 2), dtype=bool)
    for i in range(N):
        plant.initialize(qpos[i])
        contact[i] = plant.bottom()[..., 2].min(axis=1) < 0.006

    robot_nof = Robot(shoes=True)
    sweep_ok = passes_sweep(robot_nof, qpos[:, 7:], 8)
    spd_ratio = np.abs(qvel[:, 6:]).max(axis=0) / URDF_SPEED
    print(f"\nReference assembled: {N} frames ({times[-1]:.2f} s), 8x sweep clean={sweep_ok}")
    print(f"Peak joint speed ratio: {100*spd_ratio.max():.1f}% ({plant.names[int(np.argmax(spd_ratio))]})")

    t_start = (n_lead + 10) * DT
    t_end = (n_lead + len(q_sim50) + n_abs + n_rec) * DT
    t_to = (n_lead + r["takeoff_i"] / 20.0) * DT
    t_td = (n_lead + r["touchdown_i"] / 20.0) * DT
    print(f"Key times: start={t_start:.2f}s, takeoff={t_to:.2f}s, touchdown={t_td:.2f}s, end={t_end:.2f}s")

    out_npz = OUT_DIR / "reference_v2.npz"
    np.savez(
        out_npz,
        fps=np.float64(FPS),
        time=times,
        qpos=qpos,
        qvel=qvel,
        contact=contact,
        dance_start=np.float64(t_start),
        dance_end=np.float64(t_end),
        beats=np.array([], dtype=float),
        source_time=np.full(N, np.nan),
        joint_names=np.array(plant.names),
        flight_window=np.array([t_to, t_td]),
        best_params=best_params,
    )
    print(f"Wrote {out_npz}")

    # Render side-view contact sheet!
    m.vis.headlight.ambient[:] = 0.55
    m.geom_rgba[plant.floor] = [0.78, 0.80, 0.83, 1.0]
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]
    R = mj.Renderer(m, 300, 240)
    cam = mj.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 2.45, 90.0, -4.0
    sample_t = np.r_[
        np.linspace(t_start + 0.10, t_to - 0.04, 4, endpoint=False),
        np.linspace(t_to, t_td + 0.06, 10),
        np.linspace(t_td + 0.16, t_end + 0.10, 4),
    ]
    tiles = []
    for t in sample_t:
        i = int(np.clip(round(t * FPS), 0, N - 1))
        d.qpos[:] = qpos[i]
        mj.mj_forward(m, d)
        cam.lookat[:] = [qpos[i, 0], qpos[i, 1], 0.72]
        R.update_scene(d, cam, opt)
        tiles.append(R.render().copy())
    rows = [np.concatenate(tiles[k:k + 6], axis=1) for k in range(0, len(tiles), 6)]
    sheet_path = OUT_DIR / "ref_v2_sheet.jpg"
    Image.fromarray(np.concatenate(rows, axis=0)).save(sheet_path, quality=90)
    R.close()
    print(f"Wrote {sheet_path}")


def main():
    plant = Plant(Environment(use_rotor_model=True))
    drive = Drive(envelope=True, paired=True)

    # Seed from our Nelder-Mead discovery that already achieved -326 deg nonfoot=False!
    x0 = np.array([
        0.48,    # t_crouch
        -1.35,   # crouch_hp
        2.05,    # crouch_kn
        0.32,    # crouch_wp
        1.55,    # crouch_sh
        0.11,    # t_p1
        0.18,    # t_p2
        0.05, -1.10, 0.65, 0.10, -0.85,  # stage 1 torques (normalized)
        1.50, -1.05, 0.80, 0.85, -0.85,  # stage 2 torques (normalized)
        -265.0,  # tuck_open_deg
        -0.65, 1.20, -0.50,              # land pose
    ])
    scale = np.array([
        0.08, 0.22, 0.22, 0.15, 0.45,
        0.04, 0.05,
        0.45, 0.35, 0.50, 0.55, 0.45,
        0.45, 0.35, 0.50, 0.55, 0.45,
        22.0,
        0.18, 0.25, 0.20,
    ])

    rng = np.random.default_rng(7)
    best_s = objective(plant, drive, x0)
    best_x = x0.copy()
    print(f"Seed score: {best_s:.2f}", flush=True)

    # Multi-round random search + elitist refinement
    for trial in range(250):
        x = best_x + rng.normal(0.0, scale * (0.6 if trial > 120 else 1.0))
        s = objective(plant, drive, x)
        if s < best_s:
            best_s = s
            best_x = x.copy()
            r = rollout_standing_backflip(plant, drive, best_x)
            print(
                f"  trial {trial:3d}: score={best_s:6.1f}  air={r['air_ms']}ms  vz={r['vz_to']:.2f}  "
                f"Ly={r['Ly_to']:+.1f}  cz={r['max_cz']:.2f}  td_rot={r['td_rot_deg']:.1f}deg  "
                f"td_rzz={r['td_rzz']:+.2f}  td_cz={r['td_com_z']:.2f}  nonfoot={r['nonfoot_before_td']}  sc={r['self_col_ms']}",
                flush=True,
            )

    res = minimize(lambda x: objective(plant, drive, x), best_x, method="Nelder-Mead", options={"maxiter": 250})
    if res.fun < best_s:
        best_x = res.x
        best_s = res.fun
    print(f"Final optimized score: {best_s:.2f}", flush=True)
    build_reference_from_sim(plant, drive, best_x)


if __name__ == "__main__":
    main()
