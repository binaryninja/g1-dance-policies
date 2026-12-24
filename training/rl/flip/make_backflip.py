"""Generate a physically consistent, ballistic, angular-momentum-conserving standing backflip
reference for the Unitree G1-29 in the common evaluation plant.

Usage:
    source env.sh
    python rl/flip/make_backflip.py
"""

from __future__ import annotations

from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import least_squares

from dance.physics.plant import URDF_SPEED, Environment, Plant
from dance.robot import REST, Robot, passes_sweep

FPS = 50.0
DT = 1.0 / FPS
G = 9.81
OUT_DIR = Path(__file__).resolve().parent


def quat_pitch(theta: np.ndarray | float) -> np.ndarray:
    """Pelvis quaternion WXYZ for pitch `theta` about +Y (+ forward, - backward)."""
    th = np.asarray(theta, dtype=float)
    q = np.zeros((*th.shape, 4), dtype=float)
    q[..., 0] = np.cos(0.5 * th)
    q[..., 2] = np.sin(0.5 * th)
    return q


def smoothstep(u: np.ndarray | float) -> np.ndarray | float:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def smootherstep(u: np.ndarray | float) -> np.ndarray | float:
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def sym_pose(
    hip_pitch: float,
    knee: float,
    ankle_pitch: float,
    waist_pitch: float,
    shoulder_pitch: float,
    elbow: float,
    shoulder_roll: float = 0.28,
    hip_roll: float = 0.015,
    ankle_roll: float = -0.015,
) -> np.ndarray:
    q = REST.copy()
    q[0], q[1], q[2], q[3], q[4], q[5] = hip_pitch, hip_roll, 0.0, knee, ankle_pitch, ankle_roll
    q[6], q[7], q[8], q[9], q[10], q[11] = hip_pitch, -hip_roll, 0.0, knee, ankle_pitch, -ankle_roll
    q[12], q[13], q[14] = 0.0, 0.0, waist_pitch
    q[15], q[16], q[17], q[18], q[19], q[20], q[21] = shoulder_pitch, shoulder_roll, 0.0, elbow, 0.0, 0.0, 0.0
    q[22], q[23], q[24], q[25], q[26], q[27], q[28] = shoulder_pitch, -shoulder_roll, 0.0, elbow, 0.0, 0.0, 0.0
    return q


def anchor_pelvis(
    plant: Plant,
    theta: float,
    q_joints: np.ndarray,
    anchor_x: float,
    pin_mode: str = "flat",
    toe_blend: float = 0.0,
) -> np.ndarray:
    qpos = np.zeros(36)
    qpos[3:7] = quat_pitch(theta)
    qpos[7:] = q_joints
    plant.initialize(qpos)
    soles = plant.bottom()
    mid_x = soles[:, :, 0].mean()
    toe_x = soles[:, 2:, 0].mean()
    if pin_mode == "toes":
        ref_x = toe_x
    elif pin_mode == "blend":
        ref_x = (1.0 - toe_blend) * mid_x + toe_blend * toe_x
    else:
        ref_x = mid_x
    qpos[0] = anchor_x - ref_x
    qpos[2] = -soles[..., 2].min()
    return qpos


def com_pelvis(plant: Plant, theta: float, q_joints: np.ndarray, target_com_xz: tuple[float, float]) -> np.ndarray:
    qpos = np.zeros(36)
    qpos[3:7] = quat_pitch(theta)
    qpos[7:] = q_joints
    plant.initialize(qpos)
    com = plant.data.subtree_com[plant.base]
    qpos[0] = target_com_xz[0] - com[0]
    qpos[2] = target_com_xz[1] - com[2]
    return qpos


def centroidal_y(plant: Plant, q_joints: np.ndarray, dq_joints: np.ndarray) -> tuple[float, float]:
    """Return (I_yy, L_int_y) about whole-body CoM (invariant to pitch theta)."""
    m, d = plant.model, plant.data
    qpos = np.zeros(36)
    qpos[2] = 1.0
    qpos[3] = 1.0
    qpos[7:] = q_joints

    qvel = np.zeros(35)
    qvel[6:] = dq_joints
    plant.initialize(qpos, qvel)
    mj.mj_subtreeVel(m, d)
    L_int = float(d.subtree_angmom[plant.base, 1])

    qvel[:] = 0.0
    qvel[4] = 1.0
    plant.initialize(qpos, qvel)
    mj.mj_subtreeVel(m, d)
    I_yy = float(d.subtree_angmom[plant.base, 1])
    return I_yy, L_int


def solve_stance_legs(
    plant: Plant,
    theta: float,
    base_q: np.ndarray,
    anchor_x: float,
    target_com_xz: tuple[float, float],
    foot_pitch: float,
    q_init: tuple[float, float],
    pin_mode: str = "flat",
    toe_blend: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    lo_hp, hi_hp = -2.15, 0.80
    lo_kn, hi_kn = 0.28, 2.35
    lo_ak, hi_ak = -0.84, 0.48
    th_mod = ((theta + np.pi) % (2 * np.pi)) - np.pi

    def make_q(x):
        hp, kn = x
        ak = np.clip(foot_pitch - th_mod - hp - kn, lo_ak, hi_ak)
        q = base_q.copy()
        q[0] = q[6] = hp
        q[3] = q[9] = kn
        q[4] = q[10] = ak
        return q

    def res(x):
        q = make_q(x)
        qp = anchor_pelvis(plant, theta, q, anchor_x, pin_mode=pin_mode, toe_blend=toe_blend)
        plant.initialize(qp)
        com = plant.data.subtree_com[plant.base]
        ak_want = foot_pitch - th_mod - x[0] - x[1]
        ak_err = max(0.0, ak_want - hi_ak) + max(0.0, lo_ak - ak_want)
        reg = 0.02 * np.array([x[0] - q_init[0], x[1] - q_init[1]])
        return np.array([com[0] - target_com_xz[0], com[2] - target_com_xz[1], 0.25 * ak_err, reg[0], reg[1]])

    sol = least_squares(
        res,
        x0=np.clip(q_init, [lo_hp + 0.01, lo_kn + 0.01], [hi_hp - 0.01, hi_kn - 0.01]),
        bounds=([lo_hp, lo_kn], [hi_hp, hi_kn]),
        xtol=1e-8,
        ftol=1e-8,
        max_nfev=80,
    )
    q = make_q(sol.x)
    qp = anchor_pelvis(plant, theta, q, anchor_x, pin_mode=pin_mode, toe_blend=toe_blend)
    return q, qp


def quintic_boundary(t0: float, t1: float, y0: float, v0: float, a0: float, y1: float, v1: float, a1: float):
    T = t1 - t0
    c0, c1, c2 = y0, v0, 0.5 * a0
    rhs = np.array([
        y1 - (c0 + c1 * T + c2 * T**2),
        v1 - (c1 + 2 * c2 * T),
        a1 - (2 * c2),
    ])
    M = np.array([
        [T**3, T**4, T**5],
        [3 * T**2, 4 * T**3, 5 * T**4],
        [6 * T, 12 * T**2, 20 * T**3],
    ])
    c3, c4, c5 = np.linalg.solve(M, rhs)

    def eval_fn(t):
        u = np.asarray(t) - t0
        y = c0 + c1 * u + c2 * u**2 + c3 * u**3 + c4 * u**4 + c5 * u**5
        v = c1 + 2 * c2 * u + 3 * c3 * u**2 + 4 * c4 * u**3 + 5 * c5 * u**4
        a = 2 * c2 + 6 * c3 * u + 12 * c4 * u**2 + 20 * c5 * u**3
        return y, v, a

    return eval_fn


def render_sheet(plant: Plant, qpos: np.ndarray, times: np.ndarray, out_path: Path):
    """Render an 18-frame side-view contact sheet of the flip (0.7 s -> 3.0 s)."""
    m, d = plant.model, plant.data
    m.vis.headlight.ambient[:] = 0.55
    m.geom_rgba[plant.floor] = [0.78, 0.80, 0.83, 1.0]
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]
    R = mj.Renderer(m, 300, 240)
    cam = mj.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 2.45, 90.0, -4.0  # pure side view (+Y looking at XZ plane!)
    # Sample 18 instants concentrating on crouch -> takeoff -> flight -> landing -> recover
    sample_t = np.r_[
        np.linspace(0.80, 1.50, 4, endpoint=False),
        np.linspace(1.52, 2.24, 10),
        np.linspace(2.36, 3.10, 4),
    ]
    tiles = []
    for t in sample_t:
        i = int(np.clip(round(t * FPS), 0, len(qpos) - 1))
        d.qpos[:] = qpos[i]
        mj.mj_forward(m, d)
        cam.lookat[:] = [qpos[i, 0], 0.0, 0.78]
        R.update_scene(d, cam, opt)
        tiles.append(R.render().copy())
    rows = [np.concatenate(tiles[k:k + 6], axis=1) for k in range(0, len(tiles), 6)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(out_path, quality=90)
    R.close()


def build_backflip(
    t_stand: float = 0.70,
    t_crouch: float = 1.24,
    t_takeoff: float = 1.60,   # 0.36 s smooth push-off (gentler knee velocity!)
    flight_s: float = 0.58,    # 0.58 s true ballistic flight
    t_absorb: float = 0.36,    # 0.36 s smooth landing absorption
    t_recover: float = 0.66,
    t_hold: float = 1.20,
    theta_crouch: float = 0.24,
    theta_takeoff: float = -0.32,
    theta_touchdown_rel: float = 0.14,
    vx_takeoff: float = -0.36,
) -> dict:
    plant = Plant(Environment(use_rotor_model=True))
    robot_nof = Robot(shoes=True)  # floor-free model for self-collision sweep!
    m, d = plant.model, plant.data

    t_td = t_takeoff + flight_s
    t_abs_end = t_td + t_absorb
    t_rec_end = t_abs_end + t_recover
    t_total = t_rec_end + t_hold
    N = int(round(t_total * FPS)) + 1
    times = np.arange(N) * DT

    i_stand = int(round(t_stand * FPS))
    i_crouch = int(round(t_crouch * FPS))
    i_to = int(round(t_takeoff * FPS))
    i_td = int(round(t_td * FPS))
    i_abs = int(round(t_abs_end * FPS))
    i_rec = int(round(t_rec_end * FPS))

    q_rest = REST.copy()
    qp_rest = anchor_pelvis(plant, 0.0, q_rest, 0.0, pin_mode="flat")
    plant.initialize(qp_rest)
    com_rest = d.subtree_com[plant.base].copy()
    rest_mid_x = float(plant.bottom()[:, :, 0].mean())
    rest_toe_x = float(plant.bottom()[:, 2:, 0].mean())

    # Key leg angles (moderate takeoff knee = 0.42 avoids straight-leg Jacobian blowup!)
    q_to_legs = (-0.08, 0.42, 0.32)     # hip_pitch, knee, ankle_pitch at takeoff
    q_tuck_legs = (-1.75, 2.45, 0.20)   # tight tuck (I_yy ~ 1.2 kg*m^2)
    q_td_legs = (-0.50, 0.92, -0.56)    # landing contact pose (foot flat, higher com_z_td)

    # Upper body smooth curves (arms keep swinging slightly past t_takeoff before tucking!)
    t_tuck_in = t_takeoff + 0.19
    t_tuck_out = t_td - 0.16
    t_mid_push = t_crouch + 0.52 * (t_takeoff - t_crouch)

    ub_t = [t_stand, t_crouch, t_mid_push, t_takeoff, t_takeoff + 0.04, t_tuck_in, t_tuck_out, t_td, t_abs_end, t_rec_end]
    # columns: waist_pitch, shoulder_pitch, shoulder_roll, elbow
    ub_v = np.array([
        [0.00,   0.12, 0.24, 1.08],  # stand
        [0.26,   1.15, 0.38, 0.55],  # crouch (arms back)
        [0.02,  -0.55, 0.50, 0.32],  # mid-push
        [-0.22, -1.85, 0.60, 0.26],  # takeoff (arms still sweeping up-back!)
        [-0.26, -2.05, 0.62, 0.28],  # peak overhead just after takeoff
        [0.36,  -0.30, 0.64, 1.15],  # tuck in
        [0.32,  -0.45, 0.60, 1.05],  # tuck hold
        [0.14,  -0.45, 0.48, 0.85],  # touchdown
        [0.24,   0.25, 0.36, 0.95],  # absorb crouch
        [0.00,   0.12, 0.24, 1.08],  # recovered
    ])
    ub_interp = PchipInterpolator(ub_t, ub_v, axis=0)
    ub_all = np.zeros((N, 4))
    ub_all[:i_stand + 1] = ub_v[0]
    ub_all[i_rec:] = ub_v[-1]
    ub_all[i_stand:i_rec + 1] = ub_interp(times[i_stand:i_rec + 1])

    # Provisional flight leg trajectory (smooth delayed tuck start so omega_y at takeoff stays cleanly negative!)
    t_fl = times[i_to:i_td + 1]
    fl_t = [t_takeoff, t_takeoff + 0.04, t_tuck_in, t_tuck_out, t_td]
    p_hp_fl = PchipInterpolator(fl_t, [q_to_legs[0], q_to_legs[0] - 0.05, q_tuck_legs[0], q_tuck_legs[0], q_td_legs[0]])
    p_kn_fl = PchipInterpolator(fl_t, [q_to_legs[1], q_to_legs[1] + 0.05, q_tuck_legs[1], q_tuck_legs[1], q_td_legs[1]])
    p_ak_fl = PchipInterpolator(fl_t, [q_to_legs[2], q_to_legs[2], q_tuck_legs[2], q_tuck_legs[2], q_td_legs[2]])

    q_fl = np.zeros((len(t_fl), 29))
    for k, i in enumerate(range(i_to, i_td + 1)):
        wp, sp, sr, el = ub_all[i]
        q_fl[k] = sym_pose(float(p_hp_fl(t_fl[k])), float(p_kn_fl(t_fl[k])), float(p_ak_fl(t_fl[k])),
                           wp, sp, el, shoulder_roll=sr)

    # Exact angular momentum conservation in flight
    dq_fl = np.gradient(q_fl, DT, axis=0)
    I_fl = np.empty(len(t_fl))
    Lint_fl = np.empty(len(t_fl))
    for k in range(len(t_fl)):
        I_fl[k], Lint_fl[k] = centroidal_y(plant, q_fl[k], dq_fl[k])

    theta_td = -2.0 * np.pi + theta_touchdown_rel
    dtheta_fl = theta_td - theta_takeoff
    inv_I = 1.0 / I_fl
    L_y_star = (dtheta_fl + np.trapz(Lint_fl * inv_I, dx=DT)) / np.trapz(inv_I, dx=DT)
    omega_fl = (L_y_star - Lint_fl) / I_fl
    theta_fl = np.empty(len(t_fl))
    theta_fl[0] = theta_takeoff
    for k in range(1, len(t_fl)):
        theta_fl[k] = theta_fl[k - 1] + 0.5 * (omega_fl[k - 1] + omega_fl[k]) * DT
    theta_fl[-1] = theta_td

    # Continuous pitch theta(t)
    theta_all = np.zeros(N)
    theta_all[:i_stand + 1] = 0.0
    u_cr = (times[i_stand:i_crouch + 1] - t_stand) / (t_crouch - t_stand)
    theta_all[i_stand:i_crouch + 1] = theta_crouch * smootherstep(u_cr)
    # Push-off pitch: monotone cubic Hermite (no counter-dip!) from (theta_crouch, 0) -> (theta_takeoff, omega_fl[0])
    th_push_cs = CubicSpline(
        [t_crouch, t_takeoff],
        [theta_crouch, theta_takeoff],
        bc_type=((1, 0.0), (1, min(-2.5, float(omega_fl[0])))),
    )
    theta_all[i_crouch:i_to + 1] = th_push_cs(times[i_crouch:i_to + 1])
    theta_all[i_to:i_td + 1] = theta_fl
    th_abs = 0.22
    th_abs_fn = CubicSpline(
        [t_td, t_td + 0.14, t_abs_end],
        [theta_td, -2.0 * np.pi - 0.02, -2.0 * np.pi + th_abs],
        bc_type=((1, float(0.55 * omega_fl[-1])), (1, 0.0)),
    )
    theta_all[i_td:i_abs + 1] = th_abs_fn(times[i_td:i_abs + 1])
    u_rec = (times[i_abs:i_rec + 1] - t_abs_end) / (t_rec_end - t_abs_end)
    theta_all[i_abs:i_rec + 1] = -2.0 * np.pi + th_abs * (1.0 - smootherstep(u_rec))
    theta_all[i_rec:] = -2.0 * np.pi

    # Exact takeoff and touchdown CoM positions
    qp_to_probe = anchor_pelvis(plant, theta_takeoff, q_fl[0], rest_toe_x, pin_mode="toes")
    plant.initialize(qp_to_probe)
    com_to = d.subtree_com[plant.base].copy()

    qp_td_probe = anchor_pelvis(plant, theta_td, q_fl[-1], 0.0, pin_mode="flat")
    plant.initialize(qp_td_probe)
    com_z_td = float(d.subtree_com[plant.base, 2])
    td_com_rel_x = float(d.subtree_com[plant.base, 0])

    # Exact ballistic vz_to to hit com_z_td after flight_s
    vz_to = (com_z_td - com_to[2] + 0.5 * G * flight_s**2) / flight_s
    vz_td = vz_to - G * flight_s
    com_x_td = com_to[0] + vx_takeoff * flight_s
    td_mid_x = com_x_td - td_com_rel_x

    com_crouch = np.array([rest_mid_x + 0.020, 0.0, 0.510])
    com_abs = np.array([td_mid_x + 0.015, 0.0, 0.505])
    com_rec_end = np.array([td_mid_x + (com_rest[0] - rest_mid_x), 0.0, com_rest[2]])

    # Build CoM x(t), z(t)
    com_x = np.zeros(N)
    com_z = np.zeros(N)
    com_x[:i_stand + 1] = com_rest[0]
    com_z[:i_stand + 1] = com_rest[2]

    cx_cr = quintic_boundary(t_stand, t_crouch, com_rest[0], 0.0, 0.0, com_crouch[0], 0.0, 0.0)
    cz_cr = quintic_boundary(t_stand, t_crouch, com_rest[2], 0.0, 0.0, com_crouch[2], 0.0, 0.0)
    com_x[i_stand:i_crouch + 1] = cx_cr(times[i_stand:i_crouch + 1])[0]
    com_z[i_stand:i_crouch + 1] = cz_cr(times[i_stand:i_crouch + 1])[0]

    # Push-off: monotone cubic Hermite (no quintic counter-dip!) from (com_crouch, v=0) -> (com_to, v=v_to)
    cx_pu_cs = CubicSpline([t_crouch, t_takeoff], [com_crouch[0], com_to[0]], bc_type=((1, 0.0), (1, vx_takeoff)))
    cz_pu_cs = CubicSpline([t_crouch, t_takeoff], [com_crouch[2], com_to[2]], bc_type=((1, 0.0), (1, vz_to)))
    t_pu = times[i_crouch:i_to + 1]
    com_x[i_crouch:i_to + 1] = cx_pu_cs(t_pu)
    com_z[i_crouch:i_to + 1] = cz_pu_cs(t_pu)
    ax_pu = cx_pu_cs(t_pu, 2)
    az_pu = cz_pu_cs(t_pu, 2)

    # Flight: exact ballistic free fall
    tau_fl = times[i_to:i_td + 1] - t_takeoff
    com_x[i_to:i_td + 1] = com_to[0] + vx_takeoff * tau_fl
    com_z[i_to:i_td + 1] = com_to[2] + vz_to * tau_fl - 0.5 * G * tau_fl**2

    # Landing cushioning: immediate braking (a_z = +3.3*G -> ~4.3 BW on contact) so CoM never dips below 0.49 m!
    cx_ab = quintic_boundary(t_td, t_abs_end, com_x_td, vx_takeoff, 0.0, com_abs[0], 0.0, 0.0)
    cz_ab = quintic_boundary(t_td, t_abs_end, com_z_td, vz_td, 3.3 * G, com_abs[2], 0.0, 0.0)
    com_x[i_td:i_abs + 1], _, ax_ab = cx_ab(times[i_td:i_abs + 1])
    com_z[i_td:i_abs + 1], _, az_ab = cz_ab(times[i_td:i_abs + 1])

    cx_re = quintic_boundary(t_abs_end, t_rec_end, com_abs[0], 0.0, 0.0, com_rec_end[0], 0.0, 0.0)
    cz_re = quintic_boundary(t_abs_end, t_rec_end, com_abs[2], 0.0, 0.0, com_rec_end[2], 0.0, 0.0)
    com_x[i_abs:i_rec + 1] = cx_re(times[i_abs:i_rec + 1])[0]
    com_z[i_abs:i_rec + 1] = cz_re(times[i_abs:i_rec + 1])[0]
    com_x[i_rec:] = com_rec_end[0]
    com_z[i_rec:] = com_rec_end[2]

    print(f"Ballistic CoM: to=({com_to[0]:+.3f}, {com_to[2]:.3f}) -> td=({com_x_td:+.3f}, {com_z_td:.3f}) m")
    print(f"  vz_to={vz_to:+.3f} m/s, vz_td={vz_td:+.3f} m/s, apex={com_to[2] + vz_to**2/(2*G):.3f} m")
    print(f"Push-off analytical GRF: min={((az_pu + G)/G).min():.2f} BW, peak={((az_pu + G)/G).max():.2f} BW")
    print(f"Landing  analytical GRF: min={((az_ab + G)/G).min():.2f} BW, peak={((az_ab + G)/G).max():.2f} BW, "
          f"lowest com_z={com_z[i_td:i_abs + 1].min():.3f} m")

    # Solve full-body qpos
    qpos = np.zeros((N, 36))
    q_all = np.zeros((N, 29))
    for i in range(i_stand + 1):
        q_all[i] = q_rest
        qpos[i] = qp_rest

    # Stance IK: crouch + push-off
    t_heel_off = t_takeoff - 0.14
    foot_pitch_to = theta_takeoff + q_to_legs[0] + q_to_legs[1] + q_to_legs[2]
    prev_hk = (q_rest[0], q_rest[3])
    max_to_ik = 0.0
    for i in range(i_stand + 1, i_to + 1):
        t = times[i]
        wp, sp, sr, el = ub_all[i]
        base_q = sym_pose(prev_hk[0], prev_hk[1], 0.0, wp, sp, el, shoulder_roll=sr)
        if t <= t_heel_off:
            q_i, qp_i = solve_stance_legs(
                plant, theta_all[i], base_q, rest_mid_x, (com_x[i], com_z[i]), 0.0, prev_hk, pin_mode="flat"
            )
        else:
            s = smoothstep((t - t_heel_off) / (t_takeoff - t_heel_off))
            fp = s * foot_pitch_to
            ax_i = (1.0 - s) * rest_mid_x + s * rest_toe_x
            q_i, qp_i = solve_stance_legs(
                plant, theta_all[i], base_q, ax_i, (com_x[i], com_z[i]), fp, prev_hk, pin_mode="blend", toe_blend=s
            )
        plant.initialize(qp_i)
        err = float(np.linalg.norm(d.subtree_com[plant.base, [0, 2]] - np.array([com_x[i], com_z[i]])))
        max_to_ik = max(max_to_ik, err)
        q_all[i], qpos[i] = q_i, qp_i
        prev_hk = (q_i[0], q_i[3])

    # Stance IK: landing + recovery
    wp_td, sp_td, sr_td, el_td = ub_all[i_td]
    base_td = sym_pose(q_td_legs[0], q_td_legs[1], q_td_legs[2], wp_td, sp_td, el_td, shoulder_roll=sr_td)
    q_td_ex, qp_td_ex = solve_stance_legs(
        plant, theta_td, base_td, td_mid_x, (com_x[i_td], com_z[i_td]), 0.0, (q_td_legs[0], q_td_legs[1]), pin_mode="flat"
    )
    q_all[i_td], qpos[i_td] = q_td_ex, qp_td_ex
    prev_hk = (q_td_ex[0], q_td_ex[3])
    max_ld_ik = 0.0
    for i in range(i_td + 1, i_rec + 1):
        wp, sp, sr, el = ub_all[i]
        base_q = sym_pose(prev_hk[0], prev_hk[1], 0.0, wp, sp, el, shoulder_roll=sr)
        q_i, qp_i = solve_stance_legs(
            plant, theta_all[i], base_q, td_mid_x, (com_x[i], com_z[i]), 0.0, prev_hk, pin_mode="flat"
        )
        plant.initialize(qp_i)
        err = float(np.linalg.norm(d.subtree_com[plant.base, [0, 2]] - np.array([com_x[i], com_z[i]])))
        max_ld_ik = max(max_ld_ik, err)
        q_all[i], qpos[i] = q_i, qp_i
        prev_hk = (q_i[0], q_i[3])

    qp_end = anchor_pelvis(plant, -2.0 * np.pi, q_rest, td_mid_x, pin_mode="flat")
    for i in range(i_rec, N):
        q_all[i] = q_rest
        qpos[i] = qp_end

    print(f"Stance IK CoM error: takeoff max={100*max_to_ik:.2f} cm, landing max={100*max_ld_ik:.2f} cm")

    # Flight legs: smooth PCHIP from exact takeoff legs -> tuck -> exact touchdown legs
    p_hp_fl = PchipInterpolator(fl_t, [q_all[i_to, 0], q_all[i_to, 0] - 0.05, q_tuck_legs[0], q_tuck_legs[0], q_all[i_td, 0]])
    p_kn_fl = PchipInterpolator(fl_t, [q_all[i_to, 3], q_all[i_to, 3] + 0.05, q_tuck_legs[1], q_tuck_legs[1], q_all[i_td, 3]])
    p_ak_fl = PchipInterpolator(fl_t, [q_all[i_to, 4], q_all[i_to, 4], q_tuck_legs[2], q_tuck_legs[2], q_all[i_td, 4]])
    for k, i in enumerate(range(i_to, i_td + 1)):
        wp, sp, sr, el = ub_all[i]
        q_fl[k] = sym_pose(float(p_hp_fl(t_fl[k])), float(p_kn_fl(t_fl[k])), float(p_ak_fl(t_fl[k])),
                           wp, sp, el, shoulder_roll=sr)
        if i_to < i < i_td:
            q_all[i] = q_fl[k]

    # Re-solve exact angular momentum conservation with final flight legs!
    dq_fl = np.gradient(q_fl, DT, axis=0)
    for k in range(len(t_fl)):
        I_fl[k], Lint_fl[k] = centroidal_y(plant, q_fl[k], dq_fl[k])
    inv_I = 1.0 / I_fl
    L_y_star = (dtheta_fl + np.trapz(Lint_fl * inv_I, dx=DT)) / np.trapz(inv_I, dx=DT)
    omega_fl = (L_y_star - Lint_fl) / I_fl
    theta_fl[0] = theta_takeoff
    for k in range(1, len(t_fl)):
        theta_fl[k] = theta_fl[k - 1] + 0.5 * (omega_fl[k - 1] + omega_fl[k]) * DT
    theta_fl[-1] = theta_td
    theta_all[i_to:i_td + 1] = theta_fl

    # Place exact ballistic flight pelvis positions
    for i in range(i_to + 1, i_td):
        qpos[i] = com_pelvis(plant, theta_all[i], q_all[i], (com_x[i], com_z[i]))

    # --- AUDIT ---
    soles_z = np.empty((N, 2, 4))
    contact = np.zeros((N, 2), dtype=bool)
    self_cols = 0
    for i in range(N):
        plant.initialize(qpos[i])
        s = plant.bottom()
        soles_z[i] = s[..., 2]
        contact[i] = s[..., 2].min(axis=1) < 0.004
        for c in d.contact:
            if c.dist < -1e-5 and plant.floor not in c.geom:
                self_cols += 1

    sweep_ok = passes_sweep(robot_nof, qpos[:, 7:], 8)
    fl_inner = soles_z[i_to + 1:i_td].min(axis=(1, 2))
    print(f"Flight L_y* = {L_y_star:.3f} N*m*s | I_yy: to={I_fl[0]:.2f}, tuck={I_fl.min():.2f}, td={I_fl[-1]:.2f}")
    print(f"  omega_y: to={omega_fl[0]:.2f}, peak_tuck={omega_fl.min():.2f}, td={omega_fl[-1]:.2f} rad/s")
    print(f"Flight sole clearance: min_inner={100*fl_inner.min():.2f} cm, peak={100*fl_inner.max():.1f} cm; min sole overall={1000*soles_z.min():.2f} mm")
    print(f"Self-collisions: frames={self_cols}, 8x sweep clean (floor-free Robot)={sweep_ok}")
    print(f"Horizontal travel: pelvis_x {qpos[0, 0]:+.3f} -> {qpos[-1, 0]:+.3f} m")

    qvel = np.zeros((N, 35))
    for i in range(N):
        j, k = max(0, i - 1), min(N - 1, i + 1)
        mj.mj_differentiatePos(m, qvel[i], times[k] - times[j], qpos[j], qpos[k])

    com_meas = np.empty((N, 3))
    angmom_meas = np.empty((N, 3))
    for i in range(N):
        plant.initialize(qpos[i], qvel[i])
        mj.mj_subtreeVel(m, d)
        com_meas[i] = d.subtree_com[plant.base]
        angmom_meas[i] = d.subtree_angmom[plant.base]
    # Pure interior flight CoM acc (exclude boundary frames touching stance)
    com_acc_fl = np.diff(com_meas[i_to + 1:i_td], n=2, axis=0) / (DT * DT)
    print(f"Direct interior flight kinematics check:")
    print(f"  CoM acc z: mean={com_acc_fl[:, 2].mean():.4f} m/s^2 (exact -9.8100), std={com_acc_fl[:, 2].std():.4f}")
    print(f"  CoM acc x: mean={com_acc_fl[:, 0].mean():.4f} m/s^2 (exact  0.0000), std={com_acc_fl[:, 0].std():.4f}")
    Ly_fl_meas = angmom_meas[i_to + 2:i_td - 1, 1]
    print(f"  Centroidal L_y: mean={Ly_fl_meas.mean():.3f} (target {L_y_star:.3f}), std={Ly_fl_meas.std():.3f} N*m*s")

    spd_ratio = np.abs(qvel[:, 6:]).max(axis=0) / URDF_SPEED
    print("Top 5 joints by peak speed / URDF_SPEED:")
    for j in np.argsort(-spd_ratio)[:5]:
        print(f"  {plant.names[j]:22s}: {np.abs(qvel[:, 6 + j]).max():5.2f} / {URDF_SPEED[j]:4.1f} rad/s ({100*spd_ratio[j]:.1f}%)")

    out_npz = OUT_DIR / "reference.npz"
    np.savez(
        out_npz,
        fps=np.float64(FPS),
        time=times,
        qpos=qpos,
        qvel=qvel,
        contact=contact,
        dance_start=np.float64(t_stand),
        dance_end=np.float64(t_rec_end),
        beats=np.array([], dtype=float),
        source_time=np.full(N, np.nan),
        joint_names=np.array(plant.names),
        flight_window=np.array([t_takeoff, t_td]),
        L_y_star=np.float64(L_y_star),
        vz_takeoff=np.float64(vz_to),
    )
    print(f"Wrote {out_npz}: {N} frames ({t_total:.2f} s)")

    sheet_path = OUT_DIR / "ref_sheet.jpg"
    render_sheet(plant, qpos, times, sheet_path)
    print(f"Wrote {sheet_path}")
    return dict(times=times, qpos=qpos, qvel=qvel, contact=contact)


if __name__ == "__main__":
    build_backflip()
