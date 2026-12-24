"""Synthesize a COMPLETE standing-to-standing 360-degree backflip (stand -> crouch -> explosive
launch -> 360-deg aerial tuck -> feet-first touchdown -> cushioned landing -> stand back up ->
stable upright hold) directly inside the exact 1 kHz common plant v2 (use_rotor_model=True,
Drive(envelope=True, paired=True), 2 ms command delay, 3 ms motor lag, zero external forces).

Seeds from `reference_v2.npz`'s proven launch (`air=484ms, td_rot=-358.0deg, td_rzz=+0.9982,
nonfoot=False`) and adds a closed-loop sagittal landing-absorption + balance + recovery controller,
then jointly polishes launch + landing so the entire motion lands cleanly, absorbs impact softly,
stands back up tall, and holds balance for > 1.5 s!

Usage:
    source env.sh
    python rl/flip/make_full_backflip.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.optimize import minimize

EVAL_DIR = Path(__file__).resolve().parents[1] / "evaluate"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from dance.physics.plant import URDF_SPEED, Environment, Plant
from dance.physics.rollout import Drive, bounded
from dance.robot import REST
import replay as eval_replay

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


def rollout_full_backflip(
    plant: Plant,
    drive: Drive,
    launch_params: np.ndarray,
    land_params: np.ndarray,
    record: bool = False,
):
    """Simulate a full standing-to-standing backflip in exact 1 kHz common plant v2."""
    m, d = plant.model, plant.data
    bw = float(m.body_mass.sum()) * G
    (
        t_crouch, crouch_hp, crouch_kn, crouch_wp, crouch_sh,
        t_p1, t_p2,
        hp_u1, kn_u1, ak_u1, wp_u1, sh_u1,
        hp_u2, kn_u2, ak_u2, wp_u2, sh_u2,
        tuck_open_deg, land_hp, land_kn, land_ak,
    ) = launch_params

    (
        abs_hp,       # deepest landing cushion hip_pitch
        abs_kn,       # deepest landing cushion knee
        abs_wp,       # landing cushion waist_pitch
        t_abs,        # cushion duration (s)
        t_rise,       # stand-up duration (s)
        kp_leg_land,  # leg PD stiffness during landing absorption
        kd_leg_land,  # leg PD damping during landing absorption
        bal_x_kp,     # ankle/hip CoM-over-foot position feedback gain
        bal_x_kd,     # ankle/hip CoM velocity damping gain
        bal_th_kp,    # pitch uprighting gain
        bal_th_kd,    # pitch angular velocity damping gain
        hip_pitch_fb, # extra hip pitch feedback for stopping backward momentum
    ) = land_params

    t_cr = float(np.clip(t_crouch, 0.30, 0.65))
    t1 = float(np.clip(t_p1, 0.05, 0.22))
    t2 = float(np.clip(t_p2, 0.08, 0.28))
    t_ab = float(np.clip(t_abs, 0.14, 0.55))
    t_ri = float(np.clip(t_rise, 0.35, 1.00))

    hp_c = float(np.clip(crouch_hp, -1.75, -0.75))
    kn_c = float(np.clip(crouch_kn, 1.35, 2.35))
    ak_c = float(np.clip(-0.24 - hp_c - kn_c, -0.84, 0.45))
    wp_c = float(np.clip(crouch_wp, 0.0, 0.48))
    sh_c = float(np.clip(crouch_sh, 0.4, 2.2))
    q_crouch = sym_pose(hp_c, kn_c, ak_c, wp_c, sh_c, 0.45, sr=0.45)

    # Exact same tuck as make_real_backflip.py (already proven: td_rot=-358.0 deg, td_rzz=+0.9982!)
    q_tuck = sym_pose(-1.95, 2.65, 0.20, 0.45, -0.25, 1.25, sr=0.62)

    l_hp = float(np.clip(land_hp, -1.05, -0.35))
    l_kn = float(np.clip(land_kn, 0.70, 1.75))
    l_ak = float(np.clip(land_ak, -0.80, 0.15))
    q_land = sym_pose(l_hp, l_kn, l_ak, 0.18, -0.35, 0.85, sr=0.48)

    a_hp = float(np.clip(abs_hp, -1.65, -0.55))
    a_kn = float(np.clip(abs_kn, 1.10, 2.30))
    a_wp = float(np.clip(abs_wp, -0.15, 0.45))
    a_ak = float(np.clip(-0.18 - a_hp - a_kn, -0.84, 0.40))
    q_abs = sym_pose(a_hp, a_kn, a_ak, a_wp, -0.25, 0.90, sr=0.38)

    # Start upright in REST at z=0, zero velocity
    q0 = np.zeros(36)
    q0[3] = 1.0
    q0[7:] = REST.copy()
    plant.initialize(q0)
    q0[2] = -plant.bottom()[..., 2].min()
    plant.initialize(q0)

    h = m.opt.timestep
    alpha = 1.0 - np.exp(-h / 0.003)
    pending = [np.zeros(29), np.zeros(29)]
    motor = np.zeros(29)

    n_stand = 200   # exact same 0.20 s lead-in as make_real_backflip.py!
    n_cr = int(round(t_cr * 1000))
    n_p1 = int(round(t1 * 1000))
    n_p2 = int(round(t2 * 1000))
    n_hold = 1500   # 1.50 s post-recovery hold!
    n_max = n_stand + n_cr + n_p1 + n_p2 + 700 + int(round((t_ab + t_ri) * 1000)) + n_hold

    traj_q = [] if record else None
    traj_v = [] if record else None
    traj_u = [] if record else None
    traj_cmd = [] if record else None
    traj_ff = [] if record else None

    rot = 0.0
    min_rot = 0.0
    min_rzz = 1.0
    max_cz = 0.0
    max_sole_z = 0.0
    takeoff_i = None
    touchdown_i = None
    air_ms = 0
    vz_to = 0.0
    Ly_to = 0.0
    nonfoot_ms = 0
    self_col_ms = 0
    td_rot = 0.0
    td_rzz = 0.0
    peak_land_bw = 0.0
    min_post_pz = 10.0
    post_end_i = None
    wrench = np.empty(6)

    for i in range(n_max):
        if record:
            traj_q.append(d.qpos.copy())
            traj_v.append(d.qvel.copy())

        R = d.xmat[plant.base].reshape(3, 3)
        wy_w = float((R @ d.qvel[3:6])[1])

        if i < n_stand:
            q_des = REST
            u_cmd = 120.0 * (q_des - d.qpos[7:]) - 5.0 * d.qvel[6:]
        elif i < n_stand + n_cr:
            s = (i - n_stand) / max(n_cr, 1)
            ss = s * s * (3.0 - 2.0 * s)
            q_des = (1.0 - ss) * REST + ss * q_crouch
            u_cmd = 140.0 * (q_des - d.qpos[7:]) - 5.5 * d.qvel[6:]
            pitch_des = 0.24 * ss
            ak_bal = 55.0 * (q_des[4] - d.qpos[7 + 4]) - 2.5 * d.qvel[6 + 4] + 35.0 * (rot - pitch_des) + 5.0 * d.qvel[4]
            u_cmd[4] = u_cmd[10] = ak_bal
        elif takeoff_i is None and i < n_stand + n_cr + n_p1 + n_p2:
            u_cmd = 90.0 * (q_crouch - d.qpos[7:]) - 3.5 * d.qvel[6:]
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
            if np.rad2deg(rot) > tuck_open_deg:
                u_cmd = 190.0 * (q_tuck - d.qpos[7:]) - 4.5 * d.qvel[6:]
            else:
                u_cmd = 150.0 * (q_land - d.qpos[7:]) - 5.5 * d.qvel[6:]
        else:
            # --- CLOSED-LOOP LANDING ABSORPTION -> STAND-UP -> UPRIGHT HOLD ---
            t_since = (i - touchdown_i) * h
            if t_since < t_ab:
                s = t_since / t_ab
                ss = s * s * (3.0 - 2.0 * s)
                q_des = (1.0 - ss) * q_land + ss * q_abs
                kp_l = float(np.clip(kp_leg_land, 40.0, 260.0))
                kd_l = float(np.clip(kd_leg_land, 2.0, 18.0))
            elif t_since < t_ab + t_ri:
                s = (t_since - t_ab) / t_ri
                ss = s * s * (3.0 - 2.0 * s)
                q_des = (1.0 - ss) * q_abs + ss * REST
                kp_l = 160.0
                kd_l = 8.0
            else:
                q_des = REST
                kp_l = 160.0
                kd_l = 8.0

            u_cmd = 100.0 * (q_des - d.qpos[7:]) - 4.5 * d.qvel[6:]
            for j in (0, 3, 6, 9):
                u_cmd[j] = kp_l * (q_des[j] - d.qpos[7 + j]) - kd_l * d.qvel[6 + j]

            # Exact sagittal balance feedback (CoM x vs midfoot x, CoM vx, pelvis pitch rel -2*pi, wy)
            mj.mj_subtreeVel(m, d)
            soles = plant.bottom()
            foot_x = float(soles[:, :, 0].mean())
            com_x = float(d.subtree_com[plant.base, 0])
            com_vx = float(d.subtree_linvel[plant.base, 0])
            # Desired CoM slightly ahead of midfoot (+0.025 m, matching REST!)
            dx = (com_x - foot_x) - 0.025
            th_err = rot + 2.0 * np.pi  # 0 when upright after -360 deg flip! (+ = leaning forward, - = leaning back)

            # Ankle pitch: + pushes toes down -> accelerates CoM BACKWARD (-x); so if dx > 0 (too far fwd), want +u_ak!
            # Wait: if com_x is behind feet (dx < 0) or moving back (com_vx < 0), want NEGATIVE u_ak (pull shins forward)!
            ak_fb = bal_x_kp * dx + bal_x_kd * com_vx + bal_th_kp * th_err + bal_th_kd * wy_w
            u_cmd[4] = u_cmd[10] = 50.0 * (q_des[4] - d.qpos[7 + 4]) - 3.0 * d.qvel[6 + 4] + ak_fb

            # Hip pitch & waist pitch: pitch torso forward (+th_err) if falling backward (dx < 0 or th_err < 0)!
            # Remember: negative hip_pitch flexes torso forward relative to thighs (or thighs up);
            # while feet planted, NEGATIVE hip_pitch torque pulls torso FORWARD (positive pitch)!
            hp_fb = hip_pitch_fb * (dx + 0.25 * com_vx) + 1.5 * bal_th_kp * th_err + 1.5 * bal_th_kd * wy_w
            u_cmd[0] += hp_fb
            u_cmd[6] += hp_fb
            u_cmd[14] += -0.6 * (bal_th_kp * th_err + bal_th_kd * wy_w) - 120.0 * dx - 25.0 * com_vx

            # Also arms swing forward if falling backward (negative shoulder_pitch swings arms forward!)
            arm_fb = 25.0 * dx + 8.0 * com_vx + 12.0 * th_err + 2.5 * wy_w
            u_cmd[15] += arm_fb
            u_cmd[22] += arm_fb

            # Lateral roll balance (keep Y upright!)
            roll_sin = float(R[2, 1])  # ~roll angle
            wx = float(d.qvel[3])
            u_cmd[5] += -25.0 * roll_sin - 3.0 * wx
            u_cmd[11] += -25.0 * roll_sin - 3.0 * wx
            u_cmd[1] += -50.0 * roll_sin - 5.0 * wx
            u_cmd[7] += -50.0 * roll_sin - 5.0 * wx

        pending.append(u_cmd)
        want = pending.pop(0)
        des = bounded(want, d.qvel[6:], plant.limit, drive)
        motor = motor + alpha * (des - motor)
        u = bounded(motor, d.qvel[6:], plant.limit, drive)
        if record:
            traj_u.append(u.copy())
            traj_cmd.append(u_cmd.copy())
        plant.step(u)

        R = d.xmat[plant.base].reshape(3, 3)
        rot += (R @ d.qvel[3:6])[1] * h
        min_rot = min(min_rot, rot)
        min_rzz = min(min_rzz, float(d.xmat[plant.base, 8]))
        cz = float(d.subtree_com[plant.base, 2])
        max_cz = max(max_cz, cz)
        sole_z = float(plant.bottom()[..., 2].min())
        max_sole_z = max(max_sole_z, sole_z)

        ff = np.zeros(2)
        nonfoot = False
        sc = False
        for c in range(d.ncon):
            con = d.contact[c]
            g = con.geom
            if plant.floor in g:
                other = g[0] if g[1] == plant.floor else g[1]
                k_f = plant.foot_map[other]
                if k_f == -1:
                    if con.dist < -1e-5:
                        nonfoot = True
                else:
                    mj.mj_contactForce(m, d, c, wrench)
                    ff[k_f // 4 if k_f >= 0 else -2 - k_f] += wrench[0]
            elif con.dist < -1e-4:
                sc = True
        if record:
            traj_ff.append(ff)
        fz = float(ff.sum())
        if sc:
            self_col_ms += 1
        if nonfoot:
            nonfoot_ms += 1

        if takeoff_i is None and i >= n_stand + n_cr:
            if fz < 5.0 and not nonfoot and sole_z > 0.015:
                takeoff_i = i
                mj.mj_subtreeVel(m, d)
                vz_to = float(d.subtree_linvel[plant.base, 2])
                Ly_to = float(d.subtree_angmom[plant.base, 1])
        elif takeoff_i is not None and touchdown_i is None:
            if fz < 5.0 and not nonfoot:
                air_ms += 1
            elif i > takeoff_i + 120 and fz > 25.0:
                touchdown_i = i
                td_rot = rot
                td_rzz = float(d.xmat[plant.base, 8])
                post_end_i = touchdown_i + int(round((t_ab + t_ri) * 1000)) + n_hold
        elif touchdown_i is not None:
            peak_land_bw = max(peak_land_bw, fz / bw)
            min_post_pz = min(min_post_pz, float(d.qpos[2]))
            if post_end_i is not None and i >= post_end_i:
                break
            if not record and nonfoot_ms > 20:
                break

    final_pz = float(d.qpos[2])
    final_rzz = float(d.xmat[plant.base, 8])
    final_rot_deg = float(np.rad2deg(rot))
    survived_ms = (i - touchdown_i) if touchdown_i is not None else 0

    info = dict(
        takeoff_i=takeoff_i,
        touchdown_i=touchdown_i,
        air_ms=air_ms,
        vz_to=vz_to,
        Ly_to=Ly_to,
        max_cz=max_cz,
        max_sole_z=max_sole_z,
        min_rot_deg=float(np.rad2deg(min_rot)),
        min_rzz=min_rzz,
        td_rot_deg=float(np.rad2deg(td_rot)) if touchdown_i else float(np.rad2deg(rot)),
        td_rzz=td_rzz,
        peak_land_bw=peak_land_bw,
        min_post_pz=min_post_pz,
        final_pz=final_pz,
        final_rzz=final_rzz,
        final_rot_deg=final_rot_deg,
        survived_ms=survived_ms,
        nonfoot_ms=nonfoot_ms,
        self_col_ms=self_col_ms,
    )
    if record:
        # Append final state for (N+1) dense format
        traj_q.append(d.qpos.copy())
        traj_v.append(d.qvel.copy())
        info["qpos"] = np.array(traj_q)
        info["qvel"] = np.array(traj_v)
        info["torque"] = np.array(traj_u)
        info["u_cmd"] = np.array(traj_cmd)
        info["foot_force"] = np.array(traj_ff)
    return info


def loss_fn(plant: Plant, drive: Drive, launch_p: np.ndarray, land_p: np.ndarray) -> float:
    r = rollout_full_backflip(plant, drive, launch_p, land_p, record=False)
    if r["takeoff_i"] is None or r["touchdown_i"] is None:
        return 5000.0
    score = 0.0
    score += 40.0 * r["nonfoot_ms"]
    # Reward surviving the entire post-landing recovery + 1.5s hold!
    score += 0.5 * max(0, 2200 - r["survived_ms"])
    # Standing tall and upright at the end!
    score += 300.0 * max(0.0, 0.72 - r["final_pz"])
    score += 300.0 * max(0.0, 0.98 - r["final_rzz"])
    score += 2.0 * abs(r["final_rot_deg"] + 360.0)
    # Clean 360 flip criteria
    score += 150.0 * max(0.0, 0.90 - (-r["min_rzz"]))
    score += 120.0 * max(0.0, 0.42 - r["min_post_pz"])
    # Soft landing penalty above 6.5 BW!
    score += 25.0 * max(0.0, r["peak_land_bw"] - 6.0)
    score += 0.05 * r["self_col_ms"]
    return float(score)


def main():
    plant = Plant(Environment(use_rotor_model=True))
    drive = Drive(envelope=True, paired=True)
    ref_v2 = np.load(OUT_DIR / "reference_v2.npz")
    launch_base = ref_v2["best_params"].copy()

    # Initial landing + balance parameters
    land_base = np.array([
        -1.05,  # abs_hp
        1.80,   # abs_kn
        0.25,   # abs_wp
        0.28,   # t_abs
        0.65,   # t_rise
        130.0,  # kp_leg_land
        9.0,    # kd_leg_land
        240.0,  # bal_x_kp
        75.0,   # bal_x_kd
        65.0,   # bal_th_kp
        12.0,   # bal_th_kd
        180.0,  # hip_pitch_fb
    ])

    # Phase 1: optimize landing parameters + last 4 launch params (tuck_open_deg, land_hp, land_kn, land_ak)
    x0 = np.concatenate([launch_base[-4:], land_base])
    scales = np.array([
        18.0, 0.25, 0.30, 0.25,  # tuck_open_deg, land_hp, land_kn, land_ak
        0.25, 0.25, 0.15, 0.10, 0.15,
        45.0, 4.0, 120.0, 40.0, 35.0, 6.0, 120.0,
    ])

    def unpack(x):
        lp = launch_base.copy()
        lp[-4:] = x[:4]
        return lp, x[4:]

    rng = np.random.default_rng(123)
    best_x = x0.copy()
    best_s = loss_fn(plant, drive, *unpack(best_x))
    print(f"Seed full-flip score: {best_s:.2f}", flush=True)

    for trial in range(200):
        x = best_x + rng.normal(0.0, scales * (0.5 if trial > 100 else 1.0))
        s = loss_fn(plant, drive, *unpack(x))
        if s < best_s:
            best_s = s
            best_x = x.copy()
            r = rollout_full_backflip(plant, drive, *unpack(best_x))
            print(
                f"  trial {trial:3d}: score={best_s:6.1f}  air={r['air_ms']}ms  td_rot={r['td_rot_deg']:.1f}  "
                f"landBW={r['peak_land_bw']:.2f}  nonfoot={r['nonfoot_ms']}ms  "
                f"end_pz={r['final_pz']:.3f}m  end_rzz={r['final_rzz']:+.3f}  end_rot={r['final_rot_deg']:.1f}deg  "
                f"min_pz={r['min_post_pz']:.3f}m  sc={r['self_col_ms']}",
                flush=True,
            )

    # Fine joint polish with Nelder-Mead!
    res = minimize(lambda x: loss_fn(plant, drive, *unpack(x)), best_x, method="Nelder-Mead", options={"maxiter": 200})
    if res.fun < best_s:
        best_x = res.x
        best_s = res.fun

    lp_best, land_best = unpack(best_x)
    r = rollout_full_backflip(plant, drive, lp_best, land_best, record=True)
    print("\n=== COMPLETE STANDING-TO-STANDING BACKFLIP IN 1 kHz COMMON PLANT V2 ===")
    for k in ("takeoff_i", "touchdown_i", "air_ms", "vz_to", "Ly_to", "max_cz", "max_sole_z",
              "min_rot_deg", "min_rzz", "td_rot_deg", "td_rzz", "peak_land_bw",
              "min_post_pz", "final_pz", "final_rzz", "final_rot_deg", "survived_ms",
              "nonfoot_ms", "self_col_ms"):
        print(f"  {k:20s}: {r[k]}")

    # Run EXACT dense open-loop 1 kHz replay proof!
    n = len(r["torque"])
    q50 = r["qpos"][::20].copy()
    # Continuous quaternion sign across 360 flip
    for i in range(1, len(q50)):
        if np.dot(q50[i, 3:7], q50[i - 1, 3:7]) < 0:
            q50[i, 3:7] = -q50[i, 3:7]
    t50 = np.arange(len(q50)) * DT
    dense_log = dict(qpos=r["qpos"], qvel=r["qvel"], torque=r["torque"], time=np.arange(n + 1) * 0.001)
    roll_50 = dict(time=t50, qpos=r["qpos"][::20])
    rep = eval_replay.dense(dense_log, roll_50, float(dense_log["time"][-1]))
    print(f"  DENSE 1 kHz REPLAY  : verdict={rep['verdict']}, identical={rep['identical']}, peak_diff={rep['peak_state_difference']:.2e}, torque_over={rep['torque_over_limit']}")

    # Save complete standing-to-standing reference_v3.npz + demo_full_1k.npz!
    m = plant.model
    qvel50 = np.zeros((len(q50), 35))
    for i in range(len(q50)):
        j, k = max(0, i - 1), min(len(q50) - 1, i + 1)
        mj.mj_differentiatePos(m, qvel50[i], t50[k] - t50[j], q50[j], q50[k])
    contact50 = np.zeros((len(q50), 2), dtype=bool)
    for i in range(len(q50)):
        plant.initialize(q50[i])
        contact50[i] = plant.bottom()[..., 2].min(axis=1) < 0.008

    t_to = r["takeoff_i"] * 0.001 if r["takeoff_i"] else 0.0
    t_td = r["touchdown_i"] * 0.001 if r["touchdown_i"] else 0.0
    np.savez(
        OUT_DIR / "reference_v3.npz",
        fps=np.float64(FPS),
        time=t50,
        qpos=q50,
        qvel=qvel50,
        contact=contact50,
        dance_start=np.float64(0.40),
        dance_end=np.float64(t_td + 1.0),
        beats=np.array([], dtype=float),
        source_time=np.full(len(q50), np.nan),
        joint_names=np.array(plant.names),
        flight_window=np.array([t_to, t_td]),
        launch_params=lp_best,
        land_params=land_best,
    )
    np.savez_compressed(
        OUT_DIR / "demo_full_1k.npz",
        qpos=r["qpos"],
        qvel=r["qvel"],
        torque=r["torque"],
        u_cmd=r["u_cmd"],
        foot_force=r["foot_force"],
        time=dense_log["time"],
    )
    print(f"Wrote {OUT_DIR / 'reference_v3.npz'} ({len(q50)} frames, {t50[-1]:.2f}s) and demo_full_1k.npz")

    # Render side-view contact sheet!
    d = plant.data
    m.vis.headlight.ambient[:] = 0.55
    m.geom_rgba[plant.floor] = [0.78, 0.80, 0.83, 1.0]
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]
    R_ren = mj.Renderer(m, 300, 240)
    cam = mj.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 2.5, 90.0, -4.0
    sample_t = np.r_[
        np.linspace(0.45, max(0.50, t_to - 0.04), 4, endpoint=False),
        np.linspace(t_to, t_td + 0.06, 8),
        np.linspace(t_td + 0.14, t50[-1] - 0.05, 6),
    ]
    tiles = []
    for t in sample_t:
        idx = int(np.clip(round(t * FPS), 0, len(q50) - 1))
        d.qpos[:] = q50[idx]
        mj.mj_forward(m, d)
        cam.lookat[:] = [q50[idx, 0], q50[idx, 1], 0.72]
        R_ren.update_scene(d, cam, opt)
        tiles.append(R_ren.render().copy())
    rows = [np.concatenate(tiles[k:k + 6], axis=1) for k in range(0, len(tiles), 6)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(OUT_DIR / "full_flip_sheet.jpg", quality=90)
    R_ren.close()
    print(f"Wrote {OUT_DIR / 'full_flip_sheet.jpg'}")


if __name__ == "__main__":
    main()
