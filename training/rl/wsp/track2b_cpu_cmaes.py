"""Track 2B: Pure-NumPy Direct 1 kHz Common-Plant-v2 Sep-CMA-ES Optimizing Frozen Dance J Objective.

Runs on the CPU in .venv, in the same 1 kHz simulator that does the scoring.
Evaluates each candidate u through exact 1 kHz common plant v2 (matching policy_runner.rollout
bit-for-bit) and optimizes a smooth surrogate tightly aligned with score_checkpoint.py's J:
  - Survival (complete, no fall, no stumble sink_cm/tip_deg)
  - Peak 1 kHz foot landing force <= 6.5 BW (target <= 5.8 BW)
  - Zero missed steps + smooth worst_step lift ratio shaping
  - Foot lift, joint tracking fidelity, buzz, drift, self-contact
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

WSP_DIR = Path(__file__).resolve().parent
RL_DIR = WSP_DIR.parent
ROOT_DIR = RL_DIR.parent
for p in (str(ROOT_DIR), str(RL_DIR / "train"), str(RL_DIR / "evaluate"), str(WSP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dance.physics.plant import Environment, Plant
from dance.physics.rollout import Drive, bounded
from np_wsp import NumpySepCMAES, NumpyWSPActor

_D_CACHE: dict[str, Any] = {}


def _init_worker(spec_path: str, policy_json_path: str, ref_path: str):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    spec = {k: v for k, v in np.load(spec_path).items()}
    meta = json.loads(Path(policy_json_path).read_text())
    ref = dict(np.load(ref_path, allow_pickle=True))

    plant = Plant(Environment(use_rotor_model=True))
    m = plant.model
    q_ref = np.asarray(ref["qpos"], float)
    hz = float(meta["policy_hz"])
    dq_ref = np.gradient(q_ref[:, 7:], 1.0 / hz, axis=0)

    d = mj.MjData(m)
    anchor_id = m.body(meta["anchor_body"]).id
    pelvis_id = m.body("pelvis").id
    l_id = m.body("left_ankle_roll_link").id
    r_id = m.body("right_ankle_roll_link").id
    T = len(q_ref)
    anchor_p = np.empty((T, 3))
    anchor_r = np.empty((T, 3, 3))
    ref_sole = np.empty((T, 2))
    pel_z = np.empty(T)
    ank_z = np.empty((T, 2))
    for i in range(T):
        d.qpos[:] = q_ref[i]
        mj.mj_kinematics(m, d)
        anchor_p[i] = d.xpos[anchor_id]
        anchor_r[i] = d.xmat[anchor_id].reshape(3, 3)
        pel_z[i] = d.xpos[pelvis_id, 2]
        ank_z[i] = [d.xpos[l_id, 2], d.xpos[r_id, 2]]
        plant.set(q_ref[i])
        ref_sole[i] = plant.bottom()[..., 2].min(1)

    has_preview = any(t["name"] == "preview" for t in meta["observation"])
    ahead = None
    if has_preview:
        v = np.gradient(q_ref[:, :3], 1.0 / hz, axis=0)
        yaw = np.arctan2(anchor_r[:, 1, 0], anchor_r[:, 0, 0])
        cs, sn = np.cos(yaw), np.sin(yaw)
        ahead = np.c_[q_ref[:, 7:], pel_z, cs * v[:, 0] + sn * v[:, 1], cs * v[:, 1] - sn * v[:, 0], ank_z]

    # Precompute exact reference step peaks matching score_checkpoint.py!
    ref_sole_clean = ref_sole.copy()
    acc_path = RL_DIR / "train/accepted_steps.json"
    if acc_path.exists():
        move_name = Path(ref_path).resolve().parent.name
        for t_acc, k_acc in json.loads(acc_path.read_text()).get(move_name, {}).get("steps", []):
            ref_sole_clean[int((t_acc - 0.3) * 50):int((t_acc + 0.3) * 50), "LR".index(k_acc)] = 0.0
    step_peaks = []
    for k in (0, 1):
        for i_pk in find_peaks(ref_sole_clean[:, k], height=0.05, distance=8)[0]:
            step_peaks.append((int(i_pk), int(k), float(ref_sole_clean[i_pk, k])))

    ds = int(round(float(ref["dance_start"]) * 50.0))
    de = int(round(float(ref["dance_end"]) * 50.0))
    ref_lift_95 = float(np.percentile(ref_sole[ds:de], 95, axis=0).mean())
    sos8 = butter(4, 8, fs=50, output="sos")

    # Precompute exact stumble.py reference CoM height & torso xmat[2] (projected gravity)
    ref_com_z = np.empty(T)
    ref_xmat2 = np.empty((T, 3))
    for i in range(T):
        plant.set(q_ref[i])
        ref_com_z[i] = plant.data.subtree_com[1][2]
        ref_xmat2[i] = plant.data.body("torso_link").xmat.reshape(3, 3)[2]

    _D_CACHE.update(
        spec=spec, meta=meta, ref=ref, plant=plant, q_ref=q_ref, dq_ref=dq_ref,
        anchor_p=anchor_p, anchor_r=anchor_r, ahead=ahead, ref_sole=ref_sole,
        step_peaks=step_peaks, ds=ds, de=de, ref_lift_95=ref_lift_95, sos8=sos8,
        ref_com_z=ref_com_z, ref_xmat2=ref_xmat2,
        kp=np.array(meta["kp"], float), kd=np.array(meta["kd"], float),
        action_offset=np.array(meta["action_offset"], float),
        action_scale=np.array(meta["action_scale"], float),
        default_q=np.array(meta["default_joint_pos"], float),
        effort_limit=np.array(meta["effort_limit"], float),
        obs_order=[t["name"] for t in meta["observation"]],
        preview_frames=meta.get("preview_frames", [5, 10, 20]),
        state_est=bool(meta.get("state_estimation", False)),
    )


def _eval_dance_candidate(args_tuple: tuple[int, np.ndarray, dict[str, float]]) -> tuple[int, float, dict[str, float]]:
    idx, u, w_cfg = args_tuple
    c = _D_CACHE
    actor = NumpyWSPActor(c["spec"], u)
    plant = c["plant"]
    m, d = plant.model, plant.data
    drive = Drive(envelope=True, paired=True)
    q_ref, dq_ref = c["q_ref"], c["dq_ref"]
    T = len(q_ref)
    sub = round(1.0 / 50.0 / m.opt.timestep)
    h = m.opt.timestep

    plant.initialize(q_ref[0])
    alpha = 1.0 - math.exp(-h / 0.003)
    pending = [np.zeros(29)] * round(0.002 / h)
    motor = np.zeros(29)
    n = (T - 1) * sub + 1

    anchor_id = m.body(c["meta"]["anchor_body"]).id
    d_kin = mj.MjData(m)
    at = np.array([0.04525, 0.0, -0.08339])
    last_a = np.zeros(29, dtype=np.float64)
    target = q_ref[0, 7:].copy()
    wrench = np.empty(6)
    R_mat = np.empty(9)

    kp, kd = c["kp"], c["kd"]
    a_off, a_sc, def_q, eff_lim = c["action_offset"], c["action_scale"], c["default_q"], c["effort_limit"]
    anchor_p, anchor_r, ahead = c["anchor_p"], c["anchor_r"], c["ahead"]
    obs_order, prev_frames, state_est = c["obs_order"], c["preview_frames"], c["state_est"]

    bw = 35.112 * 9.81
    qpos_50 = np.empty((T, 36))
    qvel_50 = np.empty((T, 35))
    sole_50 = np.empty((T, 2))
    ff_50_bw = np.zeros((T, 2))
    com_z_50 = np.empty(T)
    xmat2_50 = np.empty((T, 3))
    sc_50 = np.zeros(T, dtype=bool)
    peak_fz_n = 0.0
    fall_t = float("nan")
    fallen_early = False
    last_frame = T - 1

    for i in range(n):
        if i % sub == 0:
            step = i // sub
            d_kin.qpos[:] = d.qpos
            mj.mj_kinematics(m, d_kin)
            R = d_kin.xmat[anchor_id].reshape(3, 3)
            k = min(step + 1, T - 1)
            parts = {
                "command": np.r_[q_ref[k, 7:], dq_ref[k]],
                "motion_anchor_pos_b": R.T @ (anchor_p[k] - d_kin.xpos[anchor_id]),
                "motion_anchor_ori_b": (R.T @ anchor_r[k])[:, :2].ravel(),
                "base_ang_vel": d.qvel[3:6],
                "joint_pos": d.qpos[7:] - def_q,
                "joint_vel": d.qvel[6:],
                "actions": last_a,
            }
            if state_est:
                mj.mju_quat2Mat(R_mat, d.qpos[3:7])
                parts["base_lin_vel"] = R_mat.reshape(3, 3).T @ d.qvel[:3] + np.cross(d.qvel[3:6], at)
            if ahead is not None:
                parts["preview"] = np.concatenate([ahead[min(k + j, T - 1)] for j in prev_frames])
            x = np.concatenate([parts[nm] for nm in obs_order]).astype(np.float32)
            last_a = actor(x).astype(np.float64)
            target = a_off + a_sc * last_a

            qpos_50[step] = d.qpos
            qvel_50[step] = d.qvel
            sole_50[step] = plant.bottom()[..., 2].min(1)
            com_z_50[step] = d.subtree_com[1][2]
            xmat2_50[step] = d.xmat[anchor_id].reshape(3, 3)[2]
            for ci in range(d.ncon):
                con = d.contact[ci]
                if plant.floor not in con.geom and con.dist < -1e-4:
                    sc_50[step] = True
                    break

        u_raw = np.clip(kp * (target - d.qpos[7:]) - kd * d.qvel[6:], -eff_lim, eff_lim)
        pending.append(u_raw)
        want = pending.pop(0)
        des = bounded(want, d.qvel[6:], plant.limit, drive)
        motor = motor + alpha * (des - motor)
        u = bounded(motor, d.qvel[6:], plant.limit, drive)
        plant.step(u)

        fz_lr = [0.0, 0.0]
        for ci in range(d.ncon):
            g = d.contact[ci].geom
            if plant.floor in g:
                kf = plant.foot_map[g[0] if g[1] == plant.floor else g[1]]
                if kf != -1:
                    mj.mj_contactForce(m, d, ci, wrench)
                    fz_lr[kf // 4 if kf >= 0 else -2 - kf] += wrench[0]
        fz_i = fz_lr[0] + fz_lr[1]
        if i % sub == 0:
            ff_50_bw[i // sub, 0] = fz_lr[0] / bw
            ff_50_bw[i // sub, 1] = fz_lr[1] / bw
        if fz_i > peak_fz_n:
            peak_fz_n = fz_i

        if math.isnan(fall_t) and (d.qpos[2] < 0.46 or d.xmat[plant.base, 8] < 0.5):
            fall_t = float(d.time)
            last_frame = i // sub
            fallen_early = True
            break

    force_bw = peak_fz_n / bw
    if fallen_early:
        of_s = (T - 1) / 50.0
        fit = 200.0 + 150.0 * (1.0 - fall_t / of_s) + 0.5 * max(0.0, force_bw - 6.0)
        return idx, float(fit), {"complete": 0.0, "fall_s": fall_t, "force_bw": force_bw, "missed": 99.0, "worst_step": 0.0, "lift": 0.0, "buzz": 0.0, "joint_deg": 60.0}

    ds, de = c["ds"], c["de"]
    w = slice(ds, de)
    lift = float(np.percentile(sole_50[w], 95, axis=0).mean() / max(c["ref_lift_95"], 1e-4))
    joint_deg = float(np.degrees(np.abs(qpos_50[w, 7:] - q_ref[w, 7:])).mean())
    sc_frac = float(sc_50[w].mean())

    # Exact missed-step & worst_step computation matching score_checkpoint.py
    # + smooth foot-unloading & knee-flexion shaping when a foot is stuck flat on the floor!
    ratios = []
    unload_pen = 0.0
    for i_pk, k_f, ref_h in c["step_peaks"]:
        sl_w = slice(max(0, i_pk - 4), min(T, i_pk + 5))
        got_h = float(sole_50[sl_w, k_f].max())
        r = got_h / ref_h
        ratios.append(r)
        if r < 0.55:
            # Smoothly reward unloading vertical weight off the stuck foot and matching knee flexion!
            min_fz = float(ff_50_bw[max(0, i_pk - 2):min(T, i_pk + 3), k_f].min())
            k_j = 3 if k_f == 0 else 9
            knee_short = max(0.0, float(q_ref[i_pk, 7 + k_j] - qpos_50[sl_w, 7 + k_j].max()))
            unload_pen += 4.0 * min_fz + 6.0 * knee_short
    worst_step = float(min(ratios)) if ratios else 1.0
    missed = int(sum(r < 0.5 for r in ratios))
    step_shortfall_sum = float(sum(max(0.0, 0.65 - r) for r in ratios)) + 0.5 * unload_pen

    # 50 Hz buzz (RMS joint velocity above 8 Hz)
    jv = qvel_50[w, 6:]
    jv_lp = sosfiltfilt(c["sos8"], jv, axis=0)
    buzz = float(np.sqrt(((jv - jv_lp) ** 2).mean()))

    # Exact stumble.py computation (+-40ms lag window on CoM sink & 3D torso tilt)
    rcz, rx2 = c["ref_com_z"], c["ref_xmat2"]
    sink_arr = np.array([100.0 * min(rcz[min(max(i + k, 0), T - 1)] - com_z_50[i] for k in range(-2, 3)) for i in range(ds, de)])
    tip_arr = np.array([min(math.degrees(math.acos(float(np.clip(rx2[min(max(i + k, 0), T - 1)] @ xmat2_50[i], -1.0, 1.0)))) for k in range(-2, 3)) for i in range(ds, de)])
    sink_cm = float(sink_arr.max())
    tip_deg = float(tip_arr.max())

    # Range legs ratio
    q_r = np.percentile(qpos_50[w, 7:19], 95, axis=0) - np.percentile(qpos_50[w, 7:19], 5, axis=0)
    rq_r = np.percentile(q_ref[w, 7:19], 95, axis=0) - np.percentile(q_ref[w, 7:19], 5, axis=0)
    range_legs = float(q_r.sum() / max(rq_r.sum(), 1e-4))
    drift_cm = float(100.0 * np.linalg.norm((qpos_50[w, :2] - qpos_50[ds, :2]) - (q_ref[w, :2] - q_ref[ds, :2]), axis=1).max())

    # Undiscounted J-aligned objective with strict stumble guardrails (sink <= 10cm, tip <= 20deg)!
    fit = (
        w_cfg["w_force"] * max(0.0, force_bw - 5.5)
        + 0.15 * max(0.0, force_bw - 4.0)
        + 20.0 * max(0.0, 0.92 - lift)
        + w_cfg["w_step"] * (max(0.0, 0.78 - worst_step) + 1.5 * step_shortfall_sum)
        + 3.0 * missed
        + 0.20 * joint_deg
        + 10.0 * max(0.0, 0.85 - range_legs)
        + w_cfg["w_buzz"] * max(0.0, buzz - 0.14)
        + 60.0 * max(0.0, sc_frac - 0.002)
        + 1.5 * max(0.0, sink_cm - 6.0) + 15.0 * max(0.0, sink_cm - 9.5)
        + 0.8 * max(0.0, tip_deg - 14.0) + 12.0 * max(0.0, tip_deg - 18.5)
        + 0.03 * drift_cm
        + 0.02 * float(np.mean(u ** 2))
    )
    info = {
        "complete": 1.0, "force_bw": force_bw, "missed": float(missed), "worst_step": worst_step,
        "lift": lift, "buzz": buzz, "joint_deg": joint_deg, "sc": sc_frac, "sink_cm": sink_cm, "tip_deg": tip_deg,
    }
    return idx, float(fit), info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--policy-json", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--pop", type=int, default=32)
    p.add_argument("--gens", type=int, default=45)
    p.add_argument("--sigma0", type=float, default=0.30)
    p.add_argument("--w-force", type=float, default=1.4)
    p.add_argument("--w-step", type=float, default=12.0)
    p.add_argument("--w-buzz", type=float, default=8.0)
    p.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "2")))
    p.add_argument("--init-u", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dim = int(np.load(args.spec)["dim"])
    w_cfg = {"w_force": args.w_force, "w_step": args.w_step, "w_buzz": args.w_buzz}
    print(f"=== Track 2B Direct 1 kHz Dance Sep-CMA-ES | dim={dim} pop={args.pop} gens={args.gens} workers={args.workers} ===", flush=True)

    cma = NumpySepCMAES(dim=dim, pop_size=args.pop, sigma0=args.sigma0, seed=args.seed)
    if args.init_u is not None:
        loaded = np.load(args.init_u)
        best_u = (loaded["u"] if args.init_u.suffix == ".npz" else loaded).astype(np.float32)
        cma.mean = best_u.astype(np.float64).copy()
        print(f"Warm-started from {args.init_u} (||u||={float(np.linalg.norm(best_u)):.3f})", flush=True)
    else:
        best_u = np.zeros(dim, dtype=np.float32)
    best_fit = float("inf")
    history = []
    t0 = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(args.spec), str(args.policy_json), str(args.reference)),
    ) as pool:
        for g in range(1, args.gens + 1):
            tg = time.perf_counter()
            x_pop, z_pop = cma.ask(elite=best_u)
            fits = np.empty(args.pop, dtype=np.float64)
            infos = [None] * args.pop
            for idx, fval, d_inf in pool.map(_eval_dance_candidate, [(i, x_pop[i], w_cfg) for i in range(args.pop)]):
                fits[idx] = fval
                infos[idx] = d_inf
            st = cma.tell(x_pop, z_pop, fits)
            bi = st["best_idx"]
            bm = infos[bi]
            if st["best_fit"] < best_fit:
                best_fit = st["best_fit"]
                best_u = x_pop[bi].copy()
                np.save(args.out_dir / "best_u.npy", best_u)
            dt_g = time.perf_counter() - tg
            print(
                f"Gen {g:2d}/{args.gens} ({dt_g:4.1f}s) | fit={st['best_fit']:6.2f} (best={best_fit:6.2f} med={st['med_fit']:6.1f} sig={st['sigma']:.3f}) | "
                f"ok={int(bm['complete'])} bw={bm['force_bw']:4.2f} miss={int(bm['missed'])} wstep={bm['worst_step']:.2f} "
                f"lift={bm['lift']:.2f} buzz={bm['buzz']:.3f} jdeg={bm['joint_deg']:.2f}",
                flush=True,
            )
            history.append({"gen": g, "fit": st["best_fit"], "best_fit": best_fit, "sigma": st["sigma"], "best": bm})
            if g % 5 == 0 or g == args.gens:
                (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"Finished Track 2B in {(time.perf_counter()-t0)/60:.2f} min -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
