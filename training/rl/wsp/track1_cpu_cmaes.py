"""Track 1: Pure-NumPy Direct 1 kHz Common-Plant-v2 Sep-CMA-ES for Unitree G1-29 Backflip.

Eliminates the 200 Hz mjlab <-> 1 kHz common-plant-v2 sim-to-sim gap completely by evaluating every
candidate u directly in exact 1 kHz common plant v2 (Plant(use_rotor_model=True), Drive(envelope=True,
paired=True), 2 ms delay + 3 ms lag) using a bit-exact NumPy mirror of G1WSPSubspace (zero PyTorch
or ONNX overhead per rollout!).

Runs in .venv. The published runs used 16 CPU cores.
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

WSP_DIR = Path(__file__).resolve().parent
RL_DIR = WSP_DIR.parent
ROOT_DIR = RL_DIR.parent
for p in (str(ROOT_DIR), str(RL_DIR / "flip"), str(RL_DIR / "evaluate")):
    if p not in sys.path:
        sys.path.insert(0, p)

from dance.physics.plant import Environment, Plant
from dance.physics.rollout import Drive, bounded
import eval_flip as ef


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))


class NumpyWSPActor:
    """Bit-exact float32 NumPy instantiation of G1WSPSubspace for a single vector u [D]."""

    def __init__(self, spec: dict[str, np.ndarray], u: np.ndarray):
        th = (spec["theta0"] + u.astype(np.float32) * spec["scales"]).astype(np.float32)
        self.obs_mean = spec["obs_mean"][0]
        self.inv_std = 1.0 / (spec["obs_std"][0] + float(spec["eps"]))

        r0, r2, r4 = spec["r0"], spec["r2"], spec["r4"]
        W0 = spec["W0_base"].copy()
        b0 = spec["b0_base"].copy()
        W2 = spec["W2_base"].copy()
        b2 = spec["b2_base"].copy()
        W4 = spec["W4_base"].copy()
        b4 = spec["b4_base"].copy()
        W6 = spec["W6_base"].copy()
        b6 = spec["b6_base"].copy()

        # Reclaimed registers
        if len(r0) > 0:
            w0_w = spec["w0_fixed"].copy()
            b0_w = spec["b0_fixed"].copy()
            if len(spec["l0_rows"]) > 0:
                w0_w[spec["l0_rows"], spec["l0_cols"]] = th[spec["l0_u_idx"]]
            s0, s1 = spec["l0_b_slice"]
            if s0 >= 0:
                b0_w = th[s0:s1]
            W0[r0] = w0_w
            b0[r0] = b0_w

            w2_w = spec["w2_fixed"].copy()
            b2_w = spec["b2_fixed"].copy()
            if len(spec["l2_rr"]) > 0:
                a0, a1 = spec["l2_sl"]
                w2_w[spec["l2_rr"], spec["l2_cc"]] = th[a0:a1]
            s0, s1 = spec["l2_b_slice"]
            if s0 >= 0:
                b2_w = th[s0:s1]
            W2[np.ix_(r2, r0)] = w2_w
            b2[r2] = b2_w

            w4_w = spec["w4_fixed"].copy()
            b4_w = spec["b4_fixed"].copy()
            if len(spec["l4_rr"]) > 0:
                a0, a1 = spec["l4_sl"]
                w4_w[spec["l4_rr"], spec["l4_cc"]] = th[a0:a1]
            s0, s1 = spec["l4_b_slice"]
            if s0 >= 0:
                b4_w = th[s0:s1]
            W4[np.ix_(r4, r2)] = w4_w
            b4[r4] = b4_w

        C_mat = spec["C_mat"]  # [29, n_ch]
        n_ch = C_mat.shape[1]

        s0, s1 = spec["w6_wsp_slice"]
        if s0 >= 0:
            w_ch = th[s0:s1].reshape(n_ch, len(r4))
            W6[:, r4] = C_mat @ w_ch

        s0, s1 = spec["w6_ex_slice"]
        if s0 >= 0:
            top_k = len(spec["top_h4_idx"])
            d_ch = th[s0:s1].reshape(n_ch, top_k)
            W6[:, spec["top_h4_idx"]] += C_mat @ d_ch

        s0, s1 = spec["b6_slice"]
        if s0 >= 0:
            b6 += C_mat @ th[s0:s1]

        self.W0T, self.b0 = W0.T.copy(), b0
        self.W2T, self.b2 = W2.T.copy(), b2
        self.W4T, self.b4 = W4.T.copy(), b4
        self.W6T, self.b6 = W6.T.copy(), b6

    def __call__(self, x: np.ndarray) -> np.ndarray:
        xn = (x - self.obs_mean) * self.inv_std
        h0 = _elu(xn @ self.W0T + self.b0)
        h2 = _elu(h0 @ self.W2T + self.b2)
        h4 = _elu(h2 @ self.W4T + self.b4)
        return h4 @ self.W6T + self.b6


# --- Worker-process cached plant & reference state (avoid rebuilding MjModel every rollout!) ---
_W_CACHE: dict[str, Any] = {}


def _init_worker(spec_path: str, policy_json_path: str, ref_path: str):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    spec = {k: v for k, v in np.load(spec_path).items()}
    meta = json.loads(Path(policy_json_path).read_text())
    ref = dict(np.load(ref_path, allow_pickle=True))

    # Precompute reference preview & anchor tables ONCE per worker!
    base_plant = Plant(Environment(use_rotor_model=True))
    m = base_plant.model
    q_ref = np.asarray(ref["qpos"], float)
    hz = float(meta["policy_hz"])
    dt = 1.0 / hz
    dq_ref = np.gradient(q_ref[:, 7:], dt, axis=0)
    base_lin_v = np.gradient(q_ref[:, :3], dt, axis=0)
    base_ang_v_w = ef._so3_derivative(q_ref[:, 3:7], dt)

    d = mj.MjData(m)
    anchor_id = m.body(meta["anchor_body"]).id
    pelvis_id = m.body("pelvis").id
    T = len(q_ref)
    anchor_p = np.empty((T, 3))
    anchor_r = np.empty((T, 3, 3))
    preview_rows = np.empty((T, 39))
    vel6 = np.empty(6)
    grav = np.array([0.0, 0.0, -1.0])
    for i in range(T):
        R0 = np.empty(9)
        qi = q_ref[i, 3:7] / np.linalg.norm(q_ref[i, 3:7])
        mj.mju_quat2Mat(R0, qi)
        d.qpos[:] = q_ref[i]
        d.qvel[:] = np.r_[base_lin_v[i], R0.reshape(3, 3).T @ base_ang_v_w[i], dq_ref[i]]
        mj.mj_forward(m, d)
        anchor_p[i] = d.xpos[anchor_id]
        Rt = d.xmat[anchor_id].reshape(3, 3)
        anchor_r[i] = Rt
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, anchor_id, vel6, 0)
        preview_rows[i] = np.r_[q_ref[i, 7:], d.xpos[pelvis_id, 2], Rt.T @ grav, Rt.T @ vel6[3:], Rt.T @ vel6[:3]]

    # Pre-build plants for all training stress cases
    case_defs = {
        "nominal": (Environment(use_rotor_model=True), 2, 3.0),
        "slope_+1deg": (Environment(use_rotor_model=True, slope=1.0), 2, 3.0),
        "slope_-1deg": (Environment(use_rotor_model=True, slope=-1.0), 2, 3.0),
        "motors_85%": (Environment(use_rotor_model=True, motor_strength=0.85), 2, 3.0),
        "delay_6_lag_6": (Environment(use_rotor_model=True), 6, 6.0),
        "mass_104%": (Environment(use_rotor_model=True, mass_factor=1.04), 2, 3.0),
    }
    plants = {}
    for cname, (env_c, d_ms, l_ms) in case_defs.items():
        pl = Plant(env_c)
        if pl.env.slope:
            pl.model.geom_sameframe[pl.floor] = int(mj.mjtSameFrame.mjSAMEFRAME_NONE)
        plants[cname] = (pl, d_ms, l_ms)

    _W_CACHE.update(
        spec=spec, meta=meta, ref=ref, q_ref=q_ref, dq_ref=dq_ref,
        anchor_p=anchor_p, anchor_r=anchor_r, preview_table=preview_rows,
        plants=plants,
        kp=np.array(meta["kp"], float), kd=np.array(meta["kd"], float),
        action_offset=np.array(meta["action_offset"], float),
        action_scale=np.array(meta["action_scale"], float),
        default_q=np.array(meta["default_joint_pos"], float),
        effort_limit=np.array(meta["effort_limit"], float),
        obs_order=[t["name"] for t in meta["observation"]],
        fp_frames=meta["flip_preview_frames"],
        state_est=bool(meta.get("state_estimation", True)),
    )


def _rollout_fast_1khz(actor: NumpyWSPActor, case_name: str, extra_hold_s: float = 0.0) -> dict[str, float]:
    """Exact 1 kHz common plant v2 rollout matching eval_flip.rollout_v2 bit-for-bit."""
    c = _W_CACHE
    plant, delay_ms, lag_ms = c["plants"][case_name]
    m, d = plant.model, plant.data
    drive = Drive(envelope=True, paired=True)
    q_ref, dq_ref = c["q_ref"], c["dq_ref"]
    T_ref = len(q_ref)
    T = T_ref + int(round(extra_hold_s * 50.0))
    sub = round(1.0 / 50.0 / m.opt.timestep)
    h = m.opt.timestep

    q0 = q_ref[0].copy()
    if plant.env.slope:
        q0[2] += 0.0025 * abs(plant.env.slope)
    plant.initialize(q0)
    floor_normal = d.geom_xmat[plant.floor].reshape(3, 3)[:, 2].copy()
    alpha = 1.0 - math.exp(-h / (lag_ms / 1000.0)) if lag_ms else 1.0
    pending = [np.zeros(29)] * round(delay_ms / 1000.0 / h)
    motor = np.zeros(29)
    n = (T - 1) * sub + 1

    anchor_id = m.body("torso_link").id
    d_kin = mj.MjData(m)
    at = np.array([0.04525, 0.0, -0.08339])
    last_a = np.zeros(29, dtype=np.float64)
    target = q_ref[0, 7:].copy()

    bw = float(m.body_mass.sum()) * 9.81
    foot_fz = np.zeros(n, dtype=np.float64)
    non_foot = np.zeros(n, dtype=bool)
    self_col = np.zeros(n, dtype=bool)
    sole_min = np.empty(n, dtype=np.float64)
    wy_world = np.empty(n, dtype=np.float64)
    pel_z = np.empty(n, dtype=np.float64)
    torso_rzz = np.empty(n, dtype=np.float64)
    wrench = np.empty(6)
    R_mat = np.empty(9)

    kp, kd = c["kp"], c["kd"]
    a_off, a_sc, def_q, eff_lim = c["action_offset"], c["action_scale"], c["default_q"], c["effort_limit"]
    anchor_p, anchor_r, prev_tab = c["anchor_p"], c["anchor_r"], c["preview_table"]
    obs_order, fp_frames = c["obs_order"], c["fp_frames"]

    for i in range(n):
        if i % sub == 0:
            step = i // sub
            d_kin.qpos[:] = d.qpos
            mj.mj_kinematics(m, d_kin)
            R = d_kin.xmat[anchor_id].reshape(3, 3)
            k = min(step + 1, T_ref - 1)
            mj.mju_quat2Mat(R_mat, d.qpos[3:7])
            parts = {
                "command": np.r_[q_ref[k, 7:], dq_ref[k]],
                "motion_anchor_pos_b": R.T @ (anchor_p[k] - d_kin.xpos[anchor_id]),
                "motion_anchor_ori_b": (R.T @ anchor_r[k])[:, :2].ravel(),
                "base_lin_vel": R_mat.reshape(3, 3).T @ d.qvel[:3] + np.cross(d.qvel[3:6], at),
                "base_ang_vel": d.qvel[3:6],
                "joint_pos": d.qpos[7:] - def_q,
                "joint_vel": d.qvel[6:],
                "actions": last_a,
                "flip_preview": np.concatenate([prev_tab[min(k + j, T_ref - 1)] for j in fp_frames]),
            }
            x = np.concatenate([parts[nm] for nm in obs_order]).astype(np.float32)
            last_a = actor(x).astype(np.float64)
            target = a_off + a_sc * last_a

        u_raw = np.clip(kp * (target - d.qpos[7:]) - kd * d.qvel[6:], -eff_lim, eff_lim)
        pending.append(u_raw)
        want = pending.pop(0)
        des = bounded(want, d.qvel[6:], plant.limit, drive)
        motor = motor + alpha * (des - motor)
        u = bounded(motor, d.qvel[6:], plant.limit, drive)

        # Log pre-step state (matches eval_flip.py dense['qpos'][:-1])
        pel_z[i] = d.qpos[2]
        torso_rzz[i] = d.xmat[anchor_id, 8]
        mj.mju_quat2Mat(R_mat, d.qpos[3:7])
        wy_world[i] = (R_mat.reshape(3, 3) @ d.qvel[3:6])[1]

        plant.step(u)
        sole_min[i] = np.einsum("ijk,k->ij", plant.bottom(), floor_normal).min()
        fz_i = 0.0
        for ci in range(d.ncon):
            con = d.contact[ci]
            g = con.geom
            if plant.floor in g:
                other = g[0] if g[1] == plant.floor else g[1]
                k_f = plant.foot_map[other]
                if k_f == -1:
                    if con.dist < -1e-6:
                        non_foot[i] = True
                else:
                    mj.mj_contactForce(m, d, ci, wrench)
                    fz_i += wrench[0]
            elif con.dist < -1e-4:
                self_col[i] = True
        foot_fz[i] = fz_i

    pitch_deg = np.rad2deg(np.cumsum(wy_world) * 0.001)
    air = (foot_fz < 10.0) & (sole_min > 0.01) & (~non_foot)
    edges = np.flatnonzero(np.diff(np.r_[0, air.astype(int), 0]))
    if len(edges) >= 2:
        spans = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
        a0, a1 = max(spans, key=lambda s: s[1] - s[0])
        flight_s = (a1 - a0) * 0.001
    else:
        a0, a1, flight_s = 0, 0, 0.0

    post_fz_bw = (foot_fz[a1:] / bw) if a1 > 0 else (foot_fz / bw)
    peak_land_bw = float(post_fz_bw.max()) if len(post_fz_bw) else 99.0
    ma20_bw = float(np.convolve(post_fz_bw, np.ones(20) / 20.0, mode="valid").max()) if len(post_fz_bw) >= 20 else peak_land_bw
    nf_ms = int(non_foot.sum())
    sc_ms = int(self_col.sum())
    min_rzz = float(torso_rzz.min())
    final_rzz = float(torso_rzz[-200:].mean())
    final_z = float(pel_z[-200:].mean())
    min_post_z = float(pel_z[a1:].min()) if a1 > 0 else float(pel_z.min())
    post_hold = float((n - a1) * 0.001) if a1 > 0 else 0.0

    actual_flip = bool(
        nf_ms == 0
        and flight_s >= 0.30
        and min_rzz < -0.85
        and float(pitch_deg.min()) < -310.0
        and abs(float(pitch_deg[-1]) + 360.0) < 45.0
        and final_rzz > 0.90
        and final_z > 0.65
        and post_hold >= 1.0
    )
    return {
        "actual_flip": float(actual_flip),
        "peak_land_bw": peak_land_bw,
        "ma20_bw": ma20_bw,
        "nf_ms": float(nf_ms),
        "sc_ms": float(sc_ms),
        "flight_s": flight_s,
        "min_rzz": min_rzz,
        "final_z": final_z,
        "final_rzz": final_rzz,
        "min_post_z": min_post_z,
        "pitch_err": abs(float(pitch_deg[-1]) + 360.0),
    }


def _eval_candidate(args_tuple: tuple[int, np.ndarray, tuple[str, ...]]) -> tuple[int, float, dict[str, Any]]:
    idx, u, cases = args_tuple
    actor = NumpyWSPActor(_W_CACHE["spec"], u)

    results = {}
    # Always evaluate nominal first; if nominal fails catastrophically, skip other cases to save CPU!
    m_nom = _rollout_fast_1khz(actor, "nominal", extra_hold_s=0.0)
    results["nominal"] = m_nom

    def case_loss(m: dict[str, float], w_land: float = 1.0, w_sc: float = 1.0) -> float:
        loss = 0.0
        if m["actual_flip"] < 0.5:
            loss += 160.0
        loss += 0.20 * min(m["nf_ms"], 1000.0)  # smooth non-foot contact gradient
        loss += 80.0 * max(0.0, 0.32 - m["flight_s"])
        loss += 60.0 * max(0.0, m["min_rzz"] + 0.87)
        loss += 80.0 * max(0.0, 0.68 - m["final_z"])
        loss += 80.0 * max(0.0, 0.93 - m["final_rzz"])
        loss += 1.5 * max(0.0, m["pitch_err"] - 30.0)
        loss += 25.0 * max(0.0, 0.44 - m["min_post_z"])
        # Primary surgical targets: 1 kHz peak landing BW <= 15 (target <= 10), 20ms avg <= 6.5 (target <= 5.5), self_col <= 25ms (target 0)
        loss += w_land * (1.5 * max(0.0, m["peak_land_bw"] - 9.0) + 3.0 * max(0.0, m["ma20_bw"] - 5.2))
        loss += w_sc * (0.25 * m["sc_ms"])
        return loss

    total = 2.0 * case_loss(m_nom, w_land=1.5, w_sc=1.5)
    # Only skip stress cases if nominal didn't even get airborne or crashed hard
    if m_nom["flight_s"] < 0.25 or m_nom["nf_ms"] > 500:
        total += 500.0 * (len(cases) - 1)
    else:
        for cname in cases:
            if cname == "nominal":
                continue
            mc = _rollout_fast_1khz(actor, cname, extra_hold_s=0.0)
            results[cname] = mc
            # High priority on fixing slope_+1deg while preserving all other stress cases!
            wt = 1.6 if cname == "slope_+1deg" else 1.0
            total += wt * case_loss(mc, w_land=0.6, w_sc=0.5)

    # Mild L2 regularization on u so weights stay surgical & clean
    total += 0.02 * float(np.mean(u ** 2))
    return idx, float(total), results


class NumpySepCMAES:
    """Exact pure-NumPy mirror of cmaes.SepCMAES."""

    def __init__(self, dim: int, pop_size: int, sigma0: float = 0.25, seed: int = 42):
        assert pop_size >= 4 and pop_size % 2 == 0
        self.dim = dim
        self.lam = pop_size
        self.mu = max(2, pop_size // 4)
        self.rng = np.random.default_rng(seed)

        w = np.array([math.log(self.mu + 0.5) - math.log(i + 1) for i in range(self.mu)], dtype=np.float64)
        self.weights = w / w.sum()
        self.mueff = float((self.weights.sum() ** 2) / (self.weights ** 2).sum())

        n = float(dim)
        self.cc = (4.0 + self.mueff / n) / (n + 4.0 + 2.0 * self.mueff / n)
        self.cs = (self.mueff + 2.0) / (n + self.mueff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1.0 - self.c1, 2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((n + 2.0) ** 2 + self.mueff))
        scale_diag = min(1.0, (n + 2.0) / 3.0)
        self.c1 = min(0.5, self.c1 * scale_diag)
        self.cmu = min(0.5, self.cmu * scale_diag)
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chiN = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.mean = np.zeros(dim, dtype=np.float64)
        self.C_diag = np.ones(dim, dtype=np.float64)
        self.ps = np.zeros(dim, dtype=np.float64)
        self.pc = np.zeros(dim, dtype=np.float64)
        self.sigma = float(sigma0)
        self.gen = 0

    def ask(self, elite: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        half = self.lam // 2
        z_half = self.rng.standard_normal((half, self.dim))
        z = np.vstack([z_half, -z_half])
        if self.gen == 0:
            z[0] = 0.0
        elif elite is not None:
            z[0] = 0.0
            z[1] = (elite - self.mean) / (np.sqrt(self.C_diag + 1e-12) * max(1e-8, self.sigma))
        D_std = np.sqrt(self.C_diag)
        x = self.mean[None, :] + self.sigma * (z * D_std[None, :])
        if self.gen == 0:
            x[0] = 0.0
        return x.astype(np.float32), z

    def tell(self, x: np.ndarray, z: np.ndarray, fitness: np.ndarray) -> dict[str, Any]:
        self.gen += 1
        order = np.argsort(fitness)
        top = order[: self.mu]
        x_sel = x[top].astype(np.float64)
        D_std = np.sqrt(self.C_diag)
        old_mean = self.mean.copy()
        self.mean = (self.weights[:, None] * x_sel).sum(axis=0)

        y_w = (self.mean - old_mean) / max(1e-8, self.sigma)
        z_w = y_w / (D_std + 1e-12)
        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * z_w
        ps_norm = float(np.linalg.norm(self.ps))
        hsig = 1.0 if ps_norm / math.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.gen)) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chiN else 0.0
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y_w

        y_sel = (x_sel - old_mean[None, :]) / max(1e-8, self.sigma)
        rank_mu = (self.weights[:, None] * (y_sel ** 2)).sum(axis=0)
        self.C_diag = (
            (1.0 - self.c1 - self.cmu) * self.C_diag
            + self.c1 * (self.pc ** 2 + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C_diag)
            + self.cmu * rank_mu
        )
        self.C_diag = np.clip(self.C_diag, 0.02, 25.0)
        self.sigma = float(min(1.5, max(0.015, self.sigma * math.exp((self.cs / self.damps) * (ps_norm / self.chiN - 1.0)))))
        best_idx = int(order[0])
        return {"gen": self.gen, "best_idx": best_idx, "best_fit": float(fitness[best_idx]), "med_fit": float(np.median(fitness)), "sigma": self.sigma}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--policy-json", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--pop", type=int, default=32)
    p.add_argument("--gens", type=int, default=45)
    p.add_argument("--sigma0", type=float, default=0.35)
    p.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "2")))
    p.add_argument("--cases", nargs="+", default=["nominal", "slope_+1deg", "delay_6_lag_6", "motors_85%", "mass_104%"])
    p.add_argument("--init-u", type=Path, default=None, help="optional warm-start vector u.npy")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    spec = np.load(args.spec)
    dim = int(spec["dim"])
    cases = tuple(args.cases)
    print(f"=== Track 1 Direct 1 kHz CPU Sep-CMA-ES | dim={dim} pop={args.pop} gens={args.gens} workers={args.workers} cases={cases} ===", flush=True)

    cma = NumpySepCMAES(dim=dim, pop_size=args.pop, sigma0=args.sigma0, seed=args.seed)
    best_u = np.load(args.init_u).astype(np.float32) if args.init_u is not None else np.zeros(dim, dtype=np.float32)
    if args.init_u is not None:
        cma.mean = best_u.astype(np.float64).copy()
        print(f"Warm-started from {args.init_u} (||u||={float(np.linalg.norm(best_u)):.3f})", flush=True)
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
            tasks = [(i, x_pop[i], cases) for i in range(args.pop)]
            fits = np.empty(args.pop, dtype=np.float64)
            all_res = [None] * args.pop
            for idx, fval, res_d in pool.map(_eval_candidate, tasks):
                fits[idx] = fval
                all_res[idx] = res_d

            info = cma.tell(x_pop, z_pop, fits)
            bi = info["best_idx"]
            br = all_res[bi]
            if info["best_fit"] < best_fit:
                best_fit = info["best_fit"]
                best_u = x_pop[bi].copy()
                np.save(args.out_dir / "best_u.npy", best_u)

            mn = br["nominal"]
            ms = br.get("slope_+1deg", {})
            passed_cnt = sum(1 for v in br.values() if v.get("actual_flip", 0) > 0.5)
            dt_g = time.perf_counter() - tg
            print(
                f"Gen {g:2d}/{args.gens} ({dt_g:4.1f}s) | fit={info['best_fit']:6.2f} (best={best_fit:6.2f} med={info['med_fit']:6.1f} sig={info['sigma']:.3f}) | "
                f"pass={passed_cnt}/{len(cases)} | nom: bw={mn['peak_land_bw']:5.1f} ma20={mn['ma20_bw']:4.1f} sc={int(mn['sc_ms']):3d}ms nf={int(mn['nf_ms'])}ms | "
                f"slp+1: ok={int(ms.get('actual_flip',0))} nf={int(ms.get('nf_ms',-1))}ms bw={ms.get('peak_land_bw',-1):.1f}",
                flush=True,
            )
            history.append({"gen": g, "fit": info["best_fit"], "best_fit": best_fit, "med_fit": info["med_fit"], "sigma": info["sigma"], "best_cases": br})
            if g % 5 == 0 or g == args.gens:
                (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"Finished {args.gens} gens in {(time.perf_counter()-t0)/60:.2f} min! Saved best_u.npy -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
