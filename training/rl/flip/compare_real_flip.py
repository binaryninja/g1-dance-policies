"""Head-to-head comparison of backflip policies with late commands and wrong sensor readings, in the
1 kHz common plant v2. Simulation only.

Tests late network commands (0..60 ms) with fast onboard motor PD loop (3 ms motor lag),
real training sensor noise (encoder +/-0.01 rad, encoder vel +/-0.5 rad/s, gyro +/-0.2 rad/s,
orientation/gravity noise), speed errors and tilt errors. --seeds sets the attempts per case.

Usage:
    source env.sh
    python rl/flip/compare_real_flip.py \
        first=rl/flip/runs/backflip_v4_soft/export_model_899 \
        real=rl/flip/runs/backflip_real_c/export_model_450 \
        --seeds 5 --out out/noisy.json
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
import os
from pathlib import Path
import sys

import numpy as np

FLIP_DIR = Path(__file__).resolve().parent
if str(FLIP_DIR) not in sys.path:
    sys.path.insert(0, str(FLIP_DIR))

from dance.physics.plant import Environment, Plant
from dance.physics.rollout import Drive, bounded
from eval_flip import FlipPolicy


def turn(q: np.ndarray, rv: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(rv))
    if a < 1e-9:
        return q
    w, x, y, z = np.r_[np.cos(a / 2.0), np.sin(a / 2.0) * rv / a]
    W, X, Y, Z = q
    return np.array([
        w * W - x * X - y * Y - z * Z,
        w * X + x * W + y * Z - z * Y,
        w * Y - x * Z + y * W + z * X,
        w * Z + x * Y - y * X + z * W,
    ])


CASES = {
    **{f"late {k:2d} ms": dict(late=k) for k in (0, 10, 20, 30, 40, 50, 60)},
    "speed says 0 (late 10)": dict(late=10, zero=True),
    "speed err 0.2 (late 10)": dict(late=10, vel=0.2),
    "speed err 0.4 (late 10)": dict(late=10, vel=0.4),
    "late 30 + speed err 0.2": dict(late=30, vel=0.2),
    "tilt wrong 2 deg (late 10)": dict(late=10, tilt=2.0),
    "tilt wrong 4 deg (late 10)": dict(late=10, tilt=4.0),
    "sensor noise x2 (late 10)": dict(late=10, enc=0.02, encv=1.0, gyro=0.4, ori_n=0.10),
}

_NETS: dict[str, Path] = {}
_REF_PATH = Path("rl/flip/reference_v3.npz")


def _run_one(args):
    net_name, case_name, seed = args
    o = dict(late=10, enc=0.01, encv=0.5, gyro=0.2, ori_n=0.05, tilt=0.0, vel=0.0, zero=False, lag=3.0)
    o.update(CASES[case_name])
    rng = np.random.default_rng(100 + seed)

    ref = dict(np.load(_REF_PATH, allow_pickle=True))
    plant = Plant(Environment(use_rotor_model=True))
    m, d = plant.model, plant.data
    dr = Drive(envelope=True, paired=True)
    pi = FlipPolicy(_NETS[net_name], ref, m, late_ms=o["late"])
    plant.initialize(pi.q[0])

    bw = float(m.body_mass.sum()) * 9.81
    al = 1.0 - np.exp(-0.001 / (o["lag"] / 1000.0))
    mo = np.zeros(29)
    T = len(pi.q) + 50  # 1 s extra hold
    n = (T - 1) * pi.decimation + 1
    vf = np.zeros(3)
    tiltdir = rng.uniform(0.0, 2.0 * np.pi)
    u = lambda r, k: rng.uniform(-r, r, k) if r > 0 else np.zeros(k)

    torso_id = m.body("torso_link").id
    min_rzz = 1.0
    non_foot = 0
    fz = np.zeros(n)
    wrench = np.empty(6)
    coming: list[tuple[int, np.ndarray]] = []
    # Also track pitch rotation to prove full 360 flip
    R_mat = np.empty(9)
    pitch_rad = 0.0

    for i in range(n):
        if i % pi.decimation == 0:
            q, v = d.qpos.copy(), d.qvel.copy()
            q[7:] += u(o["enc"], 29)
            v[6:] += u(o["encv"], 29)
            v[3:6] += u(o["gyro"], 3)
            if o["tilt"]:
                rv = np.array([np.cos(tiltdir), np.sin(tiltdir), 0.0]) * np.deg2rad(o["tilt"])
                q[3:7] = turn(q[3:7], rv)
            if o["ori_n"]:
                # Small isotropic attitude noise matching training Unoise(-0.05, 0.05) on gravity/ori
                q[3:7] = turn(q[3:7], u(o["ori_n"], 3))
            if o["vel"]:
                vf = 0.8 * vf + 0.6 * rng.normal(0.0, o["vel"], 3)
                v[:3] += vf
            if o["zero"]:
                v[:3] = 0.0
            x = pi.observe(q, v, i // pi.decimation).astype(np.float32)
            pi.last = pi.net.run(None, {pi.input: x[None]})[0][0].astype(float)
            tgt = pi.action_offset + pi.action_scale * pi.last
            if o["late"] > 0:
                coming.append((i + o["late"], tgt))
            else:
                pi.target = tgt
        if o["late"] > 0:
            while coming and coming[0][0] <= i:
                pi.target = coming.pop(0)[1]
        w = np.clip(pi.kp * (pi.target - d.qpos[7:]) - pi.kd * d.qvel[6:], -pi.effort_limit, pi.effort_limit)
        mo = mo + al * (bounded(w, d.qvel[6:], plant.limit, dr) - mo)
        plant.step(bounded(mo, d.qvel[6:], plant.limit, dr))

        min_rzz = min(min_rzz, float(d.xmat[torso_id, 8]))
        import mujoco as mj
        mj.mju_quat2Mat(R_mat, d.qpos[3:7])
        pitch_rad += float((R_mat.reshape(3, 3) @ d.qvel[3:6])[1]) * 0.001
        for c in range(d.ncon):
            con = d.contact[c]
            if plant.floor in con.geom:
                other = con.geom[0] if con.geom[1] == plant.floor else con.geom[1]
                k = plant.foot_map[other]
                if k == -1:
                    if con.dist < -1e-6:
                        non_foot += 1
                else:
                    mj.mj_contactForce(m, d, c, wrench)
                    fz[i] += wrench[0]
        if any(ww.number for ww in d.warning):
            return (net_name, case_name, seed), dict(ok=False, peak_bw=99.0, drift_y_cm=99.0)

    pitch_deg = float(np.rad2deg(pitch_rad))
    post_bw = float(fz[1500:].max() / bw)
    avg20_bw = float(np.convolve(fz[1500:] / bw, np.ones(20) / 20.0, mode="valid").max())
    ok = bool(
        non_foot == 0
        and min_rzz < -0.85
        and abs(pitch_deg + 360.0) < 45.0
        and float(d.qpos[2]) > 0.65
        and float(d.xmat[torso_id, 8]) > 0.90
    )
    return (net_name, case_name, seed), dict(
        ok=ok,
        peak_bw=round(post_bw, 2),
        avg20_bw=round(avg20_bw, 2),
        end_z=round(float(d.qpos[2]), 3),
        drift_y_cm=round(float(abs(d.qpos[1]) * 100.0), 1),
        non_foot_ms=non_foot,
        pitch_deg=round(pitch_deg, 1),
    )


def main():
    a = argparse.ArgumentParser()
    a.add_argument("nets", nargs="+", help="name=path/to/export pairs")
    a.add_argument("--ref", type=Path, default=Path("rl/flip/reference_v3.npz"))
    a.add_argument("--seeds", type=int, default=5)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--out", type=Path)
    a = a.parse_args()

    global _NETS, _REF_PATH
    _REF_PATH = a.ref
    names = []
    for spec in a.nets:
        k, v = spec.split("=", 1)
        _NETS[k] = Path(v)
        names.append(k)

    os.nice(10)
    jobs = [(n, c, s) for c in CASES for n in names for s in range(a.seeds)]
    with Pool(a.workers) as pool:
        results = dict(pool.imap_unordered(_run_one, jobs))

    print(f"{'Case':28s}" + "".join(f"{n:>22s}" for n in names))
    print("-" * (28 + 22 * len(names)))
    for c in CASES:
        cols = []
        for n in names:
            rs = [results[(n, c, s)] for s in range(a.seeds)]
            ok = sum(r["ok"] for r in rs)
            ok_bw = [r["peak_bw"] for r in rs if r["ok"]]
            bw_s = f" ({np.mean(ok_bw):.1f}BW)" if ok_bw else ""
            cols.append(f"{ok}/{a.seeds}{bw_s}")
        print(f"{c:28s}" + "".join(f"{x:>22s}" for x in cols))

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(
            [dict(net=k[0], case=k[1], seed=k[2], **v) for k, v in results.items()],
            indent=1,
        ))
        print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
