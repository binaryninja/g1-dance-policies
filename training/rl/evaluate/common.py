"""Shared loading, alignment and kinematics for the referee. Simulation only."""

import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco as mj
import numpy as np
from scipy.signal import butter, sosfiltfilt

from dance.landmarks import NAMES
from dance.physics.plant import PAIRS, URDF_SPEED, Environment, Plant

VERSION = "1.0"
GROUPS = {"legs": slice(0, 12), "waist": slice(12, 15), "arms": slice(15, 29)}
LIMBS = [(1, 3), (2, 4), (3, 5), (4, 6), (7, 9), (8, 10), (9, 11), (10, 12)]

# Every threshold is fixed here and copied into scores.json. See METRICS.md.
FIXED = dict(
    grid_hz=50.0,
    lowpass_hz=8.0,
    fall_height_m=0.46,  # same as dance/physics/rollout.py
    fall_tilt_deg=60.0,
    contact_N=10.0,  # same as dance/physics/measure.py
    loaded_N=35.0,
    cap_joint_deg=60.0,
    cap_limb_deg=90.0,
    cap_keypoint_cm=50.0,
    cap_foot_deg=90.0,
    lag_window_s=0.4,
    lag_min_correlation=0.3,
    beat_sigma_s=0.05,
    accent_prominence=0.15,
    accent_gap_s=0.12,
    sole_touch_m=0.010,
    ref_touch_m=0.010,
    intent_speed_m_s=0.10,
    intent_margin_frames=2,
    saturated=0.98,
    grazing_m=0.001,
)


class Paths:
    """Real results live in rl/. Test artefacts live entirely under rl/eval/_test."""

    def __init__(self, move, test=False):
        base = ROOT / "rl"
        self.move, self.test = move, test
        self.eval = base / "eval" / "_test" if test else base / "eval"
        self.reference = (self.eval if test else base) / "motions" / move / "reference.npz"
        self.rollouts = self.eval / "rollouts" / move
        self.out = self.eval / move

    def methods(self):
        order = {"policy": 0, "planner": 1, "planner_tuned": 2}
        return sorted(self.rollouts.glob("*.npz"), key=lambda p: (order.get(p.stem, 9), p.stem))


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(x):
    """JSON-safe copy; NaN and inf become null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(f"{x:.6g}") if np.isfinite(x) else None
    return x


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(clean(value), indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


@lru_cache(maxsize=2)
def plant(rotors=True):
    return Plant(Environment(use_rotor_model=rotors))


def interp(t, x, query):
    """Linear interpolation of columns, ends held."""
    x = np.asarray(x, float)
    j = np.clip(np.searchsorted(t, query, side="right") - 1, 0, max(len(t) - 2, 0))
    if len(t) < 2:
        return np.repeat(x[:1], len(query), 0)
    a = np.clip((query - t[j]) / (t[j + 1] - t[j]), 0.0, 1.0)
    a = a.reshape((-1,) + (1,) * (x.ndim - 1))
    return x[j] * (1 - a) + x[j + 1] * a


def resample_pose(t, q, query):
    q = np.array(q, float)
    flips = np.cumprod(np.r_[1.0, np.where((q[1:, 3:7] * q[:-1, 3:7]).sum(1) < 0, -1.0, 1.0)])
    q[:, 3:7] *= flips[:, None]
    out = interp(t, q, query)
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out


def heading(q):
    """World yaw of the pelvis x axis."""
    w, x, y, z = np.moveaxis(q[..., 3:7], -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def tilt(q):
    return np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2), -1, 1)))


def rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def rigid(q, frm, to):
    """Move a whole take by one planar rigid transform so that pose frm lands on to."""
    q = q.copy()
    a = float(heading(to) - heading(frm))
    q[:, :2] = (q[:, :2] - frm[:2]) @ rot2(a).T + to[:2]
    turn = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
    for row in q:
        old = row[3:7].copy()
        mj.mju_mulQuat(row[3:7], turn, old)
    return q


def kinematics(qpos):
    """Landmarks, soles, foot frames, centre of mass and contacts for each pose."""
    r = plant()
    m, d = r.model, r.data
    n = len(qpos)
    out = dict(
        points=np.empty((n, len(NAMES), 3)),
        soles=np.empty((n, 2, 4, 3)),
        feet=np.empty((n, 2, 3, 3)),
        com=np.empty((n, 3)),
        self_depth=np.zeros(n),
        body_floor=np.zeros(n, bool),
        body_floor_depth=np.zeros(n),
    )
    pairs = {}
    d.qvel[:] = 0
    for i, q in enumerate(qpos):
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        out["points"][i] = r.points()
        out["soles"][i] = r.bottom()
        out["feet"][i] = d.xmat[r.feet].reshape(2, 3, 3)
        out["com"][i] = d.subtree_com[r.base]
        seen = set()
        for c in d.contact:
            if c.dist >= 0:
                continue
            a, b = c.geom
            if r.floor in (a, b):
                other = b if a == r.floor else a
                if r.foot_map[other] == -1:
                    out["body_floor"][i] = True
                    out["body_floor_depth"][i] = max(out["body_floor_depth"][i], -c.dist)
                continue
            out["self_depth"][i] = max(out["self_depth"][i], -c.dist)
            seen.add(" / ".join(sorted(m.body(m.geom_bodyid[g]).name for g in (a, b))))
        for name in seen:
            pairs[name] = pairs.get(name, 0) + 1
    out["self_pairs"] = pairs
    return out


def in_heading(points, q):
    """Points relative to the pelvis with only its yaw removed, so lean still counts."""
    rel = points - q[:, None, :3]
    R = rot2(heading(q))
    out = rel.copy()
    out[..., :2] = np.einsum("tji,tkj->tki", R, rel[..., :2])
    return out


def frames_in_heading(mats, q):
    a = heading(q)
    R = np.zeros((len(q), 3, 3))
    R[:, :2, :2] = rot2(a)
    R[:, 2, 2] = 1
    return np.einsum("tji,tkjl->tkil", R, mats)


def lowpass(x, hz, rate):
    if len(x) < 30:
        return np.asarray(x, float)
    return sosfiltfilt(butter(4, hz / (rate / 2), output="sos"), x, axis=0)


def speed_cap(limit, rates):
    return limit * np.maximum(1 - np.abs(rates) / URDF_SPEED, 0.0)


def envelope_use(tau, rates, limit):
    """Fraction of the torque-speed limit used, with the shared two-motor budgets."""
    used = np.abs(tau) / np.maximum(speed_cap(limit, rates), 1e-6)
    both = used.copy()
    for a, b in PAIRS:
        both[..., a] = both[..., b] = used[..., a] + used[..., b]
    return both
