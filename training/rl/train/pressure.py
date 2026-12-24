"""Where the reference needs its pressure point, against the feet on the floor.  pressure.py REFERENCE [T0 T1]
Without times: every passage where it lies over 4 cm outside the feet while carrying over 0.4 BW."""
import sys, mujoco as mj, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull
from dance.physics.plant import Environment, Plant
r = Plant(Environment(use_rotor_model=True)); m, d = r.model, r.data; z = np.load(sys.argv[1], allow_pickle=True); q = z["qpos"]; n = len(q)
v = np.zeros((n, m.nv))
for i in range(1, n - 1): mj.mj_differentiatePos(m, v[i], .04, q[i - 1], q[i + 1])
v = gaussian_filter1d(v, 1., axis=0); a = np.gradient(v, .02, axis=0); m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT | mj.mjtDisableBit.mjDSBL_CONSTRAINT
bad, rows = [], []
for i in range(2, n - 2):
    r.set(q[i]); b = r.bottom().copy(); d.qpos[:], d.qvel[:], d.qacc[:] = q[i], v[i], a[i]; mj.mj_inverse(m, d); t = d.qfrc_inverse[:6]
    F = t[:3]; R = np.zeros(9); mj.mju_quat2Mat(R, q[i, 3:7]); M = R.reshape(3, 3) @ t[3:]; p = q[i, :3]; w = F[2] / (35.112 * 9.81)
    c = np.array([p[0] + (-M[1] - p[2] * F[0]) / F[2], p[1] + (M[0] - p[2] * F[1]) / F[2]]) if w > .1 else np.full(2, np.nan)
    pts = b[b[..., 2] < .02][:, :2]; gap = np.nan
    if len(pts) >= 3 and w > .1: h = ConvexHull(pts); gap = max(0, 100 * (h.equations[:, :2] @ c + h.equations[:, 2]).max())
    rows.append((i / 50, w, gap, np.hypot(*F[:2]) / max(F[2], 1)))
rows = np.array(rows)
if len(sys.argv) > 3:
    for x in rows[(rows[:, 0] >= float(sys.argv[2])) & (rows[:, 0] < float(sys.argv[3]))]: print("%.2f  load %.2f BW  outside feet %5.1f cm  friction needed %.2f" % tuple(x))
else:
    k = (rows[:, 2] > 4) & (rows[:, 1] > .4); e = np.diff(np.r_[0, k, 0].astype(int))
    for s, f in zip(np.where(e == 1)[0], np.where(e == -1)[0]): print(f"{rows[s, 0]:.2f}-{rows[f - 1, 0]:.2f} s  up to {rows[s:f, 2].max():.0f} cm outside, load {rows[s:f, 1].max():.1f} BW, friction {rows[s:f, 3].max():.1f}")
