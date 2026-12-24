"""Preflight of a converted motion against the task: would tracking it perfectly, or a little late,
hit a termination, a joint-limit penalty or a self-collision penalty?   check_reference.py motion.npz"""
import sys
import mujoco, numpy as np
from mjlab.scene import Scene
from shuffle_task import PLANT, env_cfg

d = np.load(sys.argv[1])
cfg = env_cfg("")
m = Scene(cfg.scene, device="cpu").compile(); data = mujoco.MjData(m)
names = [m.body(b).name.removeprefix("robot/") for b in range(1, m.nbody) if m.body_rootid[b] == m.jnt_bodyid[0]]
T = len(d["joint_pos"]); z = d["body_pos_w"][..., 2]; torso = names.index("torso_link")
lim = np.array([p["range"] for p in PLANT["joints"].values()])
mid, half = lim.mean(1), np.ptp(lim, axis=1) / 2
f = cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor
over = abs(d["joint_pos"] - mid) - half
print(f"{T} frames; beyond hard limit max {over.max():.4f} rad; beyond soft ({f}) in {(abs(d['joint_pos'] - mid) > f * half).any(1).mean():.1%} of frames")
hits, sole, both_off = {}, [], 0
for i in range(T):
    data.qpos[:] = np.r_[d["body_pos_w"][i, 0], d["body_quat_w"][i, 0], d["joint_pos"][i]]
    mujoco.mj_forward(m, data)
    for c in data.contact:
        b = [m.body(m.geom_bodyid[g]).name.removeprefix("robot/") for g in c.geom]
        if "terrain" not in b and c.dist < 0: hits.setdefault(tuple(sorted(b)), []).append(c.dist)
    s = [min(data.geom(f"robot/{side}_foot{k}_collision").xpos[2] for k in range(1, 5)) - .005 for side in ("left", "right")]
    sole.append(s)
for k, v in hits.items(): print("self-contact", k, len(v), "frames, deepest", f"{1000 * min(v):.1f} mm")
sole = np.array(sole)
print("sole height min", sole.min(0).round(4), "max", sole.max(0).round(3), "flight frames", int((sole > .005).all(1).sum()), "airborne max", sole.min(1).max().round(3))
ee = [names.index(n) for n in cfg.terminations["ee_body_pos"].params["body_names"]]
tee, tz = cfg.terminations["ee_body_pos"].params["threshold"], cfg.terminations["anchor_pos"].params["threshold"]
rel = z[:, ee] - z[:, [torso]]
for ms in (40, 100, 160, 240):
    k = ms // 20
    print(f"tracking {ms:3d} ms late: end-effector z error max {abs(rel[k:] - rel[:-k]).max():.3f} (limit {tee}), torso z {abs(z[k:, torso] - z[:-k, torso]).max():.3f} (limit {tz})")
print("peak joint speed", abs(d["joint_vel"]).max().round(2))
