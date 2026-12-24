"""Kinematics, geometric validity checks and state annotation for G1-29."""

import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.ndimage import gaussian_filter1d

from . import ROBOT_XML
from .landmarks import ATTACH, NAMES

LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
MOTORS = [f"{s}_{j}" for s in ("left", "right") for j in LEG] + ["waist_yaw", "waist_roll", "waist_pitch"]
MOTORS += [f"{s}_{j}" for s in ("left", "right") for j in ARM]


def assert_motor_order(names):
    """The joint order Unitree's SDK uses for the 29-joint G1."""
    if list(names) != MOTORS:
        raise ValueError(f"Unexpected joint order: {names}")


# A relaxed pose. In the G1 reference frame an elbow at zero is already flexed.
REST = np.array(
    [
        -0.32,
        0.015,
        0.0,
        0.64,
        -0.32,
        -0.015,
        -0.32,
        -0.015,
        0.0,
        0.64,
        -0.32,
        0.015,
        0.0,
        0.0,
        0.0,
        0.12,
        0.24,
        0.0,
        1.08,
        0.0,
        0.0,
        0.0,
        0.12,
        -0.24,
        0.0,
        1.08,
        0.0,
        0.0,
        0.0,
    ]
)
# Smoothing parameters for animation only. No hardware command or control gains.
SPEED = np.array(
    [7.0, 5.0, 6.0, 10.0, 7.0, 5.0] * 2
    + [6.0, 4.0, 4.0]
    + [10.0, 9.0, 10.0, 10.0, 9.0, 9.0, 9.0] * 2
)


def rotz(angle):
    a = np.asarray(angle)
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([c, -s, z, s, c, z, z, z, o], axis=-1).reshape(a.shape + (3, 3))


def pack(q, yaw=0.0, root=(0.0, 0.0, 0.0)):
    a = np.zeros((*np.shape(q)[:-1], 36), float)
    a[..., :3], a[..., 3], a[..., 6], a[..., 7:] = root, np.cos(yaw / 2), np.sin(yaw / 2), q
    return a


def make_xml(studio=None, shoes=False):
    """Preserve the official inertias and pivots, including the two tilted shoulder frames."""
    tree = ET.parse(ROBOT_XML)
    root = tree.getroot()
    root.find("compiler").set("meshdir", str(ROBOT_XML.parent / "meshes"))
    world = root.find("worldbody")
    for side in ("left", "right"):
        # The stock G1 rubber hand is visual-only. Include its convex hull
        # in self-collision queries without changing any link inertia.
        palm = world.find(f".//geom[@mesh='{side}_rubber_hand']")
        palm.set("contype", "1")
        palm.set("conaffinity", "1")
    if shoes:
        # Extra bit masks test the shoe hulls against each other and the opposite
        # leg. The factory shin and same-side shoe hulls overlap at the hinge.
        for side, other, bit, opposite_bit in (("left", "right", 2, 4), ("right", "left", 4, 2)):
            shoe = world.find(f".//geom[@mesh='{side}_ankle_roll_link']")
            shoe.set("contype", str(bit))
            shoe.set("conaffinity", str(opposite_bit))
            for link in world.iter("body"):
                if link.get("name", "").startswith(other + "_"):
                    for geo in link.findall("geom"):
                        if geo.get("contype", "1") == "1":
                            geo.set("conaffinity", str(int(geo.get("conaffinity", "1")) | bit))
    if studio is not None:
        studio(root)
    return ET.tostring(root, encoding="unicode")


def tangent(qpos, times, model):
    """Use MuJoCo's quaternion-aware finite differences."""
    v = np.zeros((len(times), model.nv))
    if len(times) > 1:
        for i in range(len(times)):
            j, k = max(0, i - 1), min(len(times) - 1, i + 1)
            mj.mj_differentiatePos(model, v[i], times[k] - times[j], qpos[j], qpos[k])
    return v


class Robot:
    def __init__(self, studio=None, shoes=False):
        self.model = m = mj.MjModel.from_xml_string(make_xml(studio, shoes))
        self.data = mj.MjData(m)
        self.names = [m.actuator(i).name for i in range(m.nu)]
        assert_motor_order(self.names)
        if m.nq != 36 or not np.array_equal(m.actuator_trnid[:, 0], np.arange(1, 30)):
            raise ValueError("Expected free pelvis and 29 ordered Unitree hinges")
        if [m.joint(i + 1).name for i in range(29)] != [n + "_joint" for n in self.names]:
            raise ValueError("Unexpected G1 joint names")
        self.lo, self.hi = m.jnt_range[1:].T
        self.links = np.array([m.body(name).id for name, _ in ATTACH])
        self.offsets = np.array([p for _, p in ATTACH])
        self.feet = np.array([m.body(s + "_ankle_roll_link").id for s in ("left", "right")])
        self.soles = np.stack(
            [
                np.where((m.geom_bodyid == b) & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE))[0]
                for b in self.feet
            ]
        )
        assert self.soles.shape == (2, 4)
        self.base = m.body("pelvis").id

    def set(self, qpos):
        self.data.qpos[:] = qpos
        mj.mj_forward(self.model, self.data)
        return self.data

    def points(self):
        d = self.data
        return d.xpos[self.links] + np.einsum(
            "nij,nj->ni", d.xmat[self.links].reshape(-1, 3, 3), self.offsets
        )

    def bottom(self):
        xyz = self.data.geom_xpos[self.soles]
        xyz[..., 2] -= self.model.geom_size[self.soles, 0]
        return xyz

    def contacts(self):
        return [c for c in self.data.contact if c.dist < -1e-7]

    def worst(self, q):
        self.set(pack(q))
        return min((c.dist for c in self.data.contact), default=0.0)

    def project_collision(self, target, iters=12):
        """Linearize signed-distance constraints at contact points, recheck actual geometry."""
        m, d = self.model, self.data
        q = target.copy()
        jac = np.empty((3, m.nv))
        inv_cost = np.array([0.45] * 12 + [0.6] * 3 + [1.0] * 14)
        for _ in range(iters):
            self.set(pack(q))
            contacts = self.contacts()
            if not contacts:
                return q
            step = np.zeros_like(q)
            for c in sorted(contacts, key=lambda c: c.dist):
                b1, b2 = m.geom_bodyid[c.geom]
                mj.mj_jac(m, d, jac, None, c.pos, b2)
                delta = c.frame[:3] @ jac[:, 6:]
                mj.mj_jac(m, d, jac, None, c.pos, b1)
                delta -= c.frame[:3] @ jac[:, 6:]
                gap = -c.dist + 0.004 - delta @ step
                if gap > 0:
                    step += inv_cost * delta * gap / (np.dot(delta * inv_cost, delta) + 1e-7)
            q = np.clip(q + step.clip(-0.16, 0.16), self.lo + 0.003, self.hi - 0.003)
        # An intersection may not have a useful linearization. Pull toward rest
        # using a tested feasible point, never assume convexity of free space.
        for alpha in np.linspace(0.98, 0.0, 50):
            z = REST + alpha * (target - REST)
            if self.worst(z) >= -1e-7:
                return z
        raise ValueError("Even rest is colliding")

    def repair(self, q, smooth=True):
        if q.ndim != 2 or q.shape[1] != 29 or not np.isfinite(q).all():
            raise ValueError("Expected finite T x 29 angles")
        q = np.clip(q, self.lo + 0.003, self.hi - 0.003)
        changed = np.zeros(len(q), bool)
        for sigma in [2.2, 1.0, 0.0] if smooth else [0.0]:
            result = np.stack([self.project_collision(row) for row in q])
            changed |= np.any(result != q, axis=1)
            if np.array_equal(q, result) or sigma == 0.0:
                return result, changed
            q = np.clip(
                q + gaussian_filter1d(result - q, sigma, axis=0), self.lo + 0.003, self.hi - 0.003
            )
        raise AssertionError("Unreachable")

    def annotate(self, qpos, times, ground=False):
        """Exact FK labels plus contact and balance diagnostics. No integration of motor commands."""
        qpos, times = np.array(qpos, dtype=float), np.asarray(times, dtype=float)
        n = len(times)
        if not n or qpos.shape != (n, 36) or not np.all(np.diff(times) > 0):
            raise ValueError("Empty, non-monotonic or misaligned motion")
        if not np.isfinite(qpos).all() or not np.isfinite(times).all():
            raise ValueError("Non-finite motion")
        if not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1e-6):
            raise ValueError("Invalid root quaternion")
        if np.any(qpos[:, 7:] < self.lo - 1e-6) or np.any(qpos[:, 7:] > self.hi + 1e-6):
            raise ValueError("Joint limit exceeded")
        points, pivots, soles, com = (
            np.empty((n, *shape)) for shape in [(len(NAMES), 3), (29, 3), (2, 4, 3), (3,)]
        )
        for i, row in enumerate(qpos):
            d = self.set(row)
            if self.contacts():
                raise ValueError(f"Self-collision at frame {i}")
            if ground:
                row[2] -= self.bottom()[..., 2].min()
                d = self.set(row)
            points[i], pivots[i], soles[i], com[i] = (
                self.points(),
                d.xanchor[1:],
                self.bottom(),
                d.subtree_com[self.base],
            )
        if soles[..., 2].min() < -1e-5:
            raise ValueError("Sole below ground")
        low = soles[..., 2].min(axis=2)
        vel = tangent(qpos, times, self.model)
        return dict(
            time=times,
            qpos=qpos,
            qvel=vel,
            q=qpos[:, 7:],
            dq=vel[:, 6:],
            joints3d=pivots,
            landmarks3d=points,
            sole_xyz=soles,
            foot_contact=low < 0.003,
            com=com,
            joint_names=self.names,
            names=NAMES,
            joint_range=self.model.jnt_range[1:],
        )


def passes_sweep(robot, q, subdivisions=8):
    """Check all labelled frames and equally spaced intermediate hinge configurations."""
    if (
        subdivisions < 1
        or q.ndim != 2
        or q.shape[1] != 29
        or not len(q)
        or not np.isfinite(q).all()
    ):
        raise ValueError("Expected finite T x 29 angles and at least one subdivision")
    # Rigidly moving the base cannot affect self-collision. Early out for rejected clips.
    d = robot.data
    d.qpos[:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    for part in (0, *range(1, subdivisions)):
        a = part / subdivisions
        angles = q if part == 0 else (1 - a) * q[:-1] + a * q[1:]
        for row in angles:
            d.qpos[7:] = row
            mj.mj_fwdPosition(robot.model, d)
            if any(c.dist < -1e-7 for c in d.contact):
                return False
    return True
