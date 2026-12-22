"""The simulated G1 used to test the policies: 1 kHz MuJoCo, with motor limits, delay and lag.

Only the 29 joint motors act on the robot. Nothing holds the pelvis up.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

XML = Path(__file__).resolve().parent / "unitree_mujoco/unitree_robots/g1/g1_29dof.xml"

# Joint speed (rad/s) and torque (Nm) limits from Unitree's g1_29dof_rev_1_0.urdf.
SPEED = np.array([32, 20, 32, 20, 30, 30] * 2 + [32, 30, 30] + ([37] * 5 + [22] * 2) * 2, float)
EFFORT = np.array([88, 139, 88, 139, 35, 35] * 2 + [88, 35, 35] + ([25] * 5 + [5] * 2) * 2, float)
# Both motors of an ankle, and of waist roll/pitch, share one budget.
PAIRS = ((4, 5), (10, 11), (13, 14))
KNEES = np.array([3, 9])


def capacity(m):
    return np.minimum(abs(m.actuator_ctrlrange).min(1), abs(m.jnt_actfrcrange[1:]).min(1))


def rotor_inertias():
    """Reflected rotor inertias, from Unitree's G1 mjlab constants."""

    def stage(values, a, b):
        return np.dot(np.array(values) * 1.0e-4, np.square([a * b, b, 1.0]))

    small = stage([0.139, 0.017, 0.169], 1 + 46 / 18, 1 + 56 / 16)
    fast = stage([0.489, 0.098, 0.533], 4.5, 1 + 48 / 22)
    big = stage([0.489, 0.109, 0.738], 4.5, 5)
    wrist = stage([0.068, 0.0, 0.0], 5, 5)
    return np.array(
        [fast, big, fast, big, 2 * small, 2 * small] * 2
        + [fast, 2 * small, 2 * small]
        + ([small] * 5 + [wrist] * 2) * 2
    )


def make_xml(scene=False):
    if not XML.exists():
        raise SystemExit("G1 model not found. Run ./get_robot.sh first.")
    root = ET.parse(XML).getroot()
    root.find("compiler").set("meshdir", str(XML.parent / "meshes"))
    world = root.find("worldbody")
    for side in ("left", "right"):
        palm = world.find(f".//geom[@mesh='{side}_rubber_hand']")
        palm.set("contype", "1")
        palm.set("conaffinity", "1")
    # Let each shoe collide with the other leg.
    for side, other, bit, opposite in (("left", "right", 2, 4), ("right", "left", 4, 2)):
        shoe = world.find(f".//geom[@mesh='{side}_ankle_roll_link']")
        shoe.set("contype", str(bit))
        shoe.set("conaffinity", str(opposite))
        for link in world.iter("body"):
            if link.get("name", "").startswith(other + "_"):
                for geo in link.findall("geom"):
                    if geo.get("contype", "1") == "1":
                        geo.set("conaffinity", str(int(geo.get("conaffinity", "1")) | bit))
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05",
                  contype="8", conaffinity="1", priority="1", rgba=".32 .34 .38 1")
    if scene:  # looks only
        ET.SubElement(world, "light", pos="1 -1 4", dir="-.25 .25 -1", diffuse=".8 .8 .8", castshadow="true")
        visual = root.find("visual")
        if visual is None:
            visual = ET.SubElement(root, "visual")
        ET.SubElement(visual, "global", offwidth="1280", offheight="1280")
    return ET.tostring(root, encoding="unicode")


class Plant:
    """friction: floor. strength: motor strength, 1 = full. delay_ms, lag_ms: command path to the motors."""

    def __init__(self, friction=0.8, strength=1.0, mass=1.0, delay_ms=2, lag_ms=3.0, scene=False):
        self.model = m = mj.MjModel.from_xml_string(make_xml(scene))
        self.data = mj.MjData(m)
        limits = np.minimum(capacity(m), EFFORT)
        limits[KNEES] = np.minimum(limits[KNEES], 120.0)  # Unitree's published EDU knee torque
        m.jnt_range[KNEES + 1, 0] = np.maximum(m.jnt_range[KNEES + 1, 0], 0.0)
        m.jnt_range[KNEES + 1, 1] = np.minimum(m.jnt_range[KNEES + 1, 1], np.deg2rad(165.0))
        for pair, degree in (((0, 6), 154.0), ((2, 8), 158.0)):
            ids = np.array(pair) + 1
            m.jnt_range[ids, 0] = np.maximum(m.jnt_range[ids, 0], -np.deg2rad(degree))
            m.jnt_range[ids, 1] = np.minimum(m.jnt_range[ids, 1], np.deg2rad(degree))
        m.actuator_ctrlrange[:] = np.c_[-limits, limits]
        m.jnt_actfrcrange[1:] = np.c_[-limits, limits]
        m.dof_armature[6:] = rotor_inertias()
        m.body_mass[1:] *= mass
        m.body_inertia[1:] *= mass
        m.opt.timestep = 0.001
        m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        m.opt.gravity[:] = [0.0, 0.0, -9.81]
        m.opt.tolerance = 1e-10
        m.opt.iterations = 70
        m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        m.opt.impratio = 8.0
        m.actuator_ctrlrange[:] *= strength
        m.jnt_actfrcrange[1:] *= strength
        mj.mj_setConst(m, self.data)
        floor = m.geom("floor").id
        m.geom_friction[floor, 0] = friction
        m.geom_solref[floor] = [0.007, 1.0]
        m.geom_solimp[floor, :3] = [0.93, 0.98, 0.001]
        self.limit = capacity(m)
        self.pelvis = m.body("pelvis").id
        self.delay = round(delay_ms)
        self.alpha = 1.0 - np.exp(-1.0 / lag_ms) if lag_ms else 1.0

    def reset(self, qpos):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        mj.mj_forward(self.model, self.data)
        self.pending = [np.zeros(29)] * self.delay
        self.motor = np.zeros(29)

    def bounded(self, torque):
        """Torque-speed curve, plus the budgets shared by motor pairs."""
        cap = self.limit * np.maximum(1.0 - np.abs(self.data.qvel[6:]) / SPEED, 0.0)
        u = np.clip(torque, -cap, cap)
        for a, b in PAIRS:
            used = abs(u[a]) / max(1.0e-8, cap[a]) + abs(u[b]) / max(1.0e-8, cap[b])
            if used > 1.0:
                u[a] /= used
                u[b] /= used
        return u

    def step(self, torque):
        """One millisecond."""
        self.pending.append(torque)
        self.motor = self.motor + self.alpha * (self.bounded(self.pending.pop(0)) - self.motor)
        self.data.ctrl[:] = self.bounded(self.motor)
        mj.mj_step(self.model, self.data)

    @property
    def fallen(self):
        return self.data.qpos[2] < 0.46 or self.data.xmat[self.pelvis, 8] < 0.5
