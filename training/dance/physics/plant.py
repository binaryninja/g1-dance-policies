"""A free G1 and collidable plane. Only the 29 hinge motors can act on this model."""

from dataclasses import dataclass
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

from ..robot import Robot
from ..dynamics import capacity

# unitree_ros 743b282fe037feace1e4a4b7e3439fbbdb16c4b6
# robots/g1_description/g1_29dof_rev_1_0.urdf, ordered as in G1 PR.
URDF_SPEED = np.array(
    [32.0, 20.0, 32.0, 20.0, 30.0, 30.0] * 2
    + [32.0, 30.0, 30.0]
    + [37.0] * 5
    + [22.0] * 2
    + [37.0] * 5
    + [22.0] * 2
)
URDF_EFFORT = np.array(
    [88.0, 139.0, 88.0, 139.0, 35.0, 35.0] * 2
    + [88.0, 35.0, 35.0]
    + [25.0] * 5
    + [5.0] * 2
    + [25.0] * 5
    + [5.0] * 2
)
PAIRS = ((4, 5), (10, 11), (13, 14))
KNEES = np.array([3, 9])


def conservative(robot):
    """Intersect the MJCF, rev 1.0 URDF and published G1 EDU limits."""
    m = robot.model
    limits = np.minimum(capacity(m), URDF_EFFORT)
    # Unitree lists 0..165 degrees and maximum knee torque 120 Nm on
    # https://www.unitree.com/g1/ for EDU. The model allows -5 degrees and
    # 139 Nm. Keep the stricter values on both knees. Motor and joint indices
    # differ by one because of the floating base.
    limits[KNEES] = np.minimum(limits[KNEES], 120.0)
    m.jnt_range[KNEES + 1, 0] = np.maximum(m.jnt_range[KNEES + 1, 0], 0.0)
    m.jnt_range[KNEES + 1, 1] = np.minimum(m.jnt_range[KNEES + 1, 1], np.deg2rad(165.0))
    # The EDU overview quotes +/-154 degrees for hip pitch and +/-158 for yaw.
    for pair, degree in (((0, 6), 154.0), ((2, 8), 158.0)):
        ids = np.array(pair) + 1
        m.jnt_range[ids, 0] = np.maximum(m.jnt_range[ids, 0], -np.deg2rad(degree))
        m.jnt_range[ids, 1] = np.minimum(m.jnt_range[ids, 1], np.deg2rad(degree))
    m.actuator_ctrlrange[:] = np.c_[-limits, limits]
    m.jnt_actfrcrange[1:] = np.c_[-limits, limits]
    return robot


@dataclass(frozen=True)
class Environment:
    timestep: float = 0.001
    friction: float = 0.8
    time_constant: float = 0.007
    impratio: float = 8.0
    gravity: float = 9.81
    mass_factor: float = 1.0
    inertia_factor: float = 1.0
    armature_factor: float = 1.0
    motor_strength: float = 1.0
    slope: float = 0.0
    use_rotor_model: bool = False
    stock_contact: bool = False
    mesh_contact: bool = False
    pad_contact: bool = False
    damping_factor: float = 1.0
    frictionloss_factor: float = 1.0
    torso_forward: float = 0.0
    torso_side: float = 0.0

    def __post_init__(self):
        if self.mesh_contact and self.pad_contact:
            raise ValueError("Select at most one alternate foot model")
        positive = (
            self.timestep,
            self.friction,
            self.impratio,
            self.time_constant,
            self.mass_factor,
            self.inertia_factor,
            self.motor_strength,
        )
        if (
            not all(np.isfinite(x) and x > 0.0 for x in positive)
            or min(
                self.armature_factor, self.damping_factor, self.frictionloss_factor, self.gravity
            )
            < 0.0
        ):
            raise ValueError("Invalid physical parameters")
        if self.timestep > self.time_constant / 2 and not self.stock_contact:
            raise ValueError("Contact time constant must span at least two physics steps")


def rotor_inertias():
    """Nominal reflected rotor inertias from Unitree's G1 mjlab constants."""

    def two_stage(values, a, b):
        return np.dot(np.array(values) * 1.0e-4, np.square([a * b, b, 1.0]))

    small = two_stage([0.139, 0.017, 0.169], 1 + 46 / 18, 1 + 56 / 16)
    fast = two_stage([0.489, 0.098, 0.533], 4.5, 1 + 48 / 22)
    big = two_stage([0.489, 0.109, 0.738], 4.5, 5)
    wrist = two_stage([0.068, 0.0, 0.0], 5, 5)
    return np.array(
        [fast, big, fast, big, 2 * small, 2 * small] * 2
        + [fast, 2 * small, 2 * small]
        + ([small] * 5 + [wrist] * 2) * 2
    )


def floor_scene(root):
    # Ground contacts for the factory soles and other solid robot geoms. Bits
    # 2 and 4 identify extra shoe hulls used for self-collision only.
    ET.SubElement(
        root.find("worldbody"),
        "geom",
        name="floor",
        type="plane",
        size="0 0 0.05",
        contype="8",
        conaffinity="1",
        priority="1",
    )


def sole_mesh_scene(root):
    """Use the convex sole mesh against the floor in place of the eight spheres."""
    floor_scene(root)
    for geo in root.find("worldbody").iter("geom"):
        if geo.get("name") == "floor":
            geo.set("conaffinity", "0")
        elif geo.get("contype", "1") != "0" and geo.get("type", "sphere") != "sphere":
            geo.set("conaffinity", str(int(geo.get("conaffinity", "1")) | 8))


def sole_pad_scene(root):
    """Replace point soles by flat heel and forefoot pads inside the shoe outline."""
    floor_scene(root)
    world = root.find("worldbody")
    for geo in world.iter("geom"):
        if geo.get("name") == "floor":
            geo.set("conaffinity", "0")
        elif geo.get("contype", "1") == "1" and geo.get("type", "sphere") != "sphere":
            geo.set("conaffinity", str(int(geo.get("conaffinity", "1")) | 8))
    for side in ["left", "right"]:
        ankle = world.find(f".//body[@name='{side}_ankle_roll_link']")
        for name, x, half_length, w in [
            ("heel", -0.033, 0.028, 0.028),
            ("toe", 0.090, 0.045, 0.033),
        ]:
            ET.SubElement(
                ankle,
                "geom",
                name=f"{side}_{name}_pad",
                type="box",
                density="0",
                size=f"{half_length} {w} .004",
                pos=f"{x} 0 -.0314",
                contype="0",
                conaffinity="8",
            )


def configure(robot, env):
    conservative(robot)
    m = robot.model
    if env.use_rotor_model:
        m.dof_armature[6:] = rotor_inertias()
    m.dof_armature[6:] *= env.armature_factor
    m.dof_damping[6:] *= env.damping_factor
    m.dof_frictionloss[6:] *= env.frictionloss_factor
    m.body_ipos[m.body("torso_link").id, :2] += [env.torso_forward, env.torso_side]
    m.body_mass[1:] *= env.mass_factor
    m.body_inertia[1:] *= env.inertia_factor * env.mass_factor
    m.opt.timestep = env.timestep
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.gravity[:] = [0.0, 0.0, -env.gravity]
    m.opt.tolerance = 1e-10
    m.opt.iterations = 70
    m.actuator_ctrlrange[:] *= env.motor_strength
    m.jnt_actfrcrange[1:] *= env.motor_strength
    if not env.stock_contact:
        m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        m.opt.impratio = env.impratio
    mj.mj_setConst(m, robot.data)
    mj.mj_resetData(m, robot.data)


def nominal(rotors=False):
    robot = Robot(shoes=True)
    configure(robot, Environment(use_rotor_model=rotors))
    return robot


class Plant(Robot):
    def __init__(self, env=Environment()):
        scene = (
            sole_mesh_scene
            if env.mesh_contact
            else sole_pad_scene
            if env.pad_contact
            else floor_scene
        )
        super().__init__(studio=scene, shoes=True)
        self.env = env
        configure(self, env)
        m = self.model
        self.floor = m.geom("floor").id
        if env.slope:
            s = np.deg2rad(env.slope) / 2
            m.geom_quat[self.floor] = [np.cos(s), 0, np.sin(s), 0]
        m.geom_friction[self.floor, 0] = env.friction
        if not env.stock_contact:
            m.geom_solref[self.floor] = [env.time_constant, 1.0]
            m.geom_solimp[self.floor, :3] = [0.93, 0.98, 0.001]
        self.limit = capacity(m)
        self.foot_map = np.full(m.ngeom, -1, int)
        self.foot_map[self.soles.ravel()] = np.arange(8)
        if env.mesh_contact:
            for side, body in enumerate(self.feet):
                mesh = (m.geom_bodyid == body) & (m.geom_type == mj.mjtGeom.mjGEOM_MESH)
                self.foot_map[mesh] = -2 - side
        if env.pad_contact:
            for i, side in enumerate(["left", "right"]):
                for name in ["heel", "toe"]:
                    self.foot_map[m.geom(f"{side}_{name}_pad").id] = -2 - i
        assert m.nv == 35 and m.nu == 29 and m.neq == 0 and m.nmocap == 0
        assert m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE
        assert (m.body_gravcomp == 0).all()

    def initialize(self, qpos, qvel=None):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        if qvel is not None:
            self.data.qvel[:] = qvel
        mj.mj_forward(self.model, self.data)

    def step(self, torque):
        self.data.ctrl[:] = torque
        mj.mj_step(self.model, self.data)
