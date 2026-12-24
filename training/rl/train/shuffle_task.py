"""Dance-tracking variant of mjlab's G1 tracking task (mjlab 1.6.2 stays unmodified).

Every departure from `Mjlab-Tracking-Flat-Unitree-G1-No-State-Estimation` is in this file.
The robot is rebuilt with the inertias, limits, joint friction and sole spheres of the common
evaluation plant (plant_model.json, written by dump_plant.py).
"""

import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import torch

from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.lab_api.math import quat_box_minus, quat_apply, quat_apply_inverse, quat_error_magnitude, quat_inv, quat_mul

PLANT = json.loads(Path(__file__).with_name("plant_model.json").read_text())
JOINTS = list(PLANT["joints"])  # contract / SDK / MJCF order; mjlab's joint order is the same
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
SOLES = r"^(left|right)_foot[1-4]_collision$"


# --- robot -----------------------------------------------------------------------------------
def plant_spec() -> mujoco.MjSpec:
    """mjlab's G1 geometry with the evaluation plant's bodies, joints and soles."""
    spec = g1.get_spec()
    shift = {}
    for name, p in PLANT["bodies"].items():
        b = spec.body(name)
        if name != "pelvis":  # free body, its position is state
            shift[name] = [n - o for n, o in zip(p["pos"], b.pos)]
            b.pos, b.quat = p["pos"], p["quat"]
        b.explicitinertial = True
        b.mass, b.ipos, b.iquat, b.inertia = p["mass"], p["ipos"], p["iquat"], p["inertia"]
        b.fullinertia = [float("nan")] * 6
    # The plant's torso frame sits 1 cm higher (waist links of rev 1.0 are split differently);
    # the shoulders are 1 cm lower in it, so the outer geometry is the same. Keep it in place.
    dz = shift["waist_roll_link"][2] + shift["torso_link"][2]
    for item in [*spec.body("torso_link").geoms, *spec.body("torso_link").sites]:
        if hasattr(item, "fromto") and math.isfinite(item.fromto[0]):
            f = list(item.fromto)
            item.fromto = [f[0], f[1], f[2] - dz, f[3], f[4], f[5] - dz]
            continue
        item.pos = [item.pos[0], item.pos[1], item.pos[2] - dz]
    for name, p in PLANT["joints"].items():
        j = spec.joint(name)
        j.range = p["range"]
        j.armature, j.frictionloss = p["armature"], p["frictionloss"]
        j.damping = [p["damping"], 0.0, 0.0] if hasattr(j.damping, "__len__") else p["damping"]
    c = PLANT["contact"]
    for geom in list(spec.geoms):
        if "_foot" in geom.name and geom.name.endswith("_collision"):
            spec.delete(geom)
        elif geom.name.endswith("_collision"):
            geom.contype, geom.conaffinity, geom.condim = 1, 3, 1
            # The stock capsules are fatter than the meshes: hands hanging at the hips touch them
            # by up to 16 mm in a reference that is collision-free with the plant's hulls.
            size = {"hip": 0.052, "hand": 0.029}.get(geom.name.split("_")[1])
            if size:
                geom.size = [size, 0, 0]
    for side in ("left", "right"):
        ankle = spec.body(f"{side}_ankle_roll_link")
        foot = PLANT["feet"][side]
        for i, pos in enumerate(foot["pos"]):
            ankle.add_geom(
                name=f"{side}_foot{i + 1}_collision",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[foot["radius"], 0, 0],
                pos=pos,
                group=3,
                density=0,
                contype=1,
                conaffinity=1,
                condim=3,
                priority=1,
                friction=c["friction"],
                # 7 ms in the plant; MuJoCo needs two physics steps (2 x 5 ms) here.
                solref=[0.010, 1.0],
                solimp=c["solimp"],
            )
        # Shoe outline for contact with the other foot and legs only (bit 2), never the floor.
        for i, y in enumerate((-0.024, 0.0, 0.024)):
            long = 0.128 if y == 0 else 0.110
            ankle.add_geom(
                name=f"{side}_shoe{i + 1}_collision",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=[0.013, 0, 0],
                fromto=[-0.050, y * 0.75, -0.021, long, y, -0.021],
                group=3,
                density=0,
                contype=2,
                conaffinity=2,
                condim=1,
            )
    return spec


DAMPING = 0.5
"""Share of mjlab's joint damping gain (its damping ratio 2 becomes 1). With the stock value the PD loop
alone rings at the light ankle-roll joints once command delay and motor lag reach 6 + 6 ms in the 1 kHz
plant (gain_margin.py). At half it is stable there, and grows only slowly at 8 + 8 ms."""


def _actuators(ankle_pitch_damping: float = DAMPING):
    """Stock stiffness, split by the plant's torque limits."""
    out = []
    for base in g1.G1_ARTICULATION.actuators:
        by_effort: dict[float, list[str]] = {}
        for name in JOINTS:
            if any(re.fullmatch(e, name) for e in base.target_names_expr):
                by_effort.setdefault(PLANT["joints"][name]["effort"], []).append(name)
        for effort, names in by_effort.items():
            out.append(
                replace(
                    base,
                    target_names_expr=tuple(names),
                    effort_limit=effort,
                    armature=None,  # keep the plant's values from plant_spec
                    damping=DAMPING * base.damping,
                )
            )
    # Ankle pitch rings at 8 to 15 Hz (impacts.py): its damping share can be set apart from the rest.
    if ankle_pitch_damping != DAMPING:
        split = []
        for a in out:
            pitch = tuple(n for n in a.target_names_expr if "ankle_pitch" in n)
            rest = tuple(n for n in a.target_names_expr if "ankle_pitch" not in n)
            if rest:
                split.append(replace(a, target_names_expr=rest))
            if pitch:
                split.append(replace(a, target_names_expr=pitch, damping=a.damping * ankle_pitch_damping / DAMPING))
        out = split
    assert sum(len(a.target_names_expr) for a in out) == 29
    return tuple(out)


def robot_cfg(ankle_pitch_damping: float = DAMPING) -> EntityCfg:
    return EntityCfg(
        init_state=g1.KNEES_BENT_KEYFRAME,
        spec_fn=plant_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=_actuators(ankle_pitch_damping), soft_joint_pos_limit_factor=0.97
        ),
    )


# --- command ---------------------------------------------------------------------------------
class DanceCommand(MotionCommand):
    """Stock adaptive sampling, but a fixed share of resets is uniform or at the very start."""

    cfg: "DanceCommandCfg"

    def _adaptive_sampling(self, env_ids):
        super()._adaptive_sampling(env_ids)
        u = torch.rand(len(env_ids), device=self.device)
        last = self.motion.time_step_total - 1
        uniform = u < self.cfg.uniform_share
        self.time_steps[env_ids[uniform]] = torch.randint(
            0, last, (int(uniform.sum()),), device=self.device
        )
        self.time_steps[env_ids[u > 1.0 - self.cfg.start_share]] = 0
        if self._practises():  # the hard passages, started from the reference
            hard = torch.rand(len(env_ids), device=self.device) < self.cfg.focus_share / 2
            frames = torch.where(self._focus())[0]
            self.time_steps[env_ids[hard]] = frames[torch.randint(0, len(frames), (int(hard.sum()),), device=self.device)]

    def _practises(self):
        return any(b > a for a, b in zip(self.cfg.focus[::2], self.cfg.focus[1::2]))

    def _focus(self):
        """True for every frame inside one of the passages (T0 T1 T0 T1 ... in seconds)."""
        if not hasattr(self, "_hard"):
            n = self.motion.time_step_total
            self._hard = torch.zeros(n, dtype=torch.bool, device=self.device)
            for a, b in zip(self.cfg.focus[::2], self.cfg.focus[1::2]):
                self._hard[round(a / self._env.step_dt):min(n - 1, round(b / self._env.step_dt))] = True
        return self._hard

    def _update_command(self, env_ids=None):
        if env_ids is None and self._practises():
            self._remember()
        super()._update_command(env_ids)
        if env_ids is None and self.cfg.help_iters:
            self._help()

    def help_level(self):
        """1 for the first quarter of help_iters training iterations, then straight down to exactly 0."""
        done = self._env.common_step_counter / 24 / self.cfg.help_iters
        return min(1.0, max(0.0, (1.0 - done) / 0.75))

    def _help(self):
        """TRAINING ONLY: a capped spring from the pelvis to the reference, so that episodes get past a passage
        where every one of them ends. Each robot gets a random part of it, a quarter of them none."""
        if not hasattr(self, "_part"):
            self._part = (torch.rand(self.num_envs, 1, device=self.device) * 4 / 3 - 1 / 3).clamp(min=0.0)
            self._part = torch.where(self._part > 0, self._part, 0.0)
        k = self.help_level()
        if k == 0.0 and getattr(self, "_help_off", False):
            return
        self._help_off = k == 0.0
        cap = lambda x, most: x * (most / x.norm(dim=-1, keepdim=True).clamp(min=most))
        f = 2500.0 * (self.body_pos_w[:, 0] - self.robot_body_pos_w[:, 0]) + 150.0 * (self.body_lin_vel_w[:, 0] - self.robot_body_lin_vel_w[:, 0])
        turn = quat_box_minus(self.body_quat_w[:, 0], self.robot_body_quat_w[:, 0])
        m = 200.0 * turn + 8.0 * (self.body_ang_vel_w[:, 0] - self.robot_body_ang_vel_w[:, 0])
        f, m = torch.nan_to_num(cap(f, 345.0)) * self._part * k, torch.nan_to_num(cap(m, 80.0)) * self._part * k
        self.robot.write_external_wrench_to_sim(f[:, None], m[:, None], body_ids=self.robot.find_bodies("pelvis")[0])

    def _remember(self):
        """Keep some of the policy's own states inside the passage: danced for over 1 s and still on track.
        Must run before the frame counter advances, while the state still belongs to time_steps."""
        if not hasattr(self, "_bank"):
            self._bank, self._bank_t = torch.zeros(16384, 71, device=self.device), torch.zeros(16384, dtype=torch.long, device=self.device)
            self._bank_n = 0
        t = self.time_steps
        ok = self._focus()[t] & (self._env.episode_length_buf > 50)
        ok &= torch.rand(self.num_envs, device=self.device) < 0.02
        ok &= (self.body_pos_w[..., 2] - self.robot_body_pos_w[..., 2]).abs().amax(-1) < 0.2
        i = torch.where(ok)[0][:4096]
        if not len(i):
            return
        x = torch.cat([
            self.robot_body_pos_w[i, 0] - self._env.scene.env_origins[i], self.robot_body_quat_w[i, 0],
            self.robot_body_lin_vel_w[i, 0], self.robot_body_ang_vel_w[i, 0], self.robot_joint_pos[i], self.robot_joint_vel[i],
        ], dim=1)
        at = (self._bank_n + torch.arange(len(i), device=self.device)) % len(self._bank)
        self._bank[at], self._bank_t[at] = x, t[i]
        self._bank_n += len(i)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if getattr(self, "_bank_n", 0) < 1000:
            return
        ids = env_ids[torch.rand(len(env_ids), device=self.device) < self.cfg.focus_share / 2]
        if len(ids):
            k = torch.randint(0, min(self._bank_n, len(self._bank)), (len(ids),), device=self.device)
            x = self._bank[k]
            self.time_steps[ids] = self._bank_t[k]
            self._write_reference_state_to_sim(
                ids, x[:, :3] + self._env.scene.env_origins[ids], x[:, 3:7], x[:, 7:10], x[:, 10:13], x[:, 13:42], x[:, 42:]
            )


@dataclass(kw_only=True)
class DanceCommandCfg(MotionCommandCfg):
    uniform_share: float = 0.25
    start_share: float = 0.05
    help_iters: int = 0
    focus: tuple[float, ...] = (0.0, 0.0)
    """Seconds T0 T1 [T0 T1 ...] of the passages that get focus_share of all resets: half from the reference, half from states
    the policy itself reached there."""
    focus_share: float = 0.3

    def build(self, env):
        return DanceCommand(self, env)


def motion_finished(env, command_name: str) -> torch.Tensor:
    """End of the clip: a time-out (value is bootstrapped), not a teleport inside an episode."""
    cmd = env.command_manager.get_term(command_name)
    return cmd.time_steps >= cmd.motion.time_step_total - 1


# --- rewards ---------------------------------------------------------------------------------
def _feet(cmd):
    return [cmd.cfg.body_names.index(n) for n in FEET]


def feet_position_exp(env, command_name: str, std: float) -> torch.Tensor:
    cmd = env.command_manager.get_term(command_name)
    i = _feet(cmd)
    e = (cmd.body_pos_relative_w[:, i] - cmd.robot_body_pos_w[:, i]).square().sum(-1)
    return torch.exp(-e / std**2).mean(-1)


def feet_height_exp(env, command_name: str, std: float) -> torch.Tensor:
    """World height of each ankle, tight. Without it a policy keeps both feet down: a missed 6 to 12 cm
    step costs little in the other terms (seen on the smoke motion: foot lift 0.00 of the reference)."""
    cmd = env.command_manager.get_term(command_name)
    i = _feet(cmd)
    e = (cmd.body_pos_w[:, i, 2] - cmd.robot_body_pos_w[:, i, 2]).square()
    return torch.exp(-e / std**2).mean(-1)


def feet_height_error(env, command_name: str, no_lift: tuple = ()) -> torch.Tensor:
    """Ankle height error in metres, mean of both feet, linear. feet_height_exp is flat beyond about 8 cm:
    a policy that had learned to keep a foot down got no pull at all towards a 10 to 30 cm lift."""
    cmd = env.command_manager.get_term(command_name)
    i = _feet(cmd)
    return ((cmd.body_pos_w[:, i, 2] - cmd.robot_body_pos_w[:, i, 2]).abs().clamp(max=0.5) * _asked(cmd, env, i, no_lift)).mean(-1)


def joint_error(env, command_name: str, per_speed: float = 0.03) -> torch.Tensor:
    """Mean joint angle error (rad) plus per_speed x mean joint speed error (rad/s), all 29 joints alike.
    The body rewards barely see wrists and elbows: a policy waved wrists up to 57 times as fast as the
    reference and sank into a crouch in the final rest."""
    cmd = env.command_manager.get_term(command_name)
    return (cmd.joint_pos - cmd.robot_joint_pos).abs().mean(-1) + per_speed * (
        cmd.joint_vel - cmd.robot_joint_vel).abs().clamp(max=10.0).mean(-1)


def wrist_speed_error(env, command_name: str) -> torch.Tensor:
    """Mean speed error of the six wrist joints, rad/s. They are 6 of 29 in joint_error and stayed 4 to 5
    times too fast with it."""
    cmd = env.command_manager.get_term(command_name)
    j = [i for i, n in enumerate(JOINTS) if "wrist" in n]
    return (cmd.joint_vel[:, j] - cmd.robot_joint_vel[:, j]).abs().clamp(max=10.0).mean(-1)


def arm_error(env, command_name: str, per_rad: float = 0.1) -> torch.Tensor:
    """Elbow and hand position error in the torso's own frame (m, mean of four, linear) plus per_rad x hand
    orientation error. Joint and body rewards average the arms away: hands stacked at the face were danced
    wide open at 7 degrees mean joint error."""
    cmd = env.command_manager.get_term(command_name)
    n = list(cmd.cfg.body_names); t = n.index("torso_link")
    i = [n.index(f"{s}_{k}_link") for k in ("elbow", "wrist_yaw") for s in ("left", "right")]
    def local(p, q):
        tq = q[:, t:t + 1].expand(-1, 4, -1).reshape(-1, 4)
        return quat_apply_inverse(tq, (p[:, i] - p[:, t:t + 1]).reshape(-1, 3)).view(-1, 4, 3), quat_mul(quat_inv(tq), q[:, i].reshape(-1, 4)).view(-1, 4, 4)
    pr, qr = local(cmd.body_pos_w, cmd.body_quat_w); pp, qp = local(cmd.robot_body_pos_w, cmd.robot_body_quat_w)
    turn = quat_error_magnitude(qr[:, 2:].reshape(-1, 4), qp[:, 2:].reshape(-1, 4)).view(-1, 2)
    return (pr - pp).norm(dim=-1).mean(-1) + per_rad * turn.mean(-1)


# masses (kg) of the plant lumped onto the 14 tracked bodies
_LUMP = dict(pelvis=3.8, hip_roll=3.7, knee=2.8, ankle_roll=0.7, torso=9.9, shoulder_roll=1.7, elbow=1.1, wrist_yaw=0.7)


def balance_error(env, command_name: str, up: float = 0.03) -> torch.Tensor:
    """Horizontal error (m) of the centre of mass relative to the standing foot, only while the reference
    stands on one leg. The same lumped masses are used for both, so their bias cancels."""
    cmd = env.command_manager.get_term(command_name)
    if not hasattr(cmd, "_lump"):
        w = [next(v for k, v in _LUMP.items() if k in b) for b in cmd.cfg.body_names]
        cmd._lump = torch.tensor(w, device=env.device) / sum(w)
    i = _feet(cmd)
    h = _soles(cmd.body_pos_w[:, i], cmd.body_quat_w[:, i], env.device)[1].amin(-1)
    one = ((h > up).sum(-1) == 1).float()
    k = h.argmin(-1)[:, None, None].expand(-1, 1, 2)
    rel = lambda p: (p[..., :2] * cmd._lump[None, :, None]).sum(1) - p[:, i, :2].gather(1, k)[:, 0]  # noqa: E731
    return one * (rel(cmd.body_pos_w) - rel(cmd.robot_body_pos_w)).norm(dim=-1).clamp(max=0.3)


def _asked(cmd, env, i, no_lift):
    """1 per foot, 0 within 0.3 s of a step the reference cannot balance (no_lift: t, foot 0 or 1, t, foot ...)."""
    if not hasattr(cmd, "_asked"):
        m = torch.ones(cmd.motion.time_step_total, 2, device=env.device)
        for t, k in zip(no_lift[::2], no_lift[1::2]):
            m[max(0, round((t - 0.3) / env.step_dt)):round((t + 0.3) / env.step_dt), int(k)] = 0.0
        cmd._asked = m
    return cmd._asked[cmd.time_steps]


def hop_shortfall(env, command_name: str, before: float = 0.16, least: float = 0.01) -> torch.Tensor:
    """What is missing of the reference's hops. In flight (both reference soles over 1 cm up): the missing share of
    the lower foot's clearance. In the last `before` s on the floor: missing upward pelvis speed, m/s. Hops are a few
    frames long, so a policy that bent down and stepped through them lost next to nothing elsewhere."""
    cmd = env.command_manager.get_term(command_name)
    i = _feet(cmd)
    low = lambda p, q: _soles(p, q, env.device)[1].amin((-1, -2))  # noqa: E731
    if not hasattr(cmd, "_takeoff"):
        m = cmd.motion
        fly = low(m.body_pos_w[:, i], m.body_quat_w[:, i]) > least
        n = round(before / env.step_dt)
        soon = torch.stack([torch.cat([fly[k:], fly.new_zeros(k)]) for k in range(1, n + 1)]).any(0)
        cmd._takeoff = soon & ~fly
    want = low(cmd.body_pos_w[:, i], cmd.body_quat_w[:, i])
    have = low(cmd.robot_body_pos_w[:, i], cmd.robot_body_quat_w[:, i])
    air = ((want - have) / want.clamp(min=least)).clamp(0.0, 1.0) * (want > least)
    push = (cmd.body_lin_vel_w[:, 0, 2] - cmd.robot_body_lin_vel_w[:, 0, 2]).clamp(0.0, 2.0)
    return air + push * cmd._takeoff[cmd.time_steps]


def step_shortfall(env, command_name: str, least: float = 0.012, no_lift: tuple = ()) -> torch.Tensor:
    """Share of the reference's sole clearance that is missing, mean of both feet: 1 for a foot left on the
    floor whether the step is 4 or 25 cm high. In metres (feet_height_error) small steps count for nothing."""
    cmd = env.command_manager.get_term(command_name)
    i = _feet(cmd)
    low = lambda p, q: _soles(p, q, env.device)[1].amin(-1)  # noqa: E731
    want = low(cmd.body_pos_w[:, i], cmd.body_quat_w[:, i])
    have = low(cmd.robot_body_pos_w[:, i], cmd.robot_body_quat_w[:, i])
    return (((want - have) / want.clamp(min=least)).clamp(0.0, 1.0) * (want > least) * _asked(cmd, env, i, no_lift)).mean(-1)


def rest_pose_error(env, command_name: str, still: float = 0.25) -> torch.Tensor:
    """Mean angle error (rad) of arms and waist while the reference stands still. In the rests a policy held an
    elbow 26 and a wrist 38 degrees off: a steady offset in a few joints costs little in joint_error."""
    cmd = env.command_manager.get_term(command_name)
    j = [i for i, n in enumerate(JOINTS) if any(k in n for k in ("shoulder", "elbow", "wrist", "waist"))]
    gate = torch.exp(-(cmd.joint_vel.abs().mean(-1) / still) ** 2)
    return gate * (cmd.joint_pos[:, j] - cmd.robot_joint_pos[:, j]).abs().mean(-1)


def feet_orientation_exp(env, command_name: str, std: float) -> torch.Tensor:
    cmd = env.command_manager.get_term(command_name)
    i = _feet(cmd)
    e = quat_error_magnitude(cmd.body_quat_relative_w[:, i], cmd.robot_body_quat_w[:, i]).square()
    return torch.exp(-e / std**2).mean(-1)


def _recentre(cmd, gain: float) -> torch.Tensor:
    """Extra horizontal velocity (m/s, at most 0.3) that walks the pelvis back to its place in the room.
    Without it the velocity rewards punish every step that would undo accumulated drift."""
    k = cmd.cfg.body_names.index("pelvis")
    v = gain * (cmd.body_pos_w[:, k, :2] - cmd.robot_body_pos_w[:, k, :2])
    return v * (0.3 / v.norm(dim=-1, keepdim=True).clamp(min=0.3))


def feet_velocity_error(env, command_name: str, recentre: float = 0.0) -> torch.Tensor:
    """Horizontal velocity error of the feet in the room, m/s, mean of both. This is what makes a slide a
    slide: without it the first Running Man policy planted the supporting foot and ran 2.3 m forward.
    Linear, because exp(-(e/0.6)^2) is flat at the 1.1 m/s error of a planted foot and changed nothing."""
    cmd = env.command_manager.get_term(command_name)
    i = _feet(cmd)
    e = cmd.body_lin_vel_w[:, i, :2] - cmd.robot_body_lin_vel_w[:, i, :2] + _recentre(cmd, recentre)[:, None]
    return e.norm(dim=-1).clamp(max=4.0).mean(-1)


def root_velocity_exp(env, command_name: str, std: float, recentre: float = 0.0) -> torch.Tensor:
    """Horizontal pelvis velocity. Keeps a gradient after the position reward has saturated."""
    cmd = env.command_manager.get_term(command_name)
    k = cmd.cfg.body_names.index("pelvis")
    e = cmd.body_lin_vel_w[:, k, :2] - cmd.robot_body_lin_vel_w[:, k, :2] + _recentre(cmd, recentre)
    e = e.square().sum(-1)
    return torch.exp(-e / std**2)


def hard_landing(env, sensor_name: str, limit: float) -> torch.Tensor:
    """Floor force of each foot above `limit` body weights, worst physics step, in body weights."""
    force = env.scene[sensor_name].data.force_history.norm(dim=-1).amax(-1) / (35.112 * 9.81)
    return (force - limit).clamp(0.0, 8.0).sum(-1)


def _soles(pos, quat, dev):
    """World position of the four sole points of both feet, relative offsets too: [B, 2, 4, 3]."""
    r = PLANT["feet"]["left"]["radius"]
    off = torch.tensor([PLANT["feet"][k]["pos"] for k in ("left", "right")], device=dev)
    q = quat[:, :, None].expand(-1, -1, 4, -1)
    arm = quat_apply(q.reshape(-1, 4), off.expand(len(pos), -1, -1, -1).reshape(-1, 3)).reshape(len(pos), 2, 4, 3)
    return arm, pos[:, :, None, 2] + arm[..., 2] - r


def fast_touchdown(env, command_name: str, v0: float = 0.5, brake: float = 20.0) -> torch.Tensor:
    """Downward sole speed (m/s) above what can still be stopped before the floor at `brake` m/s2.
    High steps stay free; only the last centimetres must be slow. Hitting the floor at 2.4 m/s gave 15 body
    weights where the reference comes down at 1.5 to 1.7."""
    cmd = env.command_manager.get_term(command_name)
    i = _feet(cmd)
    arm, h = _soles(cmd.robot_body_pos_w[:, i], cmd.robot_body_quat_w[:, i], env.device)
    w = cmd.robot_body_ang_vel_w[:, i][:, :, None].expand_as(arm)
    vz = cmd.robot_body_lin_vel_w[:, i, 2][:, :, None] + torch.cross(w, arm, dim=-1)[..., 2]
    allowed = (v0**2 + 2 * brake * h.clamp(min=0.0)).sqrt()
    return (-vz - allowed).clamp(0.0, 4.0).amax(-1).sum(-1)


def extra_flight(env, command_name: str) -> torch.Tensor:
    """1 while both feet are over 1.5 cm up although the reference has a foot on the floor."""
    cmd = env.command_manager.get_term(command_name)
    i = _feet(cmd)
    ref = _soles(cmd.body_pos_w[:, i], cmd.body_quat_w[:, i], env.device)[1].amin((-1, -2))
    own = _soles(cmd.robot_body_pos_w[:, i], cmd.robot_body_quat_w[:, i], env.device)[1].amin((-1, -2))
    return ((own > 0.015) & (ref < 0.01)).float()


class AnkleRinging:
    """Squared step-to-step change of the ankle joint velocity error, (rad/s)^2, summed over four joints.
    Acts on the motion, not on the action: smoothing the targets did not reduce the buzz."""

    def __init__(self, cfg, env):
        self.j = [JOINTS.index(f"{s}_ankle_{a}_joint") for s in ("left", "right") for a in ("pitch", "roll")]
        self.last = torch.zeros(env.num_envs, 4, device=env.device)
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self.fresh[slice(None) if env_ids is None else env_ids] = True

    def __call__(self, env, command_name: str) -> torch.Tensor:
        cmd = env.command_manager.get_term(command_name)
        e = (cmd.robot_joint_vel - cmd.joint_vel)[:, self.j]
        d = torch.where(self.fresh[:, None], torch.zeros_like(e), e - self.last)
        self.last, self.fresh[:] = e.clone(), False
        return d.square().sum(-1).clamp(max=200.0)


# --- observations -----------------------------------------------------------------------------
PREVIEW = (5, 10, 20)  # frames after the commanded one: 0.1, 0.2 and 0.4 s


def reference_preview(env, command_name: str) -> torch.Tensor:
    """What the choreography does next, from the reference alone (no robot state): for each PREVIEW
    offset, 29 joint angles, pelvis height, pelvis horizontal velocity in the reference torso's
    heading frame, and both ankle heights. The last frame is held past the end."""
    cmd = env.command_manager.get_term(command_name)
    if not hasattr(cmd, "preview_table"):
        mo, names = cmd.motion, cmd.cfg.body_names
        pelvis, torso = names.index("pelvis"), names.index("torso_link")
        q = mo.body_quat_w[:, torso]
        yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        v, c, sn = mo.body_lin_vel_w[:, pelvis], yaw.cos(), yaw.sin()
        cmd.preview_table = torch.cat(
            [mo.joint_pos, mo.body_pos_w[:, pelvis, 2:3], (c * v[:, 0] + sn * v[:, 1])[:, None],
             (c * v[:, 1] - sn * v[:, 0])[:, None], mo.body_pos_w[:, _feet(cmd), 2]], dim=1)
    last = cmd.motion.time_step_total - 1
    return torch.cat([cmd.preview_table[(cmd.time_steps + k).clamp(max=last)] for k in PREVIEW], dim=1)


# --- motors ----------------------------------------------------------------------------------
@requires_model_fields("actuator_forcerange")
def motor_strength(env, env_ids, lo: float, hi: float):
    """Per-motor strength. PlantMotorAction multiplies the plant's torque limits by it."""
    env.motor_strength = lo + (hi - lo) * torch.rand((env.num_envs, 29), device=env.device)


@dataclass(kw_only=True)
class PlantMotorActionCfg(JointPositionActionCfg):
    min_delay_steps: int = 0
    max_delay_steps: int = 2
    """Target delay in 5 ms physics steps, drawn per episode. The plant has 2 ms + 3 ms of lag."""

    def build(self, env):
        return PlantMotorAction(self, env)


class PlantMotorAction(JointPositionAction):
    """Joint position targets through the common plant's motor model (dance/physics/rollout.bounded):
    torque-speed curve and the shared ankle/waist budgets, by setting each force range every physics
    step. MuJoCo then clips the implicit PD torque to it."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        assert list(self._target_names) == JOINTS
        dev, n = self.device, self.num_envs
        joints = PLANT["joints"].values()
        self._effort = torch.tensor([p["effort"] for p in joints], device=dev)
        self._speed = torch.tensor([p["speed"] for p in joints], device=dev)
        self._pairs = torch.tensor(PLANT["pairs"], device=dev)
        m = env.sim.mj_model
        of_joint = {m.joint(int(m.actuator_trnid[i, 0])).name.split("/")[-1]: i for i in range(m.nu)}
        self._ctrl = torch.tensor([of_joint[name] for name in JOINTS], device=dev)
        self._lag = torch.zeros(n, dtype=torch.long, device=dev)
        self._past = torch.zeros(cfg.max_delay_steps + 1, n, 29, device=dev)
        self._fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self._rows = torch.arange(n, device=dev)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._fresh[ids] = True
        self._lag[ids] = torch.randint_like(
            self._lag[ids], self.cfg.min_delay_steps, self.cfg.max_delay_steps + 1
        )

    def apply_actions(self):
        data, model = self._entity.data, self._env.sim.model
        target = self._processed_actions - data.encoder_bias
        # After a reset there is no older command: hold the first one.
        self._past = torch.roll(self._past, 1, 0)
        self._past[0] = target
        self._past[:, self._fresh] = target[self._fresh]
        self._fresh[:] = False
        target = self._past[self._lag, self._rows]
        q, dq = data.joint_pos, data.joint_vel
        cap = self._effort * self._env.motor_strength * (1 - dq.abs() / self._speed).clamp_min(0)
        kp = model.actuator_gainprm[:, self._ctrl, 0]
        kd = -model.actuator_biasprm[:, self._ctrl, 2]
        want = (kp * (target - q) - kd * dq).abs().minimum(cap)
        a, b = self._pairs[:, 0], self._pairs[:, 1]
        used = want[:, a] / cap[:, a].clamp_min(1e-8) + want[:, b] / cap[:, b].clamp_min(1e-8)
        over = used.clamp_min(1.0)
        cap = cap.clone()
        cap[:, a] = torch.where(used > 1, want[:, a] / over, cap[:, a])
        cap[:, b] = torch.where(used > 1, want[:, b] / over, cap[:, b])
        cap = cap.clamp_min(1e-3)
        model.actuator_forcerange[:, self._ctrl, 0] = -cap
        model.actuator_forcerange[:, self._ctrl, 1] = cap
        self._entity.set_joint_position_target(target, joint_ids=self._target_ids)


# --- environment -----------------------------------------------------------------------------
def env_cfg(
    motion_file: str,
    num_envs: int = 4096,
    play: bool = False,
    state_estimation: bool = False,
    plant_robot: bool = True,
    feet_std: float = 0.10,
    rand: float = 1.0,
    root_weight: float = 0.5,
    lift_weight: float = 1.0,
    slide_weight: float = 0.0,
    impact_weight: float = 0.0,
    friction_lo: float = 0.5,
    preview: bool = False,
    episode_s: float = 10.0,
    recentre: float = 0.0,
    touchdown_weight: float = 0.0,
    flight_weight: float = 0.0,
    ringing_weight: float = 0.0,
    ankle_damping: float = DAMPING,
    lift_error_weight: float = 0.0,
    joint_weight: float = 0.0,
    wrist_weight: float = 0.0,
    rest_weight: float = 0.0,
    step_weight: float = 0.0,
    arm_weight: float = 0.0,
    hop_weight: float = 0.0,
    ee_limit: float = 0.0,
    start_share: float = 0.05,
    help_iters: int = 0,
    no_lift: tuple = (),
    balance_weight: float = 0.0,
    touch_force: float = 10.0,
    focus_share: float = 0.3,
    focus: tuple[float, ...] = (0.0, 0.0),
):
    """rand scales the width of every dynamics randomization and push (0 = none). feet_std (m) sets how
    strictly foot positions are followed. root_weight is mjlab's reward on world torso position."""
    cfg = unitree_g1_flat_tracking_env_cfg(has_state_estimation=state_estimation, play=play)
    cfg.scene.num_envs = num_envs
    stock = cfg.commands["motion"]
    stock.motion_file = motion_file
    if not plant_robot:  # pure stock robot and settings, kept for ablations and converter tests
        return cfg

    # The plant's friction cone. About 20% slower than the stock pyramid, but slides are choreography.
    cfg.sim.mujoco.cone, cfg.sim.mujoco.impratio = "elliptic", PLANT["contact"]["impratio"]
    cfg.scene.entities = {"robot": robot_cfg(ankle_damping)}
    act = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = PlantMotorActionCfg(
        entity_name="robot", actuator_names=(".*",), scale=act.scale,
        min_delay_steps=int(play), max_delay_steps=1 if play else 2,
    )
    kw = {k: getattr(stock, k) for k in stock.__dataclass_fields__}
    cfg.commands["motion"] = DanceCommandCfg(**kw, focus=(0.0, 0.0) if play else focus, focus_share=focus_share, start_share=start_share, help_iters=0 if play else help_iters)
    cfg.commands["motion"].debug_vis = False
    cfg.terminations["motion_end"] = TerminationTermCfg(
        func=motion_finished, params={"command_name": "motion"}, time_out=True
    )

    # Running Man lifts a foot 0.31 m: being only 100 ms late already costs 0.25 m of foot height.
    cfg.terminations["ee_body_pos"].params["threshold"] = 0.35

    # Feet carry the choreography, but are 2 of 14 bodies in the stock mean.
    p = {"command_name": "motion"}
    cfg.rewards["feet_pos"] = RewardTermCfg(
        func=feet_position_exp, weight=1.0, params=p | {"std": feet_std}
    )
    cfg.rewards["motion_global_root_pos"].weight = root_weight
    if lift_weight:
        cfg.rewards["feet_height"] = RewardTermCfg(
            func=feet_height_exp, weight=lift_weight, params=p | {"std": 0.04}
        )
    if slide_weight:
        cfg.rewards["feet_velocity"] = RewardTermCfg(
            func=feet_velocity_error, weight=-slide_weight, params=p | {"recentre": recentre}
        )
        cfg.rewards["root_velocity"] = RewardTermCfg(
            func=root_velocity_exp, weight=0.75, params=p | {"std": 0.3, "recentre": recentre}
        )
    if impact_weight:
        cfg.scene.sensors += (
            ContactSensorCfg(
                name="feet_floor",
                primary=ContactMatch(mode="body", pattern=FEET, entity="robot"),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found", "force"),
                reduce="netforce",
                history_length=4,
            ),
        )
        cfg.rewards["hard_landing"] = RewardTermCfg(
            func=hard_landing, weight=-impact_weight, params={"sensor_name": "feet_floor", "limit": 2.0}
        )
    for name, func, w in (
        ("fast_touchdown", fast_touchdown, touchdown_weight), ("extra_flight", extra_flight, flight_weight),
        ("feet_height_error", feet_height_error, lift_error_weight),
        ("joint_error", joint_error, joint_weight),
        ("wrist_speed", wrist_speed_error, wrist_weight),
        ("rest_pose", rest_pose_error, rest_weight),
        ("step_shortfall", step_shortfall, step_weight),
        ("arm_error", arm_error, arm_weight),
        ("hop_shortfall", hop_shortfall, hop_weight),
        ("balance_error", balance_error, balance_weight),
        ("ankle_ringing", AnkleRinging, ringing_weight),
    ):
        if w:
            cfg.rewards[name] = RewardTermCfg(func=func, weight=-w, params=dict(p))
    for name in ("feet_height_error", "step_shortfall"):
        if name in cfg.rewards:
            cfg.rewards[name].params["no_lift"] = tuple(no_lift)
    if ee_limit:  # early end of a training episode when a hand or foot is this far off in height
        cfg.terminations["ee_body_pos"].params["threshold"] = ee_limit
    cfg.rewards["self_collisions"].params["force_threshold"] = touch_force
    cfg.rewards["feet_ori"] = RewardTermCfg(
        func=feet_orientation_exp, weight=0.5, params=p | {"std": 0.30}
    )

    if not play:
        cfg.episode_length_s = episode_s
    if preview:
        term = ObservationTermCfg(func=reference_preview, params=dict(p))
        cfg.observations["actor"].terms["preview"] = term
        cfg.observations["critic"].terms["preview"] = deepcopy(term)
    if state_estimation and not play:
        # Learn to walk back to the spot: start further from it than the stock 5 cm, and trust it more.
        cfg.commands["motion"].pose_range |= {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}
        for name, r in (("motion_anchor_pos_b", 0.05), ("base_lin_vel", 0.1)):
            cfg.observations["actor"].terms[name].noise = Unoise(n_min=-r, n_max=r)

    ev = cfg.events
    ev["motor_strength"] = EventTermCfg(
        mode="startup", func=motor_strength, params={"lo": 1.0 if play else 0.85, "hi": 1.0}
    )
    if play:
        for name in ("base_com", "encoder_bias", "foot_friction"):
            ev.pop(name)
        cfg.commands["motion"].joint_position_range = (0.0, 0.0)
        return cfg
    ev["foot_friction"].params["asset_cfg"].geom_names = SOLES
    ev["foot_friction"].params["ranges"] = (friction_lo, 1.0)
    ev["base_com"].params["ranges"] = {0: (-0.03, 0.03), 1: (-0.03, 0.03), 2: (-0.03, 0.03)}
    ev["push_robot"].interval_range_s = (2.0, 5.0)
    robot = SceneEntityCfg("robot")
    ev["link_mass"] = EventTermCfg(  # mass and inertia x exp(2a) = 0.90 .. 1.11 per link
        mode="startup",
        func=dr.pseudo_inertia,
        params={"alpha_range": (-0.05, 0.05), "asset_cfg": SceneEntityCfg("robot", body_names=(".*",))},
    )
    ev["motor_gain"] = EventTermCfg(
        mode="startup",
        func=dr.pd_gains,
        params={"kp_range": (0.85, 1.1), "kd_range": (0.85, 1.1), "asset_cfg": robot},
    )
    ev["armature"] = EventTermCfg(  # rotor inertia, as in common plant v2
        mode="startup",
        func=dr.joint_armature,
        params={"ranges": (0.7, 1.2), "operation": "scale", "asset_cfg": robot},
    )
    ev["joint_friction"] = EventTermCfg(
        mode="startup",
        func=dr.joint_friction,
        params={"ranges": (0.25, 1.75), "operation": "scale", "asset_cfg": robot},
    )
    if rand != 1.0:
        def about(r, mid):
            return (mid + rand * (r[0] - mid), mid + rand * (r[1] - mid))

        for name, key, mid in (
            ("foot_friction", "ranges", 0.8), ("motor_gain", "kp_range", 1.0), ("motor_gain", "kd_range", 1.0),
            ("armature", "ranges", 1.0), ("joint_friction", "ranges", 1.0), ("link_mass", "alpha_range", 0.0),
            ("encoder_bias", "bias_range", 0.0),
        ):
            ev[name].params[key] = about(ev[name].params[key], mid)
        ev["motor_strength"].params["lo"] = 1 - rand * 0.15
        ev["base_com"].params["ranges"] = {k: about(v, 0.0) for k, v in ev["base_com"].params["ranges"].items()}
        push = ev["push_robot"].params
        push["velocity_range"] = {k: about(v, 0.0) for k, v in push["velocity_range"].items()}
    return cfg


def agent_cfg(name: str, max_iterations: int):
    cfg = unitree_g1_tracking_ppo_runner_cfg()
    cfg.experiment_name = name
    cfg.logger = "tensorboard"
    cfg.upload_model = False
    cfg.max_iterations = max_iterations
    cfg.save_interval = 250
    return cfg
