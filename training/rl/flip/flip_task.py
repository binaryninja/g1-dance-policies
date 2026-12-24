"""Standing backflip RL task for Unitree G1-29 in mjlab using the exact common plant v2 robot
and motor model (from rl/train/shuffle_task.py).

Key differences from dance tracking (shuffle_task.py):
  1. Singularity-free `flip_preview` observation (uses torso-frame gravity & velocities instead of
     Euler yaw atan2, which has a discontinuity at +/-90 deg pitch).
  2. Non-foot floor contact termination and penalty (head/torso/knees/hands may never touch floor).
  3. Flip-calibrated termination margins so explosive takeoff and aerial tuck aren't clipped early.
  4. Support for optional fading pelvis help (strictly training-only, decayed to 0, never in play/eval).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import re
import sys

import torch

TRAIN_DIR = Path(__file__).resolve().parents[1] / "train"
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp import dr, is_terminated
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from shuffle_task import (
    DAMPING,
    FEET,
    JOINTS,
    PLANT,
    SOLES,
    DanceCommandCfg,
    PlantMotorActionCfg,
    agent_cfg,
    feet_orientation_exp,
    feet_position_exp,
    fast_touchdown,
    hard_landing,
    joint_error,
    motion_finished,
    motor_strength,
    plant_spec,
    rest_pose_error,
    wrist_speed_error,
)

FLIP_PREVIEW = (5, 10, 20)  # 0.1, 0.2, 0.4 s lookahead (at 50 Hz)
NON_FOOT_BODIES = r"^(?!.*ankle_roll_link).*$"
HISTORY = 10
HISTORY_TERMS = ("motion_anchor_ori_b", "base_ang_vel", "joint_pos", "joint_vel", "actions", "gravity")


def real_gravity(env) -> torch.Tensor:
    """Projected gravity in pelvis frame: continuous on S^2 through full 360-deg backflips."""
    return env.scene["robot"].data.projected_gravity_b


def flip_robot_cfg(ankle_pitch_damping: float = 0.75) -> EntityCfg:
    """Same common plant v2 robot spec and conservative torque limits, with slightly firmer PD gains
    on hip_pitch, knee, waist_pitch, and shoulder_pitch so explosive flip torques don't require huge
    position target overshoots (still strictly bounded by PlantMotorAction / Drive envelope!)."""
    kp_boost = {
        "hip_pitch": 2.0,
        "knee": 1.4,
        "waist_pitch": 1.8,
        "shoulder_pitch": 2.0,
    }
    out = []
    for base in g1.G1_ARTICULATION.actuators:
        for name in JOINTS:
            if any(re.fullmatch(e, name) for e in base.target_names_expr):
                effort = PLANT["joints"][name]["effort"]
                mult = next((v for k, v in kp_boost.items() if k in name), 1.0)
                stiff = base.stiffness * mult
                # Keep damping ratio ~1.0 (sqrt(mult) scaling); ankle pitch uses ankle_pitch_damping
                d_share = ankle_pitch_damping if "ankle_pitch" in name else DAMPING
                damp = base.damping * d_share * (mult ** 0.5)
                out.append(
                    replace(
                        base,
                        target_names_expr=(name,),
                        effort_limit=effort,
                        armature=None,
                        stiffness=stiff,
                        damping=damp,
                    )
                )
    assert len(out) == 29
    return EntityCfg(
        init_state=g1.KNEES_BENT_KEYFRAME,
        spec_fn=plant_spec,
        articulation=EntityArticulationInfoCfg(actuators=tuple(out), soft_joint_pos_limit_factor=0.97),
    )


def flip_preview(env, command_name: str) -> torch.Tensor:
    """Singularity-free lookahead of the reference motion at FLIP_PREVIEW offsets.

    For each offset: 29 joint positions, pelvis height z (1), torso projected gravity (3),
    torso linear velocity in torso frame (3), torso angular velocity in torso frame (3) -> 39 dims.
    Completely continuous through full 360-degree pitch/roll rotations.
    """
    cmd = env.command_manager.get_term(command_name)
    if not hasattr(cmd, "flip_preview_table"):
        mo, names = cmd.motion, cmd.cfg.body_names
        pelvis = names.index("pelvis")
        torso = names.index("torso_link")
        q_t = mo.body_quat_w[:, torso]  # (T, 4) WXYZ
        grav = torch.tensor([0.0, 0.0, -1.0], device=q_t.device, dtype=q_t.dtype).expand(len(q_t), 3)
        g_b = quat_apply_inverse(q_t, grav)
        v_b = quat_apply_inverse(q_t, mo.body_lin_vel_w[:, torso])
        w_b = quat_apply_inverse(q_t, mo.body_ang_vel_w[:, torso])
        cmd.flip_preview_table = torch.cat(
            [mo.joint_pos, mo.body_pos_w[:, pelvis, 2:3], g_b, v_b, w_b], dim=1
        )
    last = cmd.motion.time_step_total - 1
    return torch.cat([cmd.flip_preview_table[(cmd.time_steps + k).clamp(max=last)] for k in FLIP_PREVIEW], dim=1)


def non_foot_contact(env, sensor_name: str, threshold: float = 5.0) -> torch.Tensor:
    """True if any non-foot body contacts the floor with force > threshold (N)."""
    force = env.scene[sensor_name].data.force_history.norm(dim=-1).amax(-1)  # (B, n_bodies)
    return (force > threshold).any(dim=-1)


def non_foot_contact_cost(env, sensor_name: str, threshold: float = 1.0) -> torch.Tensor:
    force = env.scene[sensor_name].data.force_history.norm(dim=-1).amax(-1)
    return (force > threshold).float().sum(dim=-1)


def flip_env_cfg(
    motion_file: str,
    num_envs: int = 4096,
    play: bool = False,
    state_estimation: bool = True,
    real: bool = False,
    rand: float = 0.5,
    ankle_damping: float = 0.75,
    episode_s: float = 5.0,
    start_share: float = 0.20,
    uniform_share: float = 0.30,
    focus: tuple[float, ...] = (0.75, 2.25),
    focus_share: float = 0.25,
    help_iters: int = 0,
    impact_weight: float = 0.25,
    impact_limit_bw: float = 5.0,
    touchdown_weight: float = 0.0,
    fall_penalty: float = 0.0,
    self_col_weight: float = -1.5,
    self_col_thresh: float = 15.0,
    max_delay_steps: int = 2,
    joint_weight: float = 1.5,
    wrist_weight: float = 0.4,
    rest_weight: float = 3.0,
    root_weight: float = 1.0,
    feet_std: float = 0.14,
    anchor_pos_thresh: float = 0.45,
    anchor_ori_thresh: float = 1.15,
    ee_pos_thresh: float = 0.80,
    action_rate_weight: float = -0.025,
    friction_lo: float = 0.5,
    push_enabled: bool = False,
):
    if real:
        state_estimation = False
    cfg = unitree_g1_flat_tracking_env_cfg(has_state_estimation=state_estimation, play=play)
    cfg.scene.num_envs = num_envs
    stock = cfg.commands["motion"]
    stock.motion_file = motion_file

    # Exact common plant v2 contact cone and robot spec
    cfg.sim.mujoco.cone = "elliptic"
    cfg.sim.mujoco.impratio = PLANT["contact"]["impratio"]
    cfg.scene.entities = {"robot": flip_robot_cfg(ankle_damping)}

    act = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = PlantMotorActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=act.scale,
        min_delay_steps=int(play),
        max_delay_steps=1 if play else max_delay_steps,
    )

    kw = {k: getattr(stock, k) for k in stock.__dataclass_fields__}
    cfg.commands["motion"] = DanceCommandCfg(
        **kw,
        uniform_share=uniform_share,
        start_share=start_share,
        focus=(0.0, 0.0) if play else focus,
        focus_share=0.0 if play else focus_share,
        help_iters=0 if play else help_iters,
    )
    cfg.commands["motion"].debug_vis = False

    # Sensors: feet-floor force + non-foot-floor contact
    cfg.scene.sensors += (
        ContactSensorCfg(
            name="feet_floor",
            primary=ContactMatch(mode="body", pattern=FEET, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            history_length=4,
        ),
        ContactSensorCfg(
            name="non_foot_floor",
            primary=ContactMatch(mode="body", pattern=NON_FOOT_BODIES, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            history_length=4,
        ),
    )

    # Terminations (flip-safe: bad_anchor_ori compares against reference gravity vector!)
    cfg.terminations["motion_end"] = TerminationTermCfg(
        func=motion_finished, params={"command_name": "motion"}, time_out=True
    )
    cfg.terminations["anchor_pos"].params["threshold"] = anchor_pos_thresh
    cfg.terminations["anchor_ori"].params["threshold"] = anchor_ori_thresh
    cfg.terminations["ee_body_pos"].params["threshold"] = ee_pos_thresh
    cfg.terminations["non_foot_floor"] = TerminationTermCfg(
        func=non_foot_contact, params={"sensor_name": "non_foot_floor", "threshold": 5.0}
    )

    # Rewards
    p = {"command_name": "motion"}
    cfg.rewards["action_rate_l2"].weight = action_rate_weight
    cfg.rewards["motion_global_root_pos"].weight = root_weight
    cfg.rewards["motion_global_root_ori"].weight = 1.0  # stronger orientation tracking for crisp 360 flip
    cfg.rewards["motion_body_ang_vel"].weight = 1.2     # encourage clean pitch angular momentum
    cfg.rewards["feet_pos"] = RewardTermCfg(func=feet_position_exp, weight=1.0, params=p | {"std": feet_std})
    cfg.rewards["feet_ori"] = RewardTermCfg(func=feet_orientation_exp, weight=0.6, params=p | {"std": 0.35})
    cfg.rewards["non_foot_floor"] = RewardTermCfg(
        func=non_foot_contact_cost, weight=-1.0, params={"sensor_name": "non_foot_floor", "threshold": 1.0}
    )
    cfg.rewards["self_collisions"].weight = self_col_weight
    cfg.rewards["self_collisions"].params["force_threshold"] = self_col_thresh
    cfg.rewards["joint_limit"].weight = -2.5

    if impact_weight:
        cfg.rewards["hard_landing"] = RewardTermCfg(
            func=hard_landing,
            weight=-impact_weight,
            params={"sensor_name": "feet_floor", "limit": impact_limit_bw},
        )
    if touchdown_weight:
        cfg.rewards["fast_touchdown"] = RewardTermCfg(
            func=fast_touchdown,
            weight=-touchdown_weight,
            params=dict(p),
        )
    if joint_weight:
        cfg.rewards["joint_error"] = RewardTermCfg(func=joint_error, weight=-joint_weight, params=dict(p))
    if wrist_weight:
        cfg.rewards["wrist_speed"] = RewardTermCfg(func=wrist_speed_error, weight=-wrist_weight, params=dict(p))
    if rest_weight:
        cfg.rewards["rest_pose"] = RewardTermCfg(func=rest_pose_error, weight=-rest_weight, params=dict(p))
    if fall_penalty:
        # Per rl/late-commands-training.md: charge points once per early non-timeout termination so strong
        # landing penalties never teach the policy to fall early to avoid touchdown impact costs.
        cfg.rewards["fell"] = RewardTermCfg(func=is_terminated, weight=-fall_penalty / 0.02)

    # Observations: add singularity-free flip_preview!
    prev_term = ObservationTermCfg(func=flip_preview, params=dict(p))
    cfg.observations["actor"].terms["flip_preview"] = prev_term
    cfg.observations["critic"].terms["flip_preview"] = deepcopy(prev_term)

    if not play:
        cfg.episode_length_s = episode_s
    if real:
        # Real-robot mode (rl/late-commands-training.md): drop base_lin_vel and motion_anchor_pos_b,
        # add pelvis projected gravity + 10-step (0.2 s) sensor history, and train with late targets.
        assert not state_estimation
        actor = cfg.observations["actor"].terms
        actor["gravity"] = ObservationTermCfg(func=real_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        for name in HISTORY_TERMS:
            actor[name].history_length = HISTORY
        if not play:
            cfg.commands["motion"].pose_range |= {"x": (-0.15, 0.15), "y": (-0.15, 0.15)}
    if state_estimation and not play:
        cfg.commands["motion"].pose_range |= {"x": (-0.10, 0.10), "y": (-0.10, 0.10)}
        for name, r in (("motion_anchor_pos_b", 0.03), ("base_lin_vel", 0.06)):
            cfg.observations["actor"].terms[name].noise = Unoise(n_min=-r, n_max=r)

    # Dynamics randomization
    ev = cfg.events
    ev["motor_strength"] = EventTermCfg(
        mode="startup", func=motor_strength, params={"lo": 1.0 if play else 1.0 - 0.12 * rand, "hi": 1.0}
    )
    if play:
        for name in ("base_com", "encoder_bias", "foot_friction"):
            ev.pop(name, None)
        cfg.commands["motion"].joint_position_range = (0.0, 0.0)
        return cfg

    if not push_enabled:
        ev.pop("push_robot", None)
    else:
        ev["push_robot"].interval_range_s = (2.5, 5.0)
        push = ev["push_robot"].params
        push["velocity_range"] = {k: (v[0] * 0.4 * rand, v[1] * 0.4 * rand) for k, v in push["velocity_range"].items()}

    ev["foot_friction"].params["asset_cfg"].geom_names = SOLES
    ev["foot_friction"].params["ranges"] = (friction_lo, 1.0)
    ev["base_com"].params["ranges"] = {0: (-0.02 * rand, 0.02 * rand), 1: (-0.02 * rand, 0.02 * rand), 2: (-0.02 * rand, 0.02 * rand)}
    robot = SceneEntityCfg("robot")
    ev["link_mass"] = EventTermCfg(
        mode="startup",
        func=dr.pseudo_inertia,
        params={"alpha_range": (-0.04 * rand, 0.04 * rand), "asset_cfg": SceneEntityCfg("robot", body_names=(".*",))},
    )
    ev["motor_gain"] = EventTermCfg(
        mode="startup",
        func=dr.pd_gains,
        params={"kp_range": (1.0 - 0.10 * rand, 1.0 + 0.08 * rand), "kd_range": (1.0 - 0.10 * rand, 1.0 + 0.08 * rand), "asset_cfg": robot},
    )
    ev["armature"] = EventTermCfg(
        mode="startup",
        func=dr.joint_armature,
        params={"ranges": (1.0 - 0.20 * rand, 1.0 + 0.15 * rand), "operation": "scale", "asset_cfg": robot},
    )
    ev["joint_friction"] = EventTermCfg(
        mode="startup",
        func=dr.joint_friction,
        params={"ranges": (1.0 - 0.50 * rand, 1.0 + 0.50 * rand), "operation": "scale", "asset_cfg": robot},
    )
    if rand == 0.0:
        ev["foot_friction"].params["ranges"] = (0.8, 0.8)
        ev["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    else:
        ev["encoder_bias"].params["bias_range"] = (-0.01 * rand, 0.01 * rand)
    return cfg


__all__ = [
    "DAMPING",
    "FLIP_PREVIEW",
    "HISTORY",
    "HISTORY_TERMS",
    "JOINTS",
    "agent_cfg",
    "flip_env_cfg",
    "real_gravity",
]
