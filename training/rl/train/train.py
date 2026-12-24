"""Train or resume one motion.  train.py MOTION.npz RUN_DIR --iters N [--num-envs 4096]

Checkpoints model_<iter>.pt, tensorboard events and params/ are written to RUN_DIR; running the
same command again continues from the newest checkpoint up to --iters in total.
"""

import argparse
import os
import re
from dataclasses import asdict
from pathlib import Path

os.environ["WANDB_MODE"] = "disabled"
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.rl.runner import MjlabOnPolicyRunner  # noqa: E402
from mjlab.utils.os import dump_yaml  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from shuffle_task import DAMPING, agent_cfg, env_cfg  # noqa: E402


def checkpoints(run):
    found = [(int(re.fullmatch(r"model_(\d+)\.pt", p.name)[1]), p) for p in run.glob("model_*.pt")]
    return sorted(found)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("motion")
    a.add_argument("run", type=Path)
    a.add_argument("--iters", type=int, required=True)
    a.add_argument("--num-envs", type=int, default=4096)
    a.add_argument("--state-estimation", action="store_true")
    a.add_argument("--stock", action="store_true", help="unmodified mjlab robot and task")
    a.add_argument("--dt", type=float, default=0.005)
    a.add_argument("--feet-std", type=float, default=0.10)
    a.add_argument("--rand", type=float, default=1.0)
    a.add_argument("--root-weight", type=float, default=0.5)
    a.add_argument("--lift-weight", type=float, default=1.0)
    a.add_argument("--slide-weight", type=float, default=0.0)
    a.add_argument("--impact-weight", type=float, default=0.0)
    a.add_argument("--friction-lo", type=float, default=0.5)
    a.add_argument("--preview", action="store_true")
    a.add_argument("--episode-s", type=float, default=10.0)
    a.add_argument("--recentre", type=float, default=0.0)
    a.add_argument("--touchdown-weight", type=float, default=0.0)
    a.add_argument("--flight-weight", type=float, default=0.0)
    a.add_argument("--ringing-weight", type=float, default=0.0)
    a.add_argument("--ankle-damping", type=float, default=DAMPING, help="also pass it to export.py")
    a.add_argument("--lift-error-weight", type=float, default=0.0, help="per metre")
    a.add_argument("--focus", type=float, nargs="+", default=(0.0, 0.0), help="hard passages, T0 T1 [T0 T1 ...] in s")
    a.add_argument("--focus-share", type=float, default=0.3)
    a.add_argument("--step-weight", type=float, default=0.0, help="missing share of each lift, per foot")
    a.add_argument("--joint-weight", type=float, default=0.0, help="per rad")
    a.add_argument("--wrist-weight", type=float, default=0.0, help="per rad/s")
    a.add_argument("--rest-weight", type=float, default=0.0, help="arms and waist while the reference stands still, per rad")
    a.add_argument("--arm-weight", type=float, default=0.0, help="elbows and hands in the torso frame, per m")
    a.add_argument("--balance-weight", type=float, default=0.0, help="centre of mass over the standing foot, per m")
    a.add_argument("--touch-force", type=float, default=10.0, help="self-contact counts above this, N")
    a.add_argument("--hop-weight", type=float, default=0.0, help="take-off speed and clearance of the reference's hops")
    a.add_argument("--no-lift", type=float, nargs="+", default=(), help="accepted missing steps: t foot(0 left, 1 right) ...")
    a.add_argument("--ee-limit", type=float, default=0.0, help="m; 0 keeps the task's 0.35")
    a.add_argument("--help-iters", type=int, default=0, help="pelvis help in training, fading to zero at this iteration")
    a.add_argument("--init-std", type=float, default=0.0, help="reset the exploration noise after --init")
    a.add_argument("--start-share", type=float, default=0.05, help="episodes from the first frame")
    a.add_argument("--init", type=Path, help="checkpoint of another run to start from")
    a.add_argument("--seed", type=int, default=42)
    a = a.parse_args()
    configure_torch_backends()
    cfg = env_cfg(
        a.motion, a.num_envs, state_estimation=a.state_estimation, plant_robot=not a.stock,
        feet_std=a.feet_std, rand=a.rand, root_weight=a.root_weight, lift_weight=a.lift_weight,
        slide_weight=a.slide_weight, impact_weight=a.impact_weight, friction_lo=a.friction_lo, preview=a.preview, episode_s=a.episode_s, recentre=a.recentre,
        touchdown_weight=a.touchdown_weight, flight_weight=a.flight_weight, ringing_weight=a.ringing_weight,
        ankle_damping=a.ankle_damping, lift_error_weight=a.lift_error_weight, focus=tuple(a.focus), joint_weight=a.joint_weight, wrist_weight=a.wrist_weight, rest_weight=a.rest_weight, step_weight=a.step_weight, arm_weight=a.arm_weight, hop_weight=a.hop_weight, ee_limit=a.ee_limit, start_share=a.start_share, help_iters=a.help_iters, no_lift=tuple(a.no_lift), balance_weight=a.balance_weight, touch_force=a.touch_force, focus_share=a.focus_share,
    )
    cfg.seed = a.seed
    cfg.sim.mujoco.timestep = a.dt
    cfg.decimation = round(0.02 / a.dt)
    agent = agent_cfg(a.run.name, a.iters)
    agent.seed = a.seed
    a.run.mkdir(parents=True, exist_ok=True)
    have = checkpoints(a.run)
    if have and have[-1][0] >= a.iters - 1:
        print("already trained to", have[-1][0])
        return
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=None)
    dump_yaml(a.run / "params/env.yaml", asdict(cfg))
    dump_yaml(a.run / "params/agent.yaml", asdict(agent))
    # The plain runner: the tracking runner only adds an ONNX with the motion baked in per save.
    runner = MjlabOnPolicyRunner(env, asdict(agent), str(a.run), "cuda:0")
    start = 0
    if have:
        start, path = have[-1]
        print("resuming from", path)
        runner.load(str(path))
    elif a.init:
        print("initialising from", a.init)
        runner.load(str(a.init))
        runner.current_learning_iteration = 0
        env.unwrapped.common_step_counter = 0  # the help fades from here; a resume restores the counter
        if a.init_std:
            q = [p for n, p in runner.alg.actor.named_parameters() if "std" in n]; assert len(q) == 1, "no std parameter"
            assert not [n for n, _ in runner.alg.actor.named_parameters() if "log_std" in n]
            q[0].data.fill_(a.init_std); print("exploration noise set to", a.init_std)
    runner.learn(num_learning_iterations=a.iters - start, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
