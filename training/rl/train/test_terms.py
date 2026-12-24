"""New reward terms on the CPU: zero on the reference itself, right size on a frozen stance.  test_terms.py motion.npz"""
import sys, torch
from mjlab.envs import ManagerBasedRlEnv
import shuffle_task as S
cfg = S.env_cfg(sys.argv[1], 4, False, True, True, preview=True, focus=(1., 2., 11.2, 15.7, 40.5, 43.), focus_share=.45, step_weight=2., rest_weight=5., joint_weight=4., wrist_weight=.3, arm_weight=6., hop_weight=10., lift_error_weight=12., no_lift=(12.38, 1, 14.92, 1), balance_weight=4., touch_force=1.)
env = ManagerBasedRlEnv(cfg=cfg, device="cpu"); env.reset(); c = env.command_manager.get_term("motion"); o = env.scene.env_origins
f = lambda x: [round(v, 3) for v in x.tolist()]
for t in map(int, sys.argv[2:]):
    i = torch.arange(4); c.time_steps[:] = t
    def put(k): c._write_reference_state_to_sim(i, c.motion.body_pos_w[k, 0].expand(4, 3) + o, c.motion.body_quat_w[k, 0].expand(4, 4), torch.zeros(4, 3), torch.zeros(4, 3), c.motion.joint_pos[k].expand(4, 29), c.motion.joint_vel[k].expand(4, 29)); env.scene.write_data_to_sim(); env.sim.forward(); env.scene.update(0.)
    put(t); a = f(S.step_shortfall(env, "motion")), f(S.rest_pose_error(env, "motion")); h = f(S.hop_shortfall(env, "motion"))[0]; x = [f(S.arm_error(env, "motion"))[0], f(S.balance_error(env, "motion"))[0]]; put(0); print("hop, standing still", f(S.hop_shortfall(env, "motion"))[0], "takeoff frame", bool(c._takeoff[t]), "|", end=" "); print("hop on reference", h, "| arm, balance on reference", x, "standing still", f(S.arm_error(env, "motion"))[0], f(S.balance_error(env, "motion"))[0]); print(t / 50, "on reference", a[0][0], a[1][0], "| standing still", f(S.step_shortfall(env, "motion"))[0], f(S.rest_pose_error(env, "motion"))[0])
print("practice frames", int(c._focus().sum()), "bounds", c._practises()); c._resample_command(torch.arange(4)); print({n: round(env.reward_manager.get_term_cfg(n).weight, 2) for n in ("step_shortfall", "rest_pose", "joint_error")})
for _ in range(3): env.step(torch.zeros(4, 29))
print("steps ok")
