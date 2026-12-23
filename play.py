"""Make the simulated G1 dance.

  python play.py deck_the_halls                    run it and say whether the robot stays up
  python play.py deck_the_halls --view             watch it live
  python play.py deck_the_halls --video out.mp4    save a video
  python play.py all                               run every dance
  python play.py routine_v4 --delay 8 --lag 8      make it harder (this one falls)
  python play.py babydoll_experimental --late 40   the network's commands arrive 40 ms late
"""

import argparse
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from policy import Policy
from sim import Plant

DANCES = Path(__file__).resolve().parent / "policies"


def run(name, a):
    plant = Plant(a.friction, a.strength, a.mass, a.delay, a.lag, scene=bool(a.view or a.video))
    pi = Policy(DANCES / name, plant.model, a.late)
    m, d = plant.model, plant.data
    plant.reset(pi.q[0])
    cam = mj.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation, cam.lookat[:] = 2.9, 180, -8, [0, 0, 0.72]
    viewer = writer = renderer = None
    if a.view:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(m, d)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.9, 180, -8
        viewer.cam.lookat[:] = cam.lookat
    if a.video:
        import imageio

        renderer = mj.Renderer(m, 960, 720)
        writer = imageio.get_writer(a.video, fps=50, macro_block_size=8)
    states, fall, began = [], None, time.time()
    for i in range((len(pi.q) - 1) * pi.decimation + 1):
        if i % pi.decimation == 0:
            states.append(d.qpos.copy())
            cam.lookat[:2] = d.qpos[:2]
            if writer:
                renderer.update_scene(d, cam)
                writer.append_data(renderer.render())
            if viewer:
                if not viewer.is_running():
                    break
                viewer.sync()
                time.sleep(max(0, began + d.time - time.time()))
        plant.step(pi.torque(d.qpos, d.qvel))
        if fall is None and plant.fallen:
            fall = d.time
        if fall is not None and d.time > fall + 1.5:
            break
    if writer:
        writer.close()
    if viewer:
        viewer.close()
    print(f"{name:24s}", f"fell at {fall:.2f} s" if fall else f"danced {d.time:.1f} s without falling")
    return np.array(states), fall


if __name__ == "__main__":
    names = sorted(p.name for p in DANCES.iterdir())
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("dance", choices=[*names, "all"])
    a.add_argument("--view", action="store_true")
    a.add_argument("--video")
    a.add_argument("--friction", type=float, default=0.8)
    a.add_argument("--strength", type=float, default=1.0, help="motor strength, 1 = full")
    a.add_argument("--mass", type=float, default=1.0)
    a.add_argument("--delay", type=int, default=2, help="ms before a command reaches the motors")
    a.add_argument("--late", type=int, default=0, help="ms before the network's targets reach the joint loop")
    a.add_argument("--lag", type=float, default=3.0, help="motor response time, ms")
    a = a.parse_args()
    if a.dance == "all" and (a.view or a.video):
        raise SystemExit("Choose one dance to watch or record.")
    for n in names if a.dance == "all" else [a.dance]:
        run(n, a)
