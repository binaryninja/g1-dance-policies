"""Largest sink and extra tilt of the pelvis/torso against the reference during the dance.  stumble.py ROLLOUT...
A dance is not finished while it sinks over 10 cm or tips over 20 deg off the reference."""
import sys, numpy as np
from scipy.spatial.transform import Rotation as R
from dance.physics.plant import Environment, Plant
def measure(path):
    r = Plant(Environment(use_rotor_model=True)); z = np.load(path); a, b = z["ref_qpos"], z["qpos"]
    def f(q):
        r.set(q); return r.data.subtree_com[1][2], r.data.body("torso_link").xmat.reshape(3, 3).copy()
    A, B = [f(x) for x in a], [f(x) for x in b]; n = min(len(A), len(B)); lag = range(-2, 3)
    sink = np.array([100 * min(A[min(max(i + k, 0), n - 1)][0] - B[i][0] for k in lag) for i in range(n)])   # +-40 ms of timing is not a stumble
    up = np.array([min(np.degrees(np.arccos(np.clip(A[min(max(i + k, 0), n - 1)][1][2] @ B[i][1][2], -1, 1))) for k in lag) for i in range(n)])
    s = slice(int(float(z["dance_start"]) * 50), int(float(z["dance_end"]) * 50)) if "dance_end" in z.files else slice(0, n)
    i, j = s.start + sink[s].argmax(), s.start + up[s].argmax()
    return dict(sink_cm=round(float(sink[i]), 1), sink_at=i / 50, tip_deg=round(float(up[j]), 1), tip_at=j / 50, stumbles=bool(sink[i] > 10 or up[j] > 20))
if __name__ == "__main__":
    for p in sys.argv[1:]: print(p.replace("rl/", "").replace("/rollout.npz", ""), measure(p))
