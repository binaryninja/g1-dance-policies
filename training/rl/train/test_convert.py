"""convert.py must equal the stock csv_to_npz (with W&B stubbed and its upload never reached)."""

import sys
import types
from pathlib import Path
import numpy as np

calls = []
fake = types.ModuleType("wandb")


class Run:
    def log_artifact(self, artifact_or_path, name, type):
        calls.append(artifact_or_path)

    def link_artifact(self, **k):
        pass


fake.init = lambda **k: Run()
fake.finish = lambda: None
import mjlab.scripts.csv_to_npz as stock  # noqa: E402
from convert import convert  # noqa: E402

sys.modules["wandb"] = fake
work = Path(sys.argv[2])
table = np.loadtxt(sys.argv[1], delimiter=",")[: int(sys.argv[4])]
fps = float(sys.argv[3])
csv = work / "test.csv"
np.savetxt(csv, table, delimiter=",")
saved = {}
real = np.savez
np.savez = lambda path, **k: saved.update(k)  # it would write /tmp/motion.npz
stock.main(str(csv), "x", input_fps=fps, output_fps=50.0, device="cpu")
np.savez = real
mine = convert(table, fps, "stock")
assert list(saved) == list(mine), (list(saved), list(mine))
for k in saved:
    a, b = np.asarray(saved[k]), np.asarray(mine[k])
    if fps == 50.0 and k != "fps":
        # Stock drops the last frame at equal rates, which also changes its final one-sided
        # velocity. convert.py keeps every frame on purpose: compare the interior.
        assert len(b) == len(a) + 1, k
        a, b = a[:-2], b[: len(a) - 2]
    assert a.shape == b.shape, (k, a.shape, b.shape)
    if k.startswith("body_quat"):
        b = b * np.sign((a * b).sum(-1, keepdims=True))
    e = abs(a - b).max()
    print(f"{k:16s} {str(a.shape):16s} max abs difference {e:.2e}")
    assert e < 3e-3 if "vel" in k else e < 2e-5, k
print("PASS")
