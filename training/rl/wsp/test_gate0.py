"""Gate 0 unit & parity verification tests for rl/wsp core modules."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

WSP_DIR = Path(__file__).resolve().parent
ROOT_DIR = WSP_DIR.parents[1]
if str(WSP_DIR) not in sys.path:
    sys.path.insert(0, str(WSP_DIR))

from cmaes import SepCMAES
from common import G1Actor, JOINT_GROUPS, ObsLayout, export_actor_to_onnx
from subspace import CircuitSpec, G1WSPSubspace, ReadoutSpec


def test_actor_and_onnx_parity():
    cases = [
        (
            (ROOT_DIR / "rl/flip/runs/backflip_v4_soft/model_899.pt"),
            (ROOT_DIR / "rl/flip/runs/backflip_v4_soft/export_model_899"),
        ),
        (
            (ROOT_DIR / "rl/runs/stateside_v2_q1/best_b/model_500.pt"),
            (ROOT_DIR / "rl/runs/stateside_v2_q1/best_b/export"),
        ),
    ]
    rng = np.random.default_rng(123)
    for ckpt_p, exp_dir in cases:
        if not ckpt_p.exists():  # dance checkpoints are not in this repository
            print(f"[SKIP] {ckpt_p.name}: not included")
            continue
        actor, _ = G1Actor.from_checkpoint(ckpt_p, device="cpu")
        xs = rng.standard_normal((16, actor.obs_dim)).astype(np.float32)

        # Compare G1Actor vs original runner-exported policy.onnx
        sess_orig = ort.InferenceSession(str(exp_dir / "policy.onnx"), providers=["CPUExecutionProvider"])
        in_name = sess_orig.get_inputs()[0].name
        y_orig = np.vstack([sess_orig.run(None, {in_name: x[None]})[0] for x in xs])
        with torch.inference_mode():
            y_pt = actor(torch.from_numpy(xs)).numpy()
        diff_orig = float(np.abs(y_orig - y_pt).max())
        assert diff_orig < 1e-5, f"{ckpt_p.name}: G1Actor vs orig ONNX diff={diff_orig}"

        # Compare fast export_actor_to_onnx vs G1Actor and orig ONNX
        with tempfile.TemporaryDirectory() as td:
            diff_new = export_actor_to_onnx(
                actor, Path(td), policy_json_src=exp_dir / "policy.json", sample_obs=xs
            )
            sess_new = ort.InferenceSession(str(Path(td) / "policy.onnx"), providers=["CPUExecutionProvider"])
            y_new = np.vstack([sess_new.run(None, {"obs": x[None]})[0] for x in xs])
            diff_onnx = float(np.abs(y_orig - y_new).max())
            assert diff_new < 1e-5 and diff_onnx < 1e-5
        print(f"[PASS] Actor+ONNX parity ({ckpt_p.parent.name}/{ckpt_p.name}): orig={diff_orig:.2e}, fast={diff_new:.2e}, onnx2onnx={diff_onnx:.2e}")


def test_subspace_parity():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for ckpt_p, sym, joints in [
        ((ROOT_DIR / "rl/flip/runs/backflip_v4_soft/model_899.pt"), True, JOINT_GROUPS["flip_sym"]),
        ((ROOT_DIR / "rl/runs/stateside_v2_q1/best_b/model_500.pt"), False, JOINT_GROUPS["arms"]),
        ((ROOT_DIR / "rl/runs/gen-local/gen-large/model_6000.pt"), False, JOINT_GROUPS["sagittal_legs"]),
    ]:
        if not ckpt_p.exists():
            print(f"[SKIP] {ckpt_p.name}: not included")
            continue
        actor, _ = G1Actor.from_checkpoint(ckpt_p, device=device)
        reclaimed = {
            "mlp.0": list(range(16)),
            "mlp.2": list(range(12)),
            "mlp.4": list(range(8)),
        }
        # Decouple reclaimed registers on test actor (as reclaim.py does)
        with torch.no_grad():
            r0, r2, r4 = reclaimed["mlp.0"], reclaimed["mlp.2"], reclaimed["mlp.4"]
            actor.linear(0).weight[r0] = 0.0; actor.linear(0).bias[r0] = 0.0
            actor.linear(2).weight[r2] = 0.0; actor.linear(2).weight[:, r0] = 0.0; actor.linear(2).bias[r2] = 0.0
            actor.linear(4).weight[r4] = 0.0; actor.linear(4).weight[:, r2] = 0.0; actor.linear(4).bias[r4] = 0.0
            actor.linear(6).weight[:, r4] = 0.0
        circuit = CircuitSpec(l0_inputs=[list(range(i, i + 10)) for i in range(16)])
        readout = ReadoutSpec(action_joints=joints, symmetric_lr=sym, top_existing_k=16)
        sub = G1WSPSubspace(actor, reclaimed, circuit, readout, device=device)
        res = sub.verify_parity(tol=1e-5)
        print(
            f"[PASS] Subspace parity ({ckpt_p.parent.name}, hidden={actor.hidden_dims}, sym={sym}, dim={sub.dim}): "
            f"err_u0={res['err_u0']:.2e}, err_mat={res['err_mat']:.2e}"
        )


def test_sepcmaes_smoke():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dim = 128
    target = torch.randn(dim, device=device) * 0.5
    cma = SepCMAES(dim, pop_size=32, sigma0=0.4, device=device, seed=0)
    best_u = torch.zeros(dim, device=device)
    best_f = float("inf")
    f0 = float(((best_u - target) ** 2).sum().item())
    for _ in range(30):
        x, z = cma.ask(elite=best_u)
        fit = ((x - target.unsqueeze(0)) ** 2).sum(dim=1)
        info = cma.tell(x, z, fit)
        if info["best_fit"] < best_f:
            best_f = info["best_fit"]
            best_u = x[info["best_idx"]].clone()
    assert best_f < 0.25 * f0, f"SepCMAES did not converge: {f0:.3f} -> {best_f:.3f}"
    print(f"[PASS] SepCMAES smoke (dim={dim}): loss {f0:.3f} -> {best_f:.3f}")


if __name__ == "__main__":
    test_actor_and_onnx_parity()
    test_subspace_parity()
    test_sepcmaes_smoke()
    print("ALL GATE 0 UNIT TESTS PASSED!")
