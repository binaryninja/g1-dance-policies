"""Mechanistic Audit & Counterfactual Probe CLI for Unitree G1-29 rsl_rl policies.

Usage (from project root, using mjlab venv):
    source rl/train/env.sh
    $PY rl/wsp/audit.py CHECKPOINT POLICY_JSON --rollout ROLLOUT_NPZ --out REPORT_JSON [--window T0 T1]

If --rollout is a 50 Hz common-plant rollout (has qpos/qvel but no obs), pass --reference REF_NPZ
and --task {dance,flip} to reconstruct exact observations on the fly without needing mjlab!
Or pass --mjlab-rollout --motion MOTION_NPZ --task {dance,flip} to collect observations in mjlab.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

WSP_DIR = Path(__file__).resolve().parent
RL_DIR = WSP_DIR.parent
ROOT_DIR = RL_DIR.parent
for p in (str(WSP_DIR), str(RL_DIR / "train"), str(RL_DIR / "flip")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import (
    G1Actor,
    JOINTS,
    JOINT_GROUPS,
    ObsLayout,
    compute_elu_neuron_impacts,
    effective_rank,
)


def load_observations_from_npz(
    rollout_path: Path,
    policy_json: Path | None = None,
    reference_path: Path | None = None,
    task: str = "dance",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (obs [T, D_in], time [T]) from either mjlab_rollout.npz or a common-plant rollout.npz."""
    z = np.load(rollout_path, allow_pickle=True)
    if "obs" in z:
        obs = np.asarray(z["obs"], dtype=np.float32)
        t = np.arange(len(obs), dtype=np.float64) / 50.0
        return obs, t

    # Reconstruct observations from qpos/qvel using exact policy_runner / eval_flip logic
    assert policy_json is not None and reference_path is not None, (
        "Rollout npz lacks 'obs'; pass --reference and policy.json to reconstruct observations."
    )
    export_dir = policy_json.parent
    ref = dict(np.load(reference_path, allow_pickle=True))
    qpos = np.asarray(z["qpos"], dtype=np.float64)
    qvel = np.asarray(z["qvel"], dtype=np.float64)
    t = np.asarray(z["time"], dtype=np.float64) if "time" in z else np.arange(len(qpos)) / 50.0

    # We can reconstruct observations with mujoco directly using mjlab's mujoco package (no .venv needed!)
    import mujoco as mj
    from shuffle_task import plant_spec

    spec = plant_spec()
    model = spec.compile()
    meta = json.loads(policy_json.read_text())

    # Build lightweight observer matching policy_runner.Policy / eval_flip.FlipPolicy
    obs_list = _reconstruct_obs_exact(model, meta, ref, qpos, qvel, export_dir, task=task)
    return obs_list, t


def _reconstruct_obs_exact(
    model,
    meta: dict[str, Any],
    ref: dict[str, Any],
    qpos: np.ndarray,
    qvel: np.ndarray,
    export_dir: Path,
    task: str,
) -> np.ndarray:
    """Reconstruct exact 50 Hz observations matching policy_runner.py and eval_flip.py."""
    import mujoco as mj
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(export_dir / "policy.onnx"), opt, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    q_ref = np.asarray(ref["qpos"], dtype=np.float64)
    hz = float(meta["policy_hz"])
    dt = 1.0 / hz
    dq_ref = np.gradient(q_ref[:, 7:], dt, axis=0)
    default_q = np.asarray(meta["default_joint_pos"], dtype=np.float64)

    d = mj.MjData(model)
    anchor_id = model.body(meta["anchor_body"]).id
    pelvis_id = model.body("pelvis").id
    T_ref = len(q_ref)
    anchor_p = np.empty((T_ref, 3))
    anchor_r = np.empty((T_ref, 3, 3))

    has_preview = any(t["name"] == "preview" for t in meta["observation"])
    has_flip_preview = any(t["name"] == "flip_preview" for t in meta["observation"])

    ahead = None
    flip_table = None
    if has_preview:
        l_id = model.body("left_ankle_roll_link").id
        r_id = model.body("right_ankle_roll_link").id
        pelvis_z = np.empty(T_ref)
        ankle_z = np.empty((T_ref, 2))
        for i in range(T_ref):
            d.qpos[:] = q_ref[i]
            mj.mj_kinematics(model, d)
            anchor_p[i] = d.xpos[anchor_id]
            anchor_r[i] = d.xmat[anchor_id].reshape(3, 3)
            pelvis_z[i] = d.xpos[pelvis_id, 2]
            ankle_z[i] = [d.xpos[l_id, 2], d.xpos[r_id, 2]]
        v = np.gradient(q_ref[:, :3], dt, axis=0)
        yaw = np.arctan2(anchor_r[:, 1, 0], anchor_r[:, 0, 0])
        cs, sn = np.cos(yaw), np.sin(yaw)
        ahead = np.c_[q_ref[:, 7:], pelvis_z, cs * v[:, 0] + sn * v[:, 1], cs * v[:, 1] - sn * v[:, 0], ankle_z]
    elif has_flip_preview:
        base_lin_v = np.gradient(q_ref[:, :3], dt, axis=0)
        # SO(3) derivative matching eval_flip.py
        w_w_arr = np.zeros((T_ref, 3))
        for i in range(1, T_ref - 1):
            q0, q1 = q_ref[i - 1, 3:7], q_ref[i + 1, 3:7]
            q0_inv = np.array([q0[0], -q0[1], -q0[2], -q0[3]])
            q_rel = np.empty(4)
            mj.mju_mulQuat(q_rel, q1, q0_inv)
            if q_rel[0] < 0:
                q_rel = -q_rel
            nv = np.linalg.norm(q_rel[1:])
            if nv > 1e-10:
                w_w_arr[i] = (2.0 * np.arctan2(nv, q_rel[0]) / nv) * q_rel[1:] / (2.0 * dt)
        w_w_arr[0], w_w_arr[-1] = w_w_arr[1], w_w_arr[-2]
        flip_table = np.empty((T_ref, 39))
        vel6 = np.empty(6)
        grav = np.array([0.0, 0.0, -1.0])
        for i in range(T_ref):
            R0 = np.empty(9)
            qi = q_ref[i, 3:7] / np.linalg.norm(q_ref[i, 3:7])
            mj.mju_quat2Mat(R0, qi)
            d.qpos[:] = q_ref[i]
            d.qvel[:] = np.r_[base_lin_v[i], R0.reshape(3, 3).T @ w_w_arr[i], dq_ref[i]]
            mj.mj_forward(model, d)
            anchor_p[i] = d.xpos[anchor_id]
            Rt = d.xmat[anchor_id].reshape(3, 3)
            anchor_r[i] = Rt
            mj.mj_objectVelocity(model, d, mj.mjtObj.mjOBJ_XBODY, anchor_id, vel6, 0)
            flip_table[i] = np.r_[q_ref[i, 7:], d.xpos[pelvis_id, 2], Rt.T @ grav, Rt.T @ vel6[3:], Rt.T @ vel6[:3]]
    else:
        for i in range(T_ref):
            d.qpos[:] = q_ref[i]
            mj.mj_kinematics(model, d)
            anchor_p[i] = d.xpos[anchor_id]
            anchor_r[i] = d.xmat[anchor_id].reshape(3, 3)

    T = len(qpos)
    obs_all = np.empty((T, meta["observation_size"]), dtype=np.float32)
    last_a = np.zeros(29, dtype=np.float64)
    at = np.array([0.04525, 0.0, -0.08339])
    for step in range(T):
        d.qpos[:] = qpos[step]
        mj.mj_kinematics(model, d)
        R = d.xmat[anchor_id].reshape(3, 3)
        k = min(step + 1, T_ref - 1)
        parts = {
            "command": np.r_[q_ref[k, 7:], dq_ref[k]],
            "motion_anchor_pos_b": R.T @ (anchor_p[k] - d.xpos[anchor_id]),
            "motion_anchor_ori_b": (R.T @ anchor_r[k])[:, :2].ravel(),
            "base_ang_vel": qvel[step, 3:6],
            "joint_pos": qpos[step, 7:] - default_q,
            "joint_vel": qvel[step, 6:],
            "actions": last_a,
        }
        if meta.get("state_estimation", False):
            r = np.empty(9)
            mj.mju_quat2Mat(r, np.asarray(qpos[step, 3:7], float))
            parts["base_lin_vel"] = r.reshape(3, 3).T @ qvel[step, :3] + np.cross(qvel[step, 3:6], at)
        if ahead is not None:
            parts["preview"] = np.concatenate([ahead[min(k + j, T_ref - 1)] for j in meta["preview_frames"]])
        if flip_table is not None:
            parts["flip_preview"] = np.concatenate([flip_table[min(k + j, T_ref - 1)] for j in meta["flip_preview_frames"]])
        x = np.concatenate([parts[t["name"]] for t in meta["observation"]]).astype(np.float32)
        obs_all[step] = x
        last_a = sess.run(None, {in_name: x[None, :]})[0][0].astype(np.float64)
    return obs_all


def compute_jacobian_matrix(actor: G1Actor, obs: torch.Tensor, max_samples: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute mean |d(action_k)/d(obs_i)| (raw and std-scaled) of shape [29, D_in]."""
    actor.eval()
    device = next(actor.parameters()).device
    X = obs.to(device).float()
    if len(X) > max_samples:
        idx = torch.linspace(0, len(X) - 1, max_samples, device=device).long()
        X = X[idx]

    # Exact batched analytical Jacobian via reverse-mode per action output (fast for 29 outputs!)
    J_abs_sum = torch.zeros((actor.act_dim, actor.obs_dim), device=device)
    X_req = X.detach().clone().requires_grad_(True)
    out = actor(X_req)  # [N, 29]
    for k in range(actor.act_dim):
        g = torch.autograd.grad(out[:, k].sum(), X_req, retain_graph=(k < actor.act_dim - 1))[0]
        J_abs_sum[k] = g.abs().mean(dim=0)

    obs_std = X.std(dim=0)
    J_raw = J_abs_sum.detach().cpu()
    J_scaled = (J_abs_sum * obs_std.unsqueeze(0)).detach().cpu()
    return J_raw, J_scaled


def probe_state(
    actor: G1Actor,
    obs_t: np.ndarray | torch.Tensor,
    overrides: dict[int, float],
    action_scale: np.ndarray | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Counterfactual observation probe: modify specific raw obs entries and measure exact action deltas."""
    device = next(actor.parameters()).device
    x0 = torch.as_tensor(obs_t, dtype=torch.float32, device=device).clone()
    if x0.ndim == 1:
        x0 = x0.unsqueeze(0)
    x1 = x0.clone()
    for col, val in overrides.items():
        x1[:, col] = float(val)
    with torch.no_grad():
        a0 = actor(x0)[0].cpu().numpy()
        a1 = actor(x1)[0].cpu().numpy()
    da = a1 - a0
    out: dict[str, Any] = {
        "max_abs_da": float(np.abs(da).max()),
        "l2_da": float(np.linalg.norm(da)),
        "delta_action": da.tolist(),
    }
    if action_scale is not None:
        dq_deg = np.rad2deg(da * np.asarray(action_scale, dtype=np.float64))
        order = np.argsort(-np.abs(dq_deg))[:top_k]
        out["top_joint_target_deltas_deg"] = [
            {"joint": JOINTS[int(j)], "idx": int(j), "delta_deg": round(float(dq_deg[j]), 2), "delta_action": round(float(da[j]), 4)}
            for j in order
        ]
    else:
        order = np.argsort(-np.abs(da))[:top_k]
        out["top_action_deltas"] = [
            {"joint": JOINTS[int(j)], "idx": int(j), "delta_action": round(float(da[j]), 4)}
            for j in order
        ]
    return out


def run_audit(
    ckpt_path: Path,
    policy_json: Path,
    obs_np: np.ndarray,
    time_np: np.ndarray,
    window: tuple[float, float] | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    actor, ckpt = G1Actor.from_checkpoint(ckpt_path, device=device)
    layout = ObsLayout.from_policy_json(policy_json)
    assert actor.obs_dim == layout.total_dim, f"obs_dim mismatch: {actor.obs_dim} vs {layout.total_dim}"

    if window is not None:
        mask = (time_np >= window[0]) & (time_np <= window[1])
        obs_win = obs_np[mask]
        if len(obs_win) == 0:
            raise ValueError(f"Empty window {window} in time [{time_np[0]:.2f}, {time_np[-1]:.2f}]")
    else:
        obs_win = obs_np

    X = torch.from_numpy(obs_win).float().to(device)
    with torch.no_grad():
        acts, zs, hs = actor.forward_with_internals(X)

    # 1. Weight & activation effective ranks + ELU saturation stats
    layer_stats = {}
    for li, idx in enumerate(actor.linear_indices):
        W = actor.linear(idx).weight.detach().cpu()
        st: dict[str, Any] = {
            "shape": list(W.shape),
            "weight_eff_rank": round(effective_rank(W), 2),
        }
        if li < len(hs):
            h = hs[li].detach().cpu()
            z = zs[li].detach().cpu()
            st["act_eff_rank"] = round(effective_rank(h - h.mean(0, keepdim=True)), 2)
            st["frac_z_neg2"] = round(float((z < -2.0).float().mean().item()), 4)
            st["frac_dead_neurons"] = int((h.std(0) < 1e-4).sum().item())
        layer_stats[f"mlp.{idx}"] = st

    # 2. Exact ELU downstream impacts
    impacts = compute_elu_neuron_impacts(actor, X, max_samples=2048)
    impact_summary = {}
    for lname, imp in impacts.items():
        vals = imp.numpy()
        order = np.argsort(vals)
        impact_summary[lname] = {
            "min": round(float(vals.min()), 5),
            "median": round(float(np.median(vals)), 5),
            "max": round(float(vals.max()), 5),
            "max_over_min": round(float(vals.max() / max(vals.min(), 1e-12)), 2),
            "lowest_16": [int(i) for i in order[:16]],
            "lowest_16_vals": [round(float(vals[i]), 5) for i in order[:16]],
            "highest_8": [int(i) for i in order[-8:][::-1]],
        }

    # 3. Jacobian sensitivity aggregated by obs term x joint group
    J_raw, J_scaled = compute_jacobian_matrix(actor, X, max_samples=512)
    term_sens_all = {}
    term_sens_by_group: dict[str, dict[str, float]] = {g: {} for g in ("legs", "sagittal_legs", "waist", "arms", "wrists")}
    for name in layout.order:
        s, n = layout.terms[name]
        # Sum across 29 actions, mean per input dim (matches PROPOSAL.md metric!)
        term_sens_all[name] = {
            "total_std_scaled": round(float(J_scaled[:, s:s + n].sum().item()), 4),
            "per_dim_std_scaled": round(float(J_scaled[:, s:s + n].sum().item() / n), 4),
            "per_dim_raw": round(float(J_raw[:, s:s + n].sum().item() / n), 4),
        }
        for g in term_sens_by_group:
            j_idx = JOINT_GROUPS[g]
            term_sens_by_group[g][name] = round(float(J_scaled[j_idx, s:s + n].sum().item() / n), 4)

    # 4. Top-K mlp.4 neuron correlations with input features (for legs & arms)
    h_last = hs[-1].detach().cpu().numpy()  # [N, H_last]
    X_np = obs_win
    W_out = actor.linear(actor.readout_index).weight.detach().cpu().numpy()  # [29, H_last]
    h_std = h_last.std(axis=0) + 1e-8
    X_std = X_np.std(axis=0) + 1e-8
    h_c = (h_last - h_last.mean(0, keepdims=True)) / h_std[None, :]
    X_c = (X_np - X_np.mean(0, keepdims=True)) / X_std[None, :]
    corr = (h_c.T @ X_c) / max(1, len(X_np))  # [H_last, D_in]

    top_neurons: dict[str, list[dict[str, Any]]] = {}
    for gname in ("sagittal_legs", "arms"):
        j_idx = JOINT_GROUPS[gname]
        g_imp = np.abs(W_out[j_idx, :]).sum(axis=0) * h_last.std(axis=0)
        top_j = np.argsort(-g_imp)[:8]
        rows = []
        for ni in top_j:
            c_row = corr[ni]
            top_f = np.argsort(-np.abs(c_row))[:3]
            rows.append({
                "neuron": int(ni),
                "group_impact": round(float(g_imp[ni]), 4),
                "top_features": [
                    {"col": int(f), "name": layout.feature_name(int(f)), "r": round(float(c_row[f]), 3)}
                    for f in top_f
                ],
            })
        top_neurons[gname] = rows

    return {
        "checkpoint": str(ckpt_path),
        "policy_json": str(policy_json),
        "n_frames": int(len(obs_win)),
        "window_s": list(window) if window is not None else [round(float(time_np[0]), 3), round(float(time_np[-1]), 3)],
        "layers": layer_stats,
        "impacts": impact_summary,
        "jacobian_by_term": term_sens_all,
        "jacobian_per_dim_by_group": term_sens_by_group,
        "top_last_hidden_neurons": top_neurons,
    }


def print_summary(rep: dict[str, Any]) -> None:
    print(f"=== WSP Audit: {Path(rep['checkpoint']).name} | frames={rep['n_frames']} | window={rep['window_s']}s ===")
    print("\n[Layer Ranks & ELU Stats]")
    for k, v in rep["layers"].items():
        extra = f"  act_rank={v['act_eff_rank']}  z<-2={v['frac_z_neg2']*100:.1f}%  dead={v['frac_dead_neurons']}" if "act_eff_rank" in v else ""
        print(f"  {k:6s} {str(v['shape']):12s}  W_rank={v['weight_eff_rank']:6.2f}{extra}")
    print("\n[ELU Downstream Impact Spread]")
    for k, v in rep["impacts"].items():
        print(f"  {k:6s} min={v['min']:.4f}  med={v['median']:.4f}  max={v['max']:.4f}  max/min={v['max_over_min']:.2f}x")
    print("\n[Jacobian Sensitivity per Input Dim (std-scaled, summed across actions)]")
    print(f"  {'term':22s} {'ALL':>8s} {'legs':>8s} {'sag_leg':>8s} {'waist':>8s} {'arms':>8s} {'wrists':>8s}")
    g = rep["jacobian_per_dim_by_group"]
    for name, d in sorted(rep["jacobian_by_term"].items(), key=lambda kv: -kv[1]["per_dim_std_scaled"]):
        print(
            f"  {name:22s} {d['per_dim_std_scaled']:8.3f} {g['legs'][name]:8.3f} "
            f"{g['sagittal_legs'][name]:8.3f} {g['waist'][name]:8.3f} {g['arms'][name]:8.3f} {g['wrists'][name]:8.3f}"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("policy_json", type=Path)
    p.add_argument("--rollout", type=Path, required=True, help="mjlab_rollout.npz or common-plant rollout.npz")
    p.add_argument("--reference", type=Path, default=None, help="reference.npz (needed if rollout lacks 'obs')")
    p.add_argument("--task", choices=["dance", "flip"], default="dance")
    p.add_argument("--window", type=float, nargs=2, default=None, metavar=("T0", "T1"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    obs_np, time_np = load_observations_from_npz(args.rollout, args.policy_json, args.reference, task=args.task)
    win = tuple(args.window) if args.window is not None else None
    rep = run_audit(args.checkpoint, args.policy_json, obs_np, time_np, window=win, device=args.device)
    print_summary(rep)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2))
        print(f"\nSaved audit report -> {args.out}")


if __name__ == "__main__":
    main()
