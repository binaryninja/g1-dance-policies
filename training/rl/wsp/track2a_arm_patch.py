"""Track 2A: Zero-Balance-Risk Arm Rest-Pose & Wrist-Collision Surgical WSP Patch.

Strictly modifies ONLY the 14 arm rows of mlp.6 (indices 15..28) — or reclaimed registers wired
ONLY into mlp.6[15:29]. All 12 leg rows and 3 waist rows (indices 0..14) remain BIT-IDENTICAL.

Implements and compares two zero-backprop WSP methods:
  1. `compiled_circuit`: Pure analytical ELU proportional-tracking circuit compiled directly into
     reclaimed (R0, R2, R4) registers using exact EmpiricalNormalization coordinate algebra:
       e_j = cmd_q[j] - joint_pos[j] - default_q[j] = q_ref[j] - q[j]
     wired via push-pull ELU pairs (+e_j, -e_j) -> mlp.2 -> mlp.4 -> mlp.6[j, r4].
     Zero training, zero optimization!
  2. `readout_ridge`: Closed-loop iterative weighted ridge regression strictly on the 14 arm rows
     of mlp.6 (W6[15:29, :], b6[15:29]) against exact 1 kHz common plant v2 rollouts, with high
     weight on still rest frames + active tracking preservation + wrist-torso clearance nudge.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

WSP_DIR = Path(__file__).resolve().parent
RL_DIR = WSP_DIR.parent
ROOT_DIR = RL_DIR.parent
for p in (str(WSP_DIR), str(RL_DIR / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)

from audit import load_observations_from_npz
from common import G1Actor, JOINTS, JOINT_GROUPS, ObsLayout, export_actor_to_onnx
from reclaim import run_1khz_gate


def _eval_and_prove_dance(
    actor: G1Actor,
    base_ckpt: dict[str, Any],
    policy_json: Path,
    reference_path: Path,
    out_dir: Path,
    name: str,
    verify_dense: bool = True,
) -> tuple[dict[str, Any], Path]:
    """Save checkpoint + ONNX export, run 1 kHz common plant v2 score_checkpoint.py, and optionally dense replay."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{name}.pt"
    torch.save(actor.write_into_checkpoint(base_ckpt), ckpt_path)
    export_dir = out_dir / "export"
    onnx_diff = export_actor_to_onnx(
        actor, export_dir, policy_json_src=policy_json, checkpoint_name=ckpt_path.name
    )
    eval_dir = out_dir / "eval"
    gate = run_1khz_gate(export_dir, reference_path, eval_dir, task="dance")
    metrics = gate["metrics"]
    metrics["onnx_max_diff"] = onnx_diff

    if verify_dense:
        venv_py = ROOT_DIR / ".venv/bin/python"
        cmd = (
            f"source {ROOT_DIR}/env.sh && PYTHONPATH={ROOT_DIR}:{RL_DIR}/evaluate nice -n 15 {venv_py} -c \""
            f"import json, replay, common; "
            f"r = common.load('{eval_dir}/rollout.npz'); "
            f"d = common.load('{eval_dir}/dense/rollout.npz'); "
            f"print(json.dumps(replay.dense(d, r, float(r['dance_end']))))\""
        )
        res = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=True)
        metrics["dense_replay"] = json.loads(res.stdout.strip().splitlines()[-1])
    return metrics, eval_dir / "rollout.npz"


def _detect_self_contact_frames(rollout_npz: Path) -> list[tuple[int, str, str, float]]:
    """Run MuJoCo collision check in .venv to locate exact frames with arm/wrist self-contact."""
    venv_py = ROOT_DIR / ".venv/bin/python"
    code = f"""
import json, sys, numpy as np, mujoco as mj
sys.path.insert(0, "{ROOT_DIR}")
from dance.physics.plant import Environment, Plant
z = np.load("{rollout_npz}", allow_pickle=True)
p = Plant(Environment(use_rotor_model=True))
m, d = p.model, p.data
hits = []
for i, q in enumerate(z["qpos"]):
    d.qpos[:] = q
    mj.mj_forward(m, d)
    for c in range(d.ncon):
        con = d.contact[c]
        if p.floor not in con.geom and con.dist < -1e-4:
            b0 = m.body(m.geom_bodyid[con.geom[0]]).name
            b1 = m.body(m.geom_bodyid[con.geom[1]]).name
            hits.append([i, b0, b1, float(-con.dist * 1000.0)])
print(json.dumps(hits))
"""
    res = subprocess.run(
        ["bash", "-lc", f"source {ROOT_DIR}/env.sh && nice -n 15 {venv_py} - << 'EOF'\n{code}\nEOF"],
        capture_output=True, text=True, check=True,
    )
    return json.loads(res.stdout.strip().splitlines()[-1])


@torch.no_grad()
def compile_proportional_arm_circuit(
    folded_actor: G1Actor,
    reclaimed: dict[str, list[int]],
    layout: ObsLayout,
    target_joints: list[int],
    kp_gain: float = 0.65,
    still_boost: float = 0.0,
) -> G1Actor:
    """Pure analytical zero-backprop WSP circuit compiled into reclaimed (R0, R2, R4) registers.

    For each target arm joint j (up to min(R0//2, R2//2, R4//2) joints):
      Uses a push-pull ELU pair (n+, n-) computing exact proportional tracking error:
        z+ = +k * (q_ref[j] - q[j]) = +k * (obs[cmd_q_j] - obs[joint_pos_j] - default_q[j])
        z- = -k * (q_ref[j] - q[j])
      Notice for ELU(z):
        ELU(+z) - ELU(-z) is an EXACT odd, smooth, strictly monotonic function of z:
          - 0 at z = 0
          - slope = 2 at z = 0 (since dELU(0) = 1!)
          - linear |z| + 1 for large |z|!
      Propagating (+, -) through mlp.2 and mlp.4 with identity weights preserves the odd push-pull
      symmetry (zero bias drift at e_j = 0!), and mlp.6[j, r4+] = +g, mlp.6[j, r4-] = -g injects
      exact proportional tracking delta_a[j] ~= kp_gain * (q_ref[j] - q[j]) / action_scale[j]!

    ZERO edits to any leg or waist readout row (0..14)!
    """
    actor = copy.deepcopy(folded_actor).eval()
    r0 = reclaimed["mlp.0"]
    r2 = reclaimed["mlp.2"]
    r4 = reclaimed["mlp.4"]
    max_j = min(len(r0) // 2, len(r2) // 2, len(r4) // 2)
    joints = target_joints[:max_j]

    cmd_start = layout.terms["command"][0]
    qpos_start = layout.terms["joint_pos"][0]
    default_q = layout.meta["default_joint_pos"]
    act_scale = layout.meta["action_scale"]

    W0 = actor.linear(0).weight
    b0 = actor.linear(0).bias
    W2 = actor.linear(2).weight
    b2 = actor.linear(2).bias
    W4 = actor.linear(4).weight
    b4 = actor.linear(4).bias
    W6 = actor.linear(6).weight

    # Exact linear coordinate scaling k_in: small enough to stay linear & clean across +-45 deg
    k_in = 1.5
    # Through ELU(z) at small z: h0+ - h0- ~= 2*k_in*e_j; through identity w2=1.0, w4=1.0:
    # h4+ - h4- ~= 2*k_in*e_j. Actually for z > 0, ELU(z)=z; for z < 0, ELU(z)=exp(z)-1.
    # For small e, slope of ELU(+z)-ELU(-z) is 2.0, so readout g = kp_gain / (2 * k_in * action_scale[j])
    # Wait: if w2 = 1.0, z2+ = ELU(+z0) > 0 => ELU(z2+) = z0; z2- = ELU(-z0) < 0 => ELU(z2-) ~= exp(exp(-z0)-1)-1.
    # Even cleaner: wire w2[m+, n+] = +1, w2[m+, n-] = -1 (so z2+ = h0+ - h0- is ALREADY symmetric odd!)
    # and w2[m-, n+] = -1, w2[m-, n-] = +1 (so z2- = -(h0+ - h0-)), same at mlp.4!
    # Check slope at e=0:
    #   dh0/de = +k_in (for +) and -k_in (for -) => d(z2+)/de = +2*k_in
    #   d(z4+)/de = 2 * d(z2+)/de = 4*k_in
    #   d(h4+ - h4-)/de = 2 * 4 * k_in = 8 * k_in!
    # To keep z2 and z4 well within linear/smooth range (not saturating), use w2_scale = 0.5, w4_scale = 0.5:
    #   then d(z2+)/de = k_in, d(z4+)/de = k_in, d(h4+ - h4-)/de = 2 * k_in!
    for idx_j, j in enumerate(joints):
        n0p, n0m = r0[2 * idx_j], r0[2 * idx_j + 1]
        n2p, n2m = r2[2 * idx_j], r2[2 * idx_j + 1]
        n4p, n4m = r4[2 * idx_j], r4[2 * idx_j + 1]

        c_cmd = cmd_start + j
        c_qp = qpos_start + j
        dq0 = float(default_q[j])

        # Exact raw linear combination: k_in * (obs[c_cmd] - obs[c_qp] - dq0)
        w_cmd = k_in / actor.xn_slope(c_cmd)
        w_qp = -k_in / actor.xn_slope(c_qp)
        bias_0 = -(w_cmd * actor.xn_val(c_cmd, 0.0) + w_qp * actor.xn_val(c_qp, -dq0))

        W0[n0p, :] = 0.0
        W0[n0p, c_cmd] = +w_cmd
        W0[n0p, c_qp] = +w_qp
        b0[n0p] = +bias_0

        W0[n0m, :] = 0.0
        W0[n0m, c_cmd] = -w_cmd
        W0[n0m, c_qp] = -w_qp
        b0[n0m] = -bias_0

        # Push-pull difference at mlp.2 (exact 0 at e_j = 0!)
        W2[n2p, :] = 0.0; b2[n2p] = 0.0
        W2[n2p, n0p] = +0.5; W2[n2p, n0m] = -0.5
        W2[n2m, :] = 0.0; b2[n2m] = 0.0
        W2[n2m, n0p] = -0.5; W2[n2m, n0m] = +0.5

        # Push-pull difference at mlp.4 (exact 0 at e_j = 0!)
        W4[n4p, :] = 0.0; b4[n4p] = 0.0
        W4[n4p, n2p] = +0.5; W4[n4p, n2m] = -0.5
        W4[n4m, :] = 0.0; b4[n4m] = 0.0
        W4[n4m, n2p] = -0.5; W4[n4m, n2m] = +0.5

        # Readout ONLY into arm joint j!
        g = kp_gain / (2.0 * k_in * float(act_scale[j]))
        # Cap wrist readout gain slightly to avoid high-freq buzz on tiny-scale wrist joints
        g = min(g, 3.5)
        W6[:, n4p] = 0.0
        W6[:, n4m] = 0.0
        W6[j, n4p] = +g
        W6[j, n4m] = -g

    return actor


@torch.no_grad()
def run_closed_loop_arm_ridge_patch(
    base_actor: G1Actor,
    base_ckpt: dict[str, Any],
    policy_json: Path,
    reference_path: Path,
    baseline_rollout: Path,
    out_dir: Path,
    *,
    n_rounds: int = 3,
    w_still: float = 25.0,
    alpha_still: float = 0.85,
    alpha_active: float = 0.35,
    ridge_lam: float = 0.15,
    clearance_rad: float = 0.14,
) -> dict[str, Any]:
    """Iteratively patch ONLY W6[15:29, :] and b6[15:29] via weighted closed-loop ridge regression."""
    layout = ObsLayout.from_policy_json(policy_json)
    act_scale = np.asarray(layout.meta["action_scale"], dtype=np.float64)
    arm_joints = JOINT_GROUPS["arms"]  # 15..28 (14 joints; legs 0..11 & waist 12..14 untouched!)

    cur_actor = copy.deepcopy(base_actor).eval()
    cur_rollout = baseline_rollout
    out_dir.mkdir(parents=True, exist_ok=True)

    # Measure baseline exact score_checkpoint metrics first
    base_metrics, cur_rollout = _eval_and_prove_dance(
        cur_actor, base_ckpt, policy_json, reference_path, out_dir / "round_0_base", "base", verify_dense=False
    )
    print(
        f"  [Round 0 base ] J={base_metrics['J']:.3f}  rest_arm={base_metrics['rest_arm_deg']:.2f}  "
        f"worst={base_metrics['rest_arm_worst_deg']:.2f}  arm_cm={base_metrics['arm_cm']:.2f}  "
        f"sc={base_metrics['self_contact']:.3f}  force={base_metrics['force_bw']:.2f}  wrist={base_metrics['wrist']:.3f}  missed={base_metrics['missed']}"
    )

    best_actor = copy.deepcopy(cur_actor)
    best_metrics = base_metrics
    history = [{"round": 0, "metrics": base_metrics}]

    # Accumulate (h4, target_action_delta, weights) across closed-loop rounds (DAgger-style stability!)
    H_hist: list[np.ndarray] = []
    Y_hist: list[np.ndarray] = []
    W_hist: list[np.ndarray] = []

    W6_orig = base_actor.linear(6).weight.detach().clone()
    b6_orig = base_actor.linear(6).bias.detach().clone()

    for rd in range(1, n_rounds + 1):
        obs_np, _ = load_observations_from_npz(cur_rollout, policy_json, reference_path, task="dance")
        z = np.load(cur_rollout, allow_pickle=True)
        q = np.asarray(z["qpos"][:, 7:], dtype=np.float64)
        rq = np.asarray(z["ref_qpos"][:, 7:], dtype=np.float64)
        T = len(q)
        dq_ref = np.abs(np.gradient(rq, 0.02, axis=0)).mean(axis=1)
        still = dq_ref < 0.12

        # Compute exact h4 features & current actions under base_actor's backbone (which is FROZEN!)
        X_t = torch.from_numpy(obs_np).float()
        a_cur, _, hs = cur_actor.forward_with_internals(X_t)
        a_base = base_actor(X_t).numpy()
        a_cur_np = a_cur.numpy()
        h4 = hs[-1].numpy().astype(np.float64)  # [T, 128]

        # Build desired TOTAL action delta from base_actor: (a_cur - a_base) + step_correction
        # Shift reference by +1 frame matching policy_runner's k = min(step + 1, T - 1)
        rq_next = np.vstack([rq[1:], rq[-1:]])
        err_q = rq_next - q  # [T, 29] rad

        step_da = np.zeros((T, len(arm_joints)), dtype=np.float64)
        weights = np.ones((T, len(arm_joints)), dtype=np.float64)

        for ai, j in enumerate(arm_joints):
            alpha_t = np.where(still, alpha_still, alpha_active)
            # For wrist pitch/yaw (tiny action_scale = 0.0745), be gentle on active frames to keep wrist RMS low!
            if act_scale[j] < 0.15:
                alpha_t = np.where(still, alpha_still, 0.15)
            da_j = alpha_t * (err_q[:, j] / act_scale[j])
            # Clamp single-round action jump
            da_j = np.clip(da_j, -12.0, 12.0)
            step_da[:, ai] = da_j
            weights[:, ai] = np.where(still, w_still, 1.0)

        # Check for any arm/wrist self-contact frames and add outward shoulder-roll clearance nudge!
        sc_hits = _detect_self_contact_frames(cur_rollout)
        if sc_hits:
            for f_idx, b0, b1, depth_mm in sc_hits:
                pair_str = f"{b0} {b1}"
                # Widen window +-4 frames around contact
                lo, hi = max(0, f_idx - 4), min(T, f_idx + 5)
                if "right_wrist" in pair_str or "right_elbow" in pair_str or "right_shoulder" in pair_str:
                    # right_shoulder_roll (idx 23): negative abducts right arm outward away from torso!
                    ai_sr = arm_joints.index(23)
                    step_da[lo:hi, ai_sr] -= clearance_rad / act_scale[23]
                    weights[lo:hi, ai_sr] = np.maximum(weights[lo:hi, ai_sr], 40.0)
                if "left_wrist" in pair_str or "left_elbow" in pair_str or "left_shoulder" in pair_str:
                    # left_shoulder_roll (idx 16): positive abducts left arm outward away from torso!
                    ai_sl = arm_joints.index(16)
                    step_da[lo:hi, ai_sl] += clearance_rad / act_scale[16]
                    weights[lo:hi, ai_sl] = np.maximum(weights[lo:hi, ai_sl], 40.0)

        # Target total delta relative to base_actor
        target_delta = (a_cur_np[:, arm_joints] - a_base[:, arm_joints]) + step_da
        H_hist.append(h4)
        Y_hist.append(target_delta)
        W_hist.append(weights)

        H_all = np.concatenate(H_hist, axis=0)  # [M, 128]
        Y_all = np.concatenate(Y_hist, axis=0)  # [M, 14]
        W_all = np.concatenate(W_hist, axis=0)  # [M, 14]

        # Solve per-arm-joint weighted ridge regression (bias unpenalized!)
        H_aug = np.hstack([H_all, np.ones((len(H_all), 1), dtype=np.float64)])  # [M, 129]
        reg = np.eye(H_aug.shape[1], dtype=np.float64) * ridge_lam
        reg[-1, -1] = 1e-6  # unpenalized intercept

        cand_actor = copy.deepcopy(base_actor).eval()
        # Verify legs/waist rows stay BIT-IDENTICAL
        assert torch.equal(cand_actor.linear(6).weight[:15], W6_orig[:15])
        assert torch.equal(cand_actor.linear(6).bias[:15], b6_orig[:15])

        for ai, j in enumerate(arm_joints):
            w = W_all[:, ai]
            w_norm = w / w.mean()
            Hw = H_aug * w_norm[:, None]
            A_mat = (Hw.T @ H_aug) / len(H_all) + reg
            rhs = (Hw.T @ Y_all[:, ai]) / len(H_all)
            sol = np.linalg.solve(A_mat, rhs)
            dw = torch.from_numpy(sol[:-1]).float()
            db = float(sol[-1])
            cand_actor.linear(6).weight[j] = W6_orig[j] + dw
            cand_actor.linear(6).bias[j] = b6_orig[j] + db

        # Hard invariant assertion: ZERO edits to legs (0..11), waist (12..14), or mlp.0/2/4!
        assert torch.equal(cand_actor.linear(6).weight[:15], W6_orig[:15])
        assert torch.equal(cand_actor.linear(6).bias[:15], b6_orig[:15])

        rd_metrics, rd_rollout = _eval_and_prove_dance(
            cand_actor, base_ckpt, policy_json, reference_path, out_dir / f"round_{rd}", f"arm_patch_r{rd}", verify_dense=False
        )
        print(
            f"  [Round {rd} patch] J={rd_metrics['J']:.3f}  rest_arm={rd_metrics['rest_arm_deg']:.2f}  "
            f"worst={rd_metrics['rest_arm_worst_deg']:.2f}  arm_cm={rd_metrics['arm_cm']:.2f}  "
            f"sc={rd_metrics['self_contact']:.3f}  force={rd_metrics['force_bw']:.2f}  wrist={rd_metrics['wrist']:.3f}  missed={rd_metrics['missed']}"
        )
        history.append({"round": rd, "metrics": rd_metrics, "sc_hits_before": len(sc_hits)})

        cur_actor = cand_actor
        cur_rollout = rd_rollout
        # Strict monotonic selection: prefer complete, zero stumble, zero regression on missed/force, lower J & rest_arm_worst
        if (
            rd_metrics["complete"]
            and not rd_metrics["stumbles"]
            and rd_metrics["missed"] <= base_metrics["missed"]
            and rd_metrics["J"] < best_metrics["J"]
        ):
            best_actor = copy.deepcopy(cand_actor)
            best_metrics = rd_metrics

    # Run final dense replay proof on the winning candidate!
    final_metrics, _ = _eval_and_prove_dance(
        best_actor, base_ckpt, policy_json, reference_path, out_dir / "best", "wsp_arm_best", verify_dense=True
    )
    res = {
        "method": "readout_ridge_arm_only",
        "baseline": base_metrics,
        "best": final_metrics,
        "history": history,
    }
    (out_dir / "track2a_results.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("policy_json", type=Path)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--rollout", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--ridge-lam", type=float, default=0.15)
    p.add_argument("--folded-dir", type=Path, default=None, help="optional reclaim dir to also test compiled_circuit")
    args = p.parse_args()

    t0 = time.perf_counter()
    actor, ckpt = G1Actor.from_checkpoint(args.checkpoint, device="cpu")
    print(f"=== Track 2A Arm Patch: {args.checkpoint} ===")

    res_ridge = run_closed_loop_arm_ridge_patch(
        actor, ckpt, args.policy_json, args.reference, args.rollout,
        args.out_dir / "readout_ridge", n_rounds=args.rounds, ridge_lam=args.ridge_lam,
    )

    if args.folded_dir is not None and (args.folded_dir / "reclaim_info.json").exists():
        print("\n--- Also testing pure zero-backprop compiled_circuit in reclaimed registers ---")
        info = json.loads((args.folded_dir / "reclaim_info.json").read_text())
        folded_actor, folded_ckpt = G1Actor.from_checkpoint(args.folded_dir / "folded.pt", device="cpu")
        layout = ObsLayout.from_policy_json(args.policy_json)
        # Find top-4 worst still-offset arm joints from baseline rollout
        z = np.load(args.rollout, allow_pickle=True)
        q, rq = z["qpos"][:, 7:], z["ref_qpos"][:, 7:]
        still = np.abs(np.gradient(rq, 0.02, axis=0)).mean(1) < 0.1
        arm_idx = JOINT_GROUPS["arms"]
        err_still = np.degrees(np.abs(q[still][:, arm_idx] - rq[still][:, arm_idx])).mean(0)
        worst4 = [arm_idx[int(k)] for k in np.argsort(-err_still)[:4]]
        print("  Compiled circuit target joints:", [JOINTS[j] for j in worst4])
        for gain in (0.4, 0.7, 1.0):
            circ_actor = compile_proportional_arm_circuit(folded_actor, info["reclaimed"], layout, worst4, kp_gain=gain)
            cm, _ = _eval_and_prove_dance(
                circ_actor, folded_ckpt, args.policy_json, args.reference,
                args.out_dir / f"compiled_g{gain}", f"compiled_g{gain}", verify_dense=(gain == 0.7),
            )
            print(
                f"  [Compiled gain={gain:.1f}] J={cm['J']:.3f}  rest_arm={cm['rest_arm_deg']:.2f}  "
                f"worst={cm['rest_arm_worst_deg']:.2f}  arm_cm={cm['arm_cm']:.2f}  "
                f"sc={cm['self_contact']:.3f}  force={cm['force_bw']:.2f}  wrist={cm['wrist']:.3f}"
            )
            (args.out_dir / f"compiled_g{gain}" / "metrics.json").write_text(json.dumps(cm, indent=2))

    print(f"Track 2A finished in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
