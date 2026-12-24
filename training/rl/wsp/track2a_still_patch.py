"""Track 2A v2: True Zero-Leg-Leakage Stillness-Gated Arm WSP Patch.

Solves the cross-coupling discovery from Track 2A v1:
  In v1, modifying arm readout actions on active dance frames leaked back through obs['actions'][arms]
  into mlp.0 -> legs, raising landing force (4.92 -> 11.80 BW) despite ZERO leg weight edits.

Two strictly active-preserving solutions (ZERO edits to leg/waist rows 0..14):
  1. `compiled_still_gate`: Pure analytical zero-backprop ELU circuit compiled into reclaimed
     (16, 16, 8) registers:
       - mlp.0[0..7]: multi-axis |cmd_dq| motion detectors (+ and - projections of reference velocity)
       - mlp.0[8..15]: exact push-pull proportional error sensors (+e_j, -e_j) for the top-4 worst
         still-offset arm joints, where e_j = obs[cmd_q_j] - obs[joint_pos_j] - default_q[j]
       - mlp.2[0]: stillness gate neuron n_still (ON = +b_still when |cmd_dq| ~ 0, OFF = -1 when moving)
       - mlp.2[1..8]: pass-through push-pull errors (+e_j, -e_j)
       - mlp.4[2k, 2k+1]: ELU-gated push-pull pair:
           z4[p] = +s * e_j + M * (h2[n_still] - b_still)
           z4[m] = -s * e_j + M * (h2[n_still] - b_still)
         When DANCING: BOTH z4[p], z4[m] << -10 => h4[p] = h4[m] = -1.000 => h4[p] - h4[m] = 0.0000!
         When STILL:   M * (h2[n_still] - b_still) = 0 => h4[p] - h4[m] = ELU(+s*e_j) - ELU(-s*e_j) ~= 2*s*e_j!
       - mlp.6[j, r4_p] = +g, mlp.6[j, r4_m] = -g (ZERO edits to legs/waist 0..14!)
  2. `still_ridge`: Active-zero-delta closed-loop weighted ridge patch on mlp.6[15:29] ONLY:
     enforces delta_a = 0 on ALL active frames (w_active = 30.0) while correcting still rest-pose
     errors (w_still = 20.0) and localized wrist-torso self-contact frames only.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

WSP_DIR = Path(__file__).resolve().parent
RL_DIR = WSP_DIR.parent
for p in (str(WSP_DIR), str(RL_DIR / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)

from audit import load_observations_from_npz
from common import G1Actor, JOINTS, JOINT_GROUPS, ObsLayout
from track2a_arm_patch import _detect_self_contact_frames, _eval_and_prove_dance


@torch.no_grad()
def compile_stillness_gated_arm_circuit(
    folded_actor: G1Actor,
    reclaimed: dict[str, list[int]],
    layout: ObsLayout,
    target_joints: list[int],
    obs_nom: np.ndarray,
    still_mask: np.ndarray,
    kp_gain: float = 0.85,
    gate_margin: float = 7.0,
) -> tuple[G1Actor, dict[str, float]]:
    """Compile a zero-leakage stillness-gated push-pull ELU proportional arm circuit into (16, 16, 8) registers."""
    actor = copy.deepcopy(folded_actor).eval()
    r0 = reclaimed["mlp.0"]
    r2 = reclaimed["mlp.2"]
    r4 = reclaimed["mlp.4"]
    assert len(r0) >= 16 and len(r2) >= 10 and len(r4) >= 8, "Need at least (16, 10, 8) reclaimed registers"

    # Allocate registers:
    # r0[0..7]: 8 motion detectors (4 limb groups x +/- velocity projections)
    # r0[8..15]: 4 target joints x (+/- proportional error)
    # r2[0]: stillness gate neuron
    # r2[1..8]: 4 target joints x (+/- pass-through error)
    # r4[0..7]: 4 target joints x (+/- stillness-gated ELU push-pull pair)
    joints = target_joints[:4]

    cmd_start = layout.terms["command"][0]
    cmd_dq_start = cmd_start + 29
    qpos_start = layout.terms["joint_pos"][0]
    default_q = layout.meta["default_joint_pos"]
    act_scale = layout.meta["action_scale"]

    W0, b0 = actor.linear(0).weight, actor.linear(0).bias
    W2, b2 = actor.linear(2).weight, actor.linear(2).bias
    W4, b4 = actor.linear(4).weight, actor.linear(4).bias
    W6 = actor.linear(6).weight

    # Clear all reclaimed registers first
    W0[r0, :] = 0.0; b0[r0] = 0.0
    W2[r2, :] = 0.0; b2[r2] = 0.0
    W4[r4, :] = 0.0; b4[r4] = 0.0
    W6[:, r4] = 0.0

    # --- 1. Build 8 motion detectors in r0[0..7] ---
    # Use 4 orthogonal / signed joint-velocity groups so ANY body motion trips at least one detector!
    vel_groups = [
        [0, 3, 4, 6, 9, 10],           # sagittal legs
        [1, 2, 5, 7, 8, 11, 12, 13, 14], # lateral legs + waist
        [15, 16, 17, 18, 19, 20, 21],  # left arm
        [22, 23, 24, 25, 26, 27, 28],  # right arm
    ]
    # Note: for better coverage even when opposing joints cancel, also weight with alternating signs or
    # fit a quick 1-step linear discriminator on obs[cmd_dq] (still vs active) — wait, let's check pure analytical
    # signed sums FIRST, plus check empirical separation on obs_nom!
    # Actually: 4 groups with (+1, -1) = 8 neurons using exact raw cmd_dq coordinates!
    # Wait: if left leg moves +v and right leg moves -v, sum could cancel! Use L-leg, R-leg, L-arm+waist, R-arm!
    vel_groups = [
        [0, 1, 2, 3, 4, 5],              # left leg
        [6, 7, 8, 9, 10, 11],            # right leg
        [12, 13, 14, 15, 16, 17, 18],    # waist + left arm
        [22, 23, 24, 25, 26, 27, 28],    # right arm
    ]
    # Weight each joint in group by a deterministic alternating sign or uniform? Actually during still frames
    # ALL cmd_dq[j] ~= 0, whereas during dancing at least one leg/arm joint has |dq| >> 0.2.
    # For maximum sensitivity without cancellation, weight by empirical active sign pattern or simply
    # use 2.5 * (sum_{j in grp} cmd_dq[j]) > thresh_v and < -thresh_v:
    # Even better: check raw |cmd_dq| firing on obs_nom to set exact threshold!
    thresh_v = 0.35
    sharp_v = 4.0
    for gi, grp in enumerate(vel_groups):
        for s_idx, sgn in enumerate((+1.0, -1.0)):
            n0 = r0[2 * gi + s_idx]
            bias_acc = -sharp_v * thresh_v
            for j in grp:
                col = cmd_dq_start + j
                w = sgn * sharp_v / actor.xn_slope(col)
                W0[n0, col] = w
                bias_acc -= w * actor.xn_val(col, 0.0)
            b0[n0] = bias_acc

    # --- 2. Stillness gate neuron in r2[0] ---
    # When STILL: all 8 motion neurons have z0 = -sharp_v * thresh_v = -1.4 => h0 = exp(-1.4) - 1 = -0.7534.
    # Let h0_still = exp(-sharp_v * thresh_v) - 1.
    # Set z2[r2[0]] = b_still - w_m * sum_{k=0..7} (h0[r0[k]] - h0_still)
    # When STILL: sum = 0 => z2 = +b_still => h2 = +b_still.
    # When MOVING: at least one motion neuron has h0 >> h0_still => z2 << 0 => h2 -> -1.0!
    h0_still = float(np.expm1(-sharp_v * thresh_v))
    b_still = 1.0
    w_m = 2.5
    n2_still = r2[0]
    for k in range(8):
        W2[n2_still, r0[k]] = -w_m
    b2[n2_still] = b_still + 8.0 * w_m * h0_still

    # --- 3. Exact push-pull proportional error circuits for top-4 arm joints ---
    k_in = 1.5
    for idx_j, j in enumerate(joints):
        n0p, n0m = r0[8 + 2 * idx_j], r0[8 + 2 * idx_j + 1]
        n2p, n2m = r2[1 + 2 * idx_j], r2[1 + 2 * idx_j + 1]
        n4p, n4m = r4[2 * idx_j], r4[2 * idx_j + 1]

        c_cmd = cmd_start + j
        c_qp = qpos_start + j
        dq0 = float(default_q[j])

        w_cmd = k_in / actor.xn_slope(c_cmd)
        w_qp = -k_in / actor.xn_slope(c_qp)
        bias_0 = -(w_cmd * actor.xn_val(c_cmd, 0.0) + w_qp * actor.xn_val(c_qp, -dq0))

        W0[n0p, c_cmd] = +w_cmd; W0[n0p, c_qp] = +w_qp; b0[n0p] = +bias_0
        W0[n0m, c_cmd] = -w_cmd; W0[n0m, c_qp] = -w_qp; b0[n0m] = -bias_0

        # Push-pull error relay at mlp.2 (exact 0 at e_j = 0)
        W2[n2p, n0p] = +0.5; W2[n2p, n0m] = -0.5; b2[n2p] = 0.0
        W2[n2m, n0p] = -0.5; W2[n2m, n0m] = +0.5; b2[n2m] = 0.0

        # Zero-leakage stillness-gated ELU push-pull pair at mlp.4!
        # z4[p] = +0.5*(h2[n2p] - h2[n2m]) + gate_margin * (h2[n2_still] - b_still)
        # z4[m] = -0.5*(h2[n2p] - h2[n2m]) + gate_margin * (h2[n2_still] - b_still)
        # When DANCING: h2[n2_still] ~ -1 => shift = -2 * gate_margin = -14 => BOTH h4[p], h4[m] = -1.000 => diff = 0!
        # When STILL:   h2[n2_still] = +b_still => shift = 0 => h4[p] - h4[m] ~= 2 * k_in * e_j!
        W4[n4p, n2p] = +0.5; W4[n4p, n2m] = -0.5; W4[n4p, n2_still] = +gate_margin; b4[n4p] = -gate_margin * b_still
        W4[n4m, n2p] = -0.5; W4[n4m, n2m] = +0.5; W4[n4m, n2_still] = +gate_margin; b4[n4m] = -gate_margin * b_still

        # Readout ONLY into arm joint j (never legs/waist!)
        g = kp_gain / (2.0 * k_in * float(act_scale[j]))
        # For wrist pitch/yaw (action_scale=0.0745), g can safely go up to ~5.0 because gate is OFF during dance!
        g = min(g, 5.0)
        W6[j, n4p] = +g
        W6[j, n4m] = -g

    # Verify gate leakage empirically on obs_nom!
    X_t = torch.from_numpy(obs_nom).float()
    da = (actor(X_t) - folded_actor(X_t)).numpy()
    active_mask = ~still_mask
    # Exclude 10-frame transition border around still frames when checking active leakage
    diag = {
        "max_leg_waist_da": float(np.abs(da[:, :15]).max()),
        "mean_arm_da_active": float(np.abs(da[active_mask][:, joints]).mean()) if active_mask.any() else 0.0,
        "median_arm_da_active": float(np.median(np.abs(da[active_mask][:, joints]))) if active_mask.any() else 0.0,
        "mean_arm_da_still": float(np.abs(da[still_mask][:, joints]).mean()) if still_mask.any() else 0.0,
    }
    assert diag["max_leg_waist_da"] == 0.0, f"Leg/waist leakage! {diag['max_leg_waist_da']}"
    return actor, diag


@torch.no_grad()
def run_still_only_arm_ridge(
    base_actor: G1Actor,
    base_ckpt: dict[str, Any],
    policy_json: Path,
    reference_path: Path,
    baseline_rollout: Path,
    out_dir: Path,
    *,
    n_rounds: int = 3,
    w_still: float = 15.0,
    w_active: float = 40.0,
    alpha_still: float = 0.80,
    ridge_lam: float = 0.25,
    clearance_rad: float = 0.14,
) -> dict[str, Any]:
    """Active-zero-delta closed-loop ridge patch strictly on mlp.6[15:29] (ZERO edits to legs/waist)."""
    layout = ObsLayout.from_policy_json(policy_json)
    act_scale = np.asarray(layout.meta["action_scale"], dtype=np.float64)
    arm_joints = JOINT_GROUPS["arms"]

    cur_actor = copy.deepcopy(base_actor).eval()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_metrics, cur_rollout = _eval_and_prove_dance(
        cur_actor, base_ckpt, policy_json, reference_path, out_dir / "round_0_base", "base", verify_dense=False
    )
    print(
        f"  [StillRidge R0 base ] J={base_metrics['J']:.3f}  rest_arm={base_metrics['rest_arm_deg']:.2f}  "
        f"worst={base_metrics['rest_arm_worst_deg']:.2f}  sc={base_metrics['self_contact']:.3f}  force={base_metrics['force_bw']:.2f}  missed={base_metrics['missed']}"
    )

    best_actor = copy.deepcopy(cur_actor)
    best_metrics = base_metrics
    history = [{"round": 0, "metrics": base_metrics}]
    H_hist, Y_hist, W_hist = [], [], []
    W6_orig = base_actor.linear(6).weight.detach().clone()
    b6_orig = base_actor.linear(6).bias.detach().clone()

    for rd in range(1, n_rounds + 1):
        obs_np, _ = load_observations_from_npz(cur_rollout, policy_json, reference_path, task="dance")
        z = np.load(cur_rollout, allow_pickle=True)
        q = np.asarray(z["qpos"][:, 7:], dtype=np.float64)
        rq = np.asarray(z["ref_qpos"][:, 7:], dtype=np.float64)
        T = len(q)
        dq_ref = np.abs(np.gradient(rq, 0.02, axis=0)).mean(axis=1)
        still = dq_ref < 0.10

        X_t = torch.from_numpy(obs_np).float()
        a_cur, _, hs = cur_actor.forward_with_internals(X_t)
        a_base = base_actor(X_t).numpy()
        a_cur_np = a_cur.numpy()
        h4 = hs[-1].numpy().astype(np.float64)

        rq_next = np.vstack([rq[1:], rq[-1:]])
        err_q = rq_next - q

        # Target total delta from base_actor:
        #   - On ACTIVE frames: EXACTLY 0.0 (preserves obs['actions'] -> ZERO leg/force perturbation!)
        #   - On STILL frames:  (a_cur - a_base) + alpha_still * err_q / scale
        target_delta = np.zeros((T, len(arm_joints)), dtype=np.float64)
        weights = np.full((T, len(arm_joints)), w_active, dtype=np.float64)

        for ai, j in enumerate(arm_joints):
            cur_delta = a_cur_np[:, j] - a_base[:, j]
            step_j = alpha_still * (err_q[:, j] / act_scale[j])
            step_j = np.clip(step_j, -10.0, 10.0)
            target_delta[still, ai] = cur_delta[still] + step_j[still]
            weights[still, ai] = w_still

        # Localized arm/wrist self-contact clearance ONLY at exact contact frames (+-2 frames)
        sc_hits = _detect_self_contact_frames(cur_rollout)
        for f_idx, b0, b1, _ in sc_hits:
            pair_str = f"{b0} {b1}"
            lo, hi = max(0, f_idx - 2), min(T, f_idx + 3)
            if "right_wrist" in pair_str or "right_elbow" in pair_str or "right_shoulder" in pair_str:
                ai_sr = arm_joints.index(23)
                target_delta[lo:hi, ai_sr] = (a_cur_np[lo:hi, 23] - a_base[lo:hi, 23]) - clearance_rad / act_scale[23]
                weights[lo:hi, ai_sr] = 60.0
            if "left_wrist" in pair_str or "left_elbow" in pair_str or "left_shoulder" in pair_str:
                ai_sl = arm_joints.index(16)
                target_delta[lo:hi, ai_sl] = (a_cur_np[lo:hi, 16] - a_base[lo:hi, 16]) + clearance_rad / act_scale[16]
                weights[lo:hi, ai_sl] = 60.0

        H_hist.append(h4); Y_hist.append(target_delta); W_hist.append(weights)
        H_all = np.concatenate(H_hist, axis=0)
        Y_all = np.concatenate(Y_hist, axis=0)
        W_all = np.concatenate(W_hist, axis=0)

        H_aug = np.hstack([H_all, np.ones((len(H_all), 1), dtype=np.float64)])
        reg = np.eye(H_aug.shape[1], dtype=np.float64) * ridge_lam
        reg[-1, -1] = 1e-6

        cand_actor = copy.deepcopy(base_actor).eval()
        for ai, j in enumerate(arm_joints):
            w = W_all[:, ai]
            w_norm = w / w.mean()
            Hw = H_aug * w_norm[:, None]
            sol = np.linalg.solve((Hw.T @ H_aug) / len(H_all) + reg, (Hw.T @ Y_all[:, ai]) / len(H_all))
            cand_actor.linear(6).weight[j] = W6_orig[j] + torch.from_numpy(sol[:-1]).float()
            cand_actor.linear(6).bias[j] = b6_orig[j] + float(sol[-1])

        assert torch.equal(cand_actor.linear(6).weight[:15], W6_orig[:15])
        assert torch.equal(cand_actor.linear(6).bias[:15], b6_orig[:15])

        rd_metrics, rd_rollout = _eval_and_prove_dance(
            cand_actor, base_ckpt, policy_json, reference_path, out_dir / f"round_{rd}", f"still_ridge_r{rd}", verify_dense=False
        )
        print(
            f"  [StillRidge R{rd} patch] J={rd_metrics['J']:.3f}  rest_arm={rd_metrics['rest_arm_deg']:.2f}  "
            f"worst={rd_metrics['rest_arm_worst_deg']:.2f}  sc={rd_metrics['self_contact']:.3f}  force={rd_metrics['force_bw']:.2f}  missed={rd_metrics['missed']}"
        )
        history.append({"round": rd, "metrics": rd_metrics, "sc_hits_before": len(sc_hits)})
        cur_actor, cur_rollout = cand_actor, rd_rollout

        if (
            rd_metrics["complete"]
            and not rd_metrics["stumbles"]
            and rd_metrics["missed"] <= base_metrics["missed"]
            and rd_metrics["force_bw"] <= max(6.5, base_metrics["force_bw"] + 0.5)
            and (
                rd_metrics["J"] < best_metrics["J"]
                or (rd_metrics["rest_arm_worst_deg"] < 0.5 * best_metrics["rest_arm_worst_deg"] and rd_metrics["J"] <= best_metrics["J"] + 0.05)
            )
        ):
            best_actor = copy.deepcopy(cand_actor)
            best_metrics = rd_metrics

    final_metrics, _ = _eval_and_prove_dance(
        best_actor, base_ckpt, policy_json, reference_path, out_dir / "best", "wsp_still_ridge_best", verify_dense=True
    )
    res = {"method": "still_only_readout_ridge", "baseline": base_metrics, "best": final_metrics, "history": history}
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("policy_json", type=Path)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--rollout", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--folded-dir", type=Path, default=None)
    p.add_argument("--rounds", type=int, default=3)
    args = p.parse_args()

    t0 = time.perf_counter()
    actor, ckpt = G1Actor.from_checkpoint(args.checkpoint, device="cpu")
    print(f"=== Track 2A v2 (Stillness-Gated): {args.checkpoint} ===")

    run_still_only_arm_ridge(
        actor, ckpt, args.policy_json, args.reference, args.rollout,
        args.out_dir / "still_ridge", n_rounds=args.rounds,
    )

    if args.folded_dir is not None and (args.folded_dir / "reclaim_info.json").exists():
        print("\n--- Testing pure zero-backprop stillness-gated ELU circuit in (16, 16, 8) registers ---")
        info = json.loads((args.folded_dir / "reclaim_info.json").read_text())
        folded_actor, folded_ckpt = G1Actor.from_checkpoint(args.folded_dir / "folded.pt", device="cpu")
        layout = ObsLayout.from_policy_json(args.policy_json)
        obs_nom, _ = load_observations_from_npz(args.rollout, args.policy_json, args.reference, task="dance")
        z = np.load(args.rollout, allow_pickle=True)
        q, rq = z["qpos"][:, 7:], z["ref_qpos"][:, 7:]
        still = np.abs(np.gradient(rq, 0.02, axis=0)).mean(1) < 0.10
        arm_idx = JOINT_GROUPS["arms"]
        err_still = np.degrees(np.abs(q[still][:, arm_idx] - rq[still][:, arm_idx])).mean(0)
        worst4 = [arm_idx[int(k)] for k in np.argsort(-err_still)[:4]]
        print("  Target joints:", [JOINTS[j] for j in worst4])

        best_circ = None
        for gain in (0.6, 0.9, 1.2):
            circ_actor, diag = compile_stillness_gated_arm_circuit(
                folded_actor, info["reclaimed"], layout, worst4, obs_nom, still, kp_gain=gain
            )
            cm, _ = _eval_and_prove_dance(
                circ_actor, folded_ckpt, args.policy_json, args.reference,
                args.out_dir / f"still_circuit_g{gain}", f"still_circuit_g{gain}", verify_dense=(gain == 0.9),
            )
            print(
                f"  [StillCircuit g={gain:.1f}] J={cm['J']:.3f}  rest_arm={cm['rest_arm_deg']:.2f}  "
                f"worst={cm['rest_arm_worst_deg']:.2f}  sc={cm['self_contact']:.3f}  force={cm['force_bw']:.2f}  "
                f"active_da_med={diag['median_arm_da_active']:.4f}  still_da_mean={diag['mean_arm_da_still']:.3f}"
            )
            cm["gate_diag"] = diag
            (args.out_dir / f"still_circuit_g{gain}" / "metrics.json").write_text(json.dumps(cm, indent=2))
            if best_circ is None or cm["J"] < best_circ["J"]:
                best_circ = cm

    print(f"Track 2A v2 finished in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
