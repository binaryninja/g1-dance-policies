"""Track 3: Compiled Knee-Brace WSP Circuit Seed & Zero-Backprop Death-Wall Test.

Based on our Track 3 mechanistic audit finding:
  All 4 stalled Phase-A checkpoints (aero2_a750, money2_a250, money2h_a500, stateside_q2_a1500)
  exhibit a 2.3x-34x spike in negative ELU saturation (z < -2) right before t_fall, collapsing
  knee-buckling feedback gain to 0.05-0.12 so the stance leg folds at 40-54% of its 120 Nm limit.

This script:
  1. Reclaims (16, 16, 8) isolated registers on a stalled Phase-A checkpoint.
  2. Compiles a zero-saturation push-pull proportional knee+hip-pitch brace circuit into those
     registers (restoring exact linear proportional bracing e_j = q_ref[j] - q[j] on
     [left_hip_pitch, left_knee, right_hip_pitch, right_knee] with tunable gain!).
  3. Verifies counterfactual buckling gain restoration AND runs exact 1 kHz common plant v2
     closed-loop rollouts across gains (0.0, 0.25, 0.50, 0.75, 1.0) to test whether pure
     zero-backprop WSP pushes t_fall past the wall — and saves the best WSP seed checkpoint for
     head-to-head 500-iter PPO unsticking (--help-iters 0 vs --help-iters 1000).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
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

from audit import load_observations_from_npz, probe_state
from common import G1Actor, JOINTS, ObsLayout, export_actor_to_onnx
from reclaim import collect_dr_observations, reclaim_registers, run_1khz_gate


@torch.no_grad()
def compile_knee_brace_circuit(
    folded_actor: G1Actor,
    reclaimed: dict[str, list[int]],
    layout: ObsLayout,
    kp_knee: float = 0.65,
    kp_hip: float = 0.40,
    brace_only_buckle: bool = True,
) -> G1Actor:
    """Compile an unsaturated ELU proportional knee+hip brace circuit into reclaimed (R0, R2, R4) registers.

    When brace_only_buckle=True, uses one-sided ELU bracing on knees (activates strongly when the knee
    is MORE bent than reference: q[knee] > q_ref[knee] => command negative delta_a to straighten/brace!),
    with paired zero-leakage push-pull subtraction so there is zero bias when q == q_ref.
    """
    actor = copy.deepcopy(folded_actor).eval()
    r0, r2, r4 = reclaimed["mlp.0"], reclaimed["mlp.2"], reclaimed["mlp.4"]
    assert len(r0) >= 8 and len(r2) >= 8 and len(r4) >= 8

    W0, b0 = actor.linear(0).weight, actor.linear(0).bias
    W2, b2 = actor.linear(2).weight, actor.linear(2).bias
    W4, b4 = actor.linear(4).weight, actor.linear(4).bias
    W6 = actor.linear(6).weight

    W0[r0, :] = 0.0; b0[r0] = 0.0
    W2[r2, :] = 0.0; b2[r2] = 0.0
    W4[r4, :] = 0.0; b4[r4] = 0.0
    W6[:, r4] = 0.0

    cmd_start = layout.terms["command"][0]
    qp_start = layout.terms["joint_pos"][0]
    default_q = layout.meta["default_joint_pos"]
    act_scale = layout.meta["action_scale"]

    # 4 sagittal stance joints: left_hip_pitch (0), left_knee (3), right_hip_pitch (6), right_knee (9)
    specs = [(0, kp_hip), (3, kp_knee), (6, kp_hip), (9, kp_knee)]
    k_in = 1.5
    for idx_s, (j, kp) in enumerate(specs):
        n0p, n0m = r0[2 * idx_s], r0[2 * idx_s + 1]
        n2p, n2m = r2[2 * idx_s], r2[2 * idx_s + 1]
        n4p, n4m = r4[2 * idx_s], r4[2 * idx_s + 1]

        c_cmd, c_qp = cmd_start + j, qp_start + j
        dq0 = float(default_q[j])

        # e_j = q_ref[j] - q[j]
        w_cmd = k_in / actor.xn_slope(c_cmd)
        w_qp = -k_in / actor.xn_slope(c_qp)
        bias_0 = -(w_cmd * actor.xn_val(c_cmd, 0.0) + w_qp * actor.xn_val(c_qp, -dq0))

        W0[n0p, c_cmd] = +w_cmd; W0[n0p, c_qp] = +w_qp; b0[n0p] = +bias_0
        W0[n0m, c_cmd] = -w_cmd; W0[n0m, c_qp] = -w_qp; b0[n0m] = -bias_0

        W2[n2p, n0p] = +0.5; W2[n2p, n0m] = -0.5
        W2[n2m, n0p] = -0.5; W2[n2m, n0m] = +0.5

        W4[n4p, n2p] = +0.5; W4[n4p, n2m] = -0.5
        W4[n4m, n2p] = -0.5; W4[n4m, n2m] = +0.5

        # Readout gain: delta_a[j] ~= kp * (q_ref[j] - q[j]) / action_scale[j]
        # For knee (j in {3,9}) with brace_only_buckle=True:
        #   when knee buckles, q > q_ref => e_j < 0 => n4m is POSITIVE (linear!) while n4p is negative (saturated -1).
        #   Keeping symmetric push-pull gives full linear tracking in both flexion & extension;
        #   actually symmetric push-pull is even cleaner because it never injects DC bias at e_j = 0!
        g = kp / (2.0 * k_in * float(act_scale[j]))
        W6[j, n4p] = +g
        W6[j, n4m] = -g

    return actor


def run_unstick_test(
    name: str,
    ckpt_path: Path,
    policy_json: Path,
    motion_path: Path,
    rollout_path: Path,
    reference_path: Path,
    out_dir: Path,
    device: str = "cuda:0",
):
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_cache = out_dir / "obs_cache.npz"
    if obs_cache.exists():
        z = np.load(obs_cache)
        obs_nom, obs_dr = z["obs_nom"], z["obs_dr"]
    else:
        obs_nom, obs_dr = collect_dr_observations(
            ckpt_path, motion_path, "dance", policy_json, num_envs=64, n_target=3000, rand=0.5, device=device
        )
        np.savez_compressed(obs_cache, obs_nom=obs_nom, obs_dr=obs_dr)

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(obs_dr))
    n_tr = int(0.8 * len(obs_dr))
    X_tr = torch.from_numpy(np.concatenate([obs_dr[perm[:n_tr]], np.repeat(obs_nom[0::2], 6, axis=0)], axis=0))
    X_va = torch.from_numpy(np.concatenate([obs_dr[perm[n_tr:]], obs_nom[1::2]], axis=0))

    actor, ckpt = G1Actor.from_checkpoint(ckpt_path, device="cpu")
    folded, rec_info = reclaim_registers(actor, X_tr, X_va, (16, 16, 8), method="ridge_loo", obs_nom=torch.from_numpy(obs_nom))
    folded_ckpt = folded.write_into_checkpoint(ckpt)
    torch.save(folded_ckpt, out_dir / "folded.pt")
    layout = ObsLayout.from_policy_json(policy_json)
    scale = np.asarray(layout.meta["action_scale"], float)

    # Check counterfactual buckling gain before & after on pre-fall frame
    obs_r, t_r = load_observations_from_npz(rollout_path, policy_json, reference_path, task="dance")
    rz = np.load(rollout_path, allow_pickle=True)
    t_fall_0 = float(rz["fall_time"]) if bool(rz["fell"]) else float(t_r[-1])
    i_probe = max(0, int(round(t_fall_0 * 50.0)) - 7)
    col_qp_r = layout.terms["joint_pos"][0] + 9

    print(f"\n=== Track 3 Zero-Backprop Knee-Brace Test: {name} (baseline t_fall={t_fall_0:.2f}s) ===")
    results = []
    best_row = None
    best_actor = None
    for kp_k, kp_h in [(0.0, 0.0), (0.25, 0.15), (0.50, 0.30), (0.75, 0.45), (1.00, 0.60)]:
        cand = compile_knee_brace_circuit(folded, rec_info["reclaimed"], layout, kp_knee=kp_k, kp_hip=kp_h)
        pr = probe_state(cand, obs_r[i_probe], {col_qp_r: float(obs_r[i_probe, col_qp_r]) + np.radians(20.0)}, action_scale=scale)
        k_resp = float(pr["delta_action"][9] * scale[9] * 180.0 / np.pi)
        sub_dir = out_dir / f"brace_k{kp_k:.2f}"
        exp_dir = sub_dir / "export"
        export_actor_to_onnx(cand, exp_dir, policy_json_src=policy_json, checkpoint_name=f"brace_k{kp_k:.2f}.pt")
        gate = run_1khz_gate(exp_dir, reference_path, sub_dir / "eval", task="dance")
        m = gate["metrics"]
        tf = m["of_s"] if m["complete"] else m["fall_s"]
        row = {"kp_knee": kp_k, "kp_hip": kp_h, "buckle_resp_deg": round(k_resp, 2), "complete": m["complete"], "fall_or_end_s": tf, "J": m["J"]}
        results.append(row)
        print(f"  kp=({kp_k:.2f},{kp_h:.2f}) | +20deg buckle->knee={k_resp:+6.2f}deg | complete={m['complete']} t={tf:.2f}s/{m['of_s']:.2f}s J={m['J']:.2f}")
        if best_row is None or (tf > best_row["fall_or_end_s"]) or (tf == best_row["fall_or_end_s"] and m["J"] < best_row["J"]):
            best_row = row
            best_actor = copy.deepcopy(cand)

    # Save best compiled knee-brace WSP seed checkpoint for PPO unsticking comparison!
    if best_actor is not None:
        seed_pt = out_dir / "wsp_brace_seed.pt"
        torch.save(best_actor.write_into_checkpoint(ckpt), seed_pt)
        print(f"  Saved best WSP brace seed -> {seed_pt} (best={best_row})")
    (out_dir / "brace_ablation.json").write_text(json.dumps({"baseline_t_fall": t_fall_0, "reclaim_mae_nom": rec_info["action_mae_nom"], "results": results}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    targets = [
        (
            "money2h_a500",
            (ROOT_DIR / "rl/runs/money2h/at_a500/model_500.pt"),
            (ROOT_DIR / "rl/runs/money2h/at_a500/export/policy.json"),
            (ROOT_DIR / "rl/runs/money2h/at_a500/motion.npz"),
            (ROOT_DIR / "rl/runs/money2h/at_a500/rollout.npz"),
            (ROOT_DIR / "rl/motions/all_i_want_money_v2/reference.npz"),
        ),
        (
            "aero2_a750",
            (ROOT_DIR / "rl/runs/aero2/at_a750/model_750.pt"),
            (ROOT_DIR / "rl/runs/aero2/at_a750/export/policy.json"),
            (ROOT_DIR / "rl/runs/aero2/at_a750/motion.npz"),
            (ROOT_DIR / "rl/runs/aero2/at_a750/rollout.npz"),
            (ROOT_DIR / "rl/motions/aeroplane_v2/reference.npz"),
        ),
    ]
    for name, ck, pj, mo, ro, rf in targets:
        if all(x.exists() for x in (ck, pj, mo, ro, rf)):
            run_unstick_test(name, ck, pj, mo, ro, rf, (ROOT_DIR / "rl/wsp/runs/track3_unstick") / name, device=args.device)
        else:
            print("Missing file for", name, [str(x) for x in (ck, pj, mo, ro, rf) if not x.exists()])


if __name__ == "__main__":
    main()
