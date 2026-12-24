"""Track 1 Backflip WSP Subspace Builder, Compiled ELU Circuits, & Materializer.

Compiles 3 physics-grounded circuits into the (16, 16, 8) ridge-folded registers of
backflip_v4_soft/model_899.pt:
  - Circuit A (r0[0..5] -> r2[0..5] -> r4[0..2]): Pre-touchdown knee compliance & uphill height coupling
  - Circuit B (r0[6..9] -> r2[6..9] -> r4[3..4]): Inverted tuck left_hip_roll self-collision clearance
  - Circuit C (r0[10..15] -> r2[10..15] -> r4[5..7]): Post-touchdown backward-momentum recovery (slope_+1deg)

Exports a pure-NumPy subspace_spec.npz so exact 1 kHz CPU Sep-CMA-ES can run in .venv
with zero PyTorch/ONNX overhead per candidate, and materializes winning vectors u back into standard
rsl_rl model.pt + policy.onnx with <1e-5 parity.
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
if str(WSP_DIR) not in sys.path:
    sys.path.insert(0, str(WSP_DIR))

from common import G1Actor, ObsLayout, compile_threshold_gate, export_actor_to_onnx
from subspace import CircuitSpec, G1WSPSubspace, ReadoutSpec

# 9 key joints for backflip impact softening, left-hip tuck clearance, and uphill pitch recovery:
# L/R hip_pitch (0,6), L/R hip_roll (1,7), L/R knee (3,9), L/R ankle_pitch (4,10), waist_pitch (14)
BACKFLIP_JOINTS = [0, 1, 3, 4, 6, 7, 9, 10, 14]


def build_backflip_subspace(
    folded_ckpt: Path,
    reclaim_info_json: Path,
    policy_json: Path,
    obs_sample: np.ndarray | None = None,
    device: str = "cpu",
    top_existing_k: int = 16,
    train_l0: bool = True,
) -> tuple[G1WSPSubspace, dict[str, Any]]:
    actor, ckpt = G1Actor.from_checkpoint(folded_ckpt, device=device)
    reclaim_info = json.loads(reclaim_info_json.read_text())
    reclaimed = reclaim_info["reclaimed"]
    layout = ObsLayout.from_policy_json(policy_json)

    R0 = len(reclaimed["mlp.0"])
    R2 = len(reclaimed["mlp.2"])
    R4 = len(reclaimed["mlp.4"])
    assert (R0, R2, R4) == (16, 16, 8), f"Expected (16, 16, 8) registers, got {(R0, R2, R4)}"

    # Exact observation column indices
    c_pos = layout.idx("motion_anchor_pos_b")        # [58, 59, 60] (x, y, z)
    c_ori = layout.idx("motion_anchor_ori_b")        # [61..66]
    c_lin = layout.idx("base_lin_vel")               # [67, 68, 69] (vx, vy, vz)
    c_ang = layout.idx("base_ang_vel")               # [70, 71, 72] (wx, wy, wz)
    c_qp = layout.idx("joint_pos")                   # [73..101]
    c_qv = layout.idx("joint_vel")                   # [102..130]
    fp0 = layout.terms["flip_preview"][0]            # +5 frames: 0..28 q, 29 pel_z, 30..32 g, 33..35 v, 36..38 w
    fp1 = fp0 + 39                                   # +10 frames

    # Circuit A (6 neurons): Pre-touchdown knee compliance & uphill height coupling
    cA_in = [
        c_lin[0], c_lin[2], c_pos[2], c_ori[0], c_ori[2], c_ori[4],
        c_qp[0], c_qp[3], c_qp[6], c_qp[9], c_qv[3], c_qv[9],
        fp0 + 29, fp0 + 32, fp0 + 35, fp1 + 32,
    ]
    # Circuit B (4 neurons): Inverted tuck self-collision clearance (left_hip_roll_link / pelvis)
    cB_in = [
        c_ori[0], c_ori[2], c_ori[4], c_ang[1],
        c_qp[0], c_qp[1], c_qp[3], c_qp[6], c_qp[7], c_qp[9],
        fp0 + 30, fp0 + 32, fp0 + 37, fp1 + 32,
    ]
    # Circuit C (6 neurons): Post-touchdown backward-momentum recovery (slope_+1deg)
    cC_in = [
        c_lin[0], c_lin[2], c_ang[1], c_pos[0], c_pos[2], c_ori[0], c_ori[2], c_ori[4],
        c_qp[0], c_qp[3], c_qp[4], c_qp[6], c_qp[9], c_qp[10], c_qp[14],
        c_qv[3], c_qv[9], fp0 + 29, fp0 + 32, fp0 + 33,
    ]
    l0_inputs = [cA_in] * 6 + [cB_in] * 4 + [cC_in] * 6

    # Compiled ELU priors (zero-perturbation warm-start since W6[:, r4] starts at 0.0!)
    w0_prior = torch.zeros((R0, actor.obs_dim), dtype=torch.float32)
    b0_prior = torch.zeros(R0, dtype=torch.float32)

    def set_gate(row: int, col: int, thresh: float, sharp: float, greater: bool):
        w, b = compile_threshold_gate(actor, col, thresh, sharpness=sharp, greater=greater)
        w0_prior[row, col] = w
        b0_prior[row] = b

    # Circuit A priors
    set_gate(0, c_lin[2], -0.8, 2.5, greater=False)     # descending fast: vz < -0.8 m/s
    set_gate(1, fp0 + 32, -0.5, 3.0, greater=False)     # re-entering upright: fprev+5.gz < -0.5
    set_gate(2, c_qv[3], -4.0, 0.4, greater=False)      # left knee extending fast: dq[3] < -4 rad/s
    set_gate(3, c_pos[2], -0.015, 25.0, greater=False)  # uphill/early contact: anchor_pos_z < -1.5cm
    set_gate(4, c_qv[9], -4.0, 0.4, greater=False)      # right knee extending fast: dq[9] < -4 rad/s
    set_gate(5, fp0 + 29, 0.68, 8.0, greater=False)     # low pelvis approaching floor: pel_z < 0.68m

    # Circuit B priors (inverted tuck self-collision window t=1.33-1.43s)
    set_gate(6, fp0 + 32, +0.2, 3.0, greater=True)      # inverted: fprev+5.gz > +0.2
    set_gate(7, c_qp[0], -0.8, 2.0, greater=False)      # deep left hip flexion
    set_gate(8, c_qp[3], +0.6, 2.0, greater=True)       # deep left knee tuck
    set_gate(9, c_ang[1], -8.0, 0.3, greater=False)     # peak backward flip spin

    # Circuit C priors (post-touchdown slope_+1deg backward momentum guard t=1.65-2.20s)
    set_gate(10, c_lin[0], -0.75, 2.5, greater=False)   # backward drift: vx < -0.75 m/s
    set_gate(11, fp0 + 32, -0.80, 4.0, greater=False)   # upright landing/recovery: gz < -0.80
    set_gate(12, c_ang[1], -1.8, 0.8, greater=False)    # pitching backward: wy < -1.8 rad/s
    set_gate(13, c_pos[0], +0.04, 10.0, greater=True)   # reference ahead of robot (robot behind)
    set_gate(14, c_qp[4], -0.25, 3.0, greater=False)    # ankle dorsiflexion during squat
    set_gate(15, c_lin[2], -0.3, 2.0, greater=False)    # sinking post-landing

    # Block-diagonal w2_mask [16, 16] and w4_mask [8, 16] keeping the 3 circuits modular & compact
    w2_mask = torch.zeros((R2, R0), dtype=torch.bool)
    w2_mask[0:6, 0:6] = True
    w2_mask[6:10, 6:10] = True
    w2_mask[10:16, 10:16] = True

    w4_mask = torch.zeros((R4, R2), dtype=torch.bool)
    w4_mask[0:3, 0:6] = True
    w4_mask[3:5, 6:10] = True
    w4_mask[5:8, 10:16] = True

    # ELU active-high (+1 shift) gentle identity/AND priors in w2 and w4
    w2_prior = torch.eye(R2, R0, dtype=torch.float32) * 0.6
    b2_prior = torch.zeros(R2, dtype=torch.float32)
    # Example AND wiring: r2[0] = AND(descending, re-entering upright) with ELU +1 shift
    w2_prior[0, 0] = 0.7; w2_prior[0, 1] = 0.7; b2_prior[0] = 0.4
    # r2[6] = AND(inverted, deep left hip flexion)
    w2_prior[6, 6] = 0.8; w2_prior[6, 7] = 0.7; b2_prior[6] = 0.5
    # r2[10] = AND(backward drift, upright recovery)
    w2_prior[10, 10] = 0.7; w2_prior[10, 11] = 0.7; b2_prior[10] = 0.4

    w4_prior = torch.zeros((R4, R2), dtype=torch.float32)
    w4_prior[0, 0] = 0.8; w4_prior[1, 2] = 0.8; w4_prior[2, 3] = 0.8
    w4_prior[3, 6] = 0.8; w4_prior[4, 8] = 0.8
    w4_prior[5, 10] = 0.8; w4_prior[6, 12] = 0.8; w4_prior[7, 13] = 0.8
    b4_prior = torch.zeros(R4, dtype=torch.float32)

    circuit = CircuitSpec(
        l0_inputs=l0_inputs,
        w0_prior=w0_prior, b0_prior=b0_prior,
        w2_prior=w2_prior, b2_prior=b2_prior,
        w4_prior=w4_prior, b4_prior=b4_prior,
        train_l0=train_l0, train_l2=True, train_l4=True,
        w2_mask=w2_mask, w4_mask=w4_mask,
    )
    readout = ReadoutSpec(
        action_joints=BACKFLIP_JOINTS,
        symmetric_lr=False,  # L/R untied to fix asymmetric L-knee 22BW stomp & L-hip self-col!
        top_existing_k=top_existing_k,
        tune_bias=True,
        use_wsp_registers=True,
        scale_l0=0.20,
        scale_l2=0.25,
        scale_l4=0.25,
        scale_wsp_head=0.14,
        scale_existing_head=0.035,
        scale_bias=0.06,
    )

    obs_t = torch.from_numpy(obs_sample).float() if obs_sample is not None else None
    sub = G1WSPSubspace(actor, reclaimed, circuit, readout, obs_sample=obs_t, device=device)
    parity = sub.verify_parity(obs_t, tol=1e-5)
    meta = {
        "dim": sub.dim,
        "parity": parity,
        "action_joints": BACKFLIP_JOINTS,
        "top_existing_k": top_existing_k,
        "train_l0": train_l0,
        "reclaimed": reclaimed,
    }
    return sub, meta


def export_subspace_spec_npz(sub: G1WSPSubspace, out_npz: Path) -> None:
    """Export pure-NumPy spec of G1WSPSubspace for zero-PyTorch 1 kHz CPU Sep-CMA-ES."""
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    # Pack l0_slices into flat arrays
    l0_rows, l0_cols, l0_u_idx = [], [], []
    for row_i, cols_t, s0, s1 in sub.l0_slices:
        for k, col in enumerate(cols_t.cpu().tolist()):
            l0_rows.append(row_i)
            l0_cols.append(col)
            l0_u_idx.append(s0 + k)

    l2_rr = sub.l2_w_idx[0].cpu().numpy() if sub.l2_w_idx is not None else np.zeros(0, np.int64)
    l2_cc = sub.l2_w_idx[1].cpu().numpy() if sub.l2_w_idx is not None else np.zeros(0, np.int64)
    l2_sl = np.array(sub.l2_w_idx[2:4] if sub.l2_w_idx is not None else (0, 0), np.int64)

    l4_rr = sub.l4_w_idx[0].cpu().numpy() if sub.l4_w_idx is not None else np.zeros(0, np.int64)
    l4_cc = sub.l4_w_idx[1].cpu().numpy() if sub.l4_w_idx is not None else np.zeros(0, np.int64)
    l4_sl = np.array(sub.l4_w_idx[2:4] if sub.l4_w_idx is not None else (0, 0), np.int64)

    np.savez(
        out_npz,
        dim=np.int64(sub.dim),
        eps=np.float32(sub.base.eps),
        obs_mean=sub.base.obs_mean.cpu().numpy().astype(np.float32),
        obs_std=sub.base.obs_std.cpu().numpy().astype(np.float32),
        W0_base=sub.W0_base.cpu().numpy().astype(np.float32),
        b0_base=sub.b0_base.cpu().numpy().astype(np.float32),
        W2_base=sub.W2_base.cpu().numpy().astype(np.float32),
        b2_base=sub.b2_base.cpu().numpy().astype(np.float32),
        W4_base=sub.W4_base.cpu().numpy().astype(np.float32),
        b4_base=sub.b4_base.cpu().numpy().astype(np.float32),
        W6_base=sub.W6_base.cpu().numpy().astype(np.float32),
        b6_base=sub.b6_base.cpu().numpy().astype(np.float32),
        r0=sub.r0_t.cpu().numpy().astype(np.int64),
        r2=sub.r2_t.cpu().numpy().astype(np.int64),
        r4=sub.r4_t.cpu().numpy().astype(np.int64),
        top_h4_idx=sub.top_h4_idx.cpu().numpy().astype(np.int64),
        C_mat=sub.C_mat.cpu().numpy().astype(np.float32),
        theta0=sub.theta0.cpu().numpy().astype(np.float32),
        scales=sub.scales.cpu().numpy().astype(np.float32),
        w0_fixed=sub.w0_fixed.cpu().numpy().astype(np.float32),
        b0_fixed=sub.b0_fixed.cpu().numpy().astype(np.float32),
        w2_fixed=sub.w2_fixed.cpu().numpy().astype(np.float32),
        b2_fixed=sub.b2_fixed.cpu().numpy().astype(np.float32),
        w4_fixed=sub.w4_fixed.cpu().numpy().astype(np.float32),
        b4_fixed=sub.b4_fixed.cpu().numpy().astype(np.float32),
        l0_rows=np.array(l0_rows, np.int64),
        l0_cols=np.array(l0_cols, np.int64),
        l0_u_idx=np.array(l0_u_idx, np.int64),
        l0_b_slice=np.array(sub.l0_b_slice if sub.l0_b_slice is not None else (-1, -1), np.int64),
        l2_rr=l2_rr, l2_cc=l2_cc, l2_sl=l2_sl,
        l2_b_slice=np.array(sub.l2_b_slice if sub.l2_b_slice is not None else (-1, -1), np.int64),
        l4_rr=l4_rr, l4_cc=l4_cc, l4_sl=l4_sl,
        l4_b_slice=np.array(sub.l4_b_slice if sub.l4_b_slice is not None else (-1, -1), np.int64),
        w6_wsp_slice=np.array(sub.w6_wsp_slice if sub.w6_wsp_slice is not None else (-1, -1), np.int64),
        w6_ex_slice=np.array(sub.w6_ex_slice if sub.w6_ex_slice is not None else (-1, -1), np.int64),
        b6_slice=np.array(sub.b6_slice if sub.b6_slice is not None else (-1, -1), np.int64),
    )


def main():
    p = argparse.ArgumentParser()
    sub_p = p.add_subparsers(dest="cmd", required=True)

    b = sub_p.add_parser("build")
    b.add_argument("--folded-dir", type=Path, required=True)
    b.add_argument("--policy-json", type=Path, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--top-k", type=int, default=16)
    b.add_argument("--freeze-l0", action="store_true")

    m = sub_p.add_parser("materialize")
    m.add_argument("--folded-dir", type=Path, required=True)
    m.add_argument("--policy-json", type=Path, required=True)
    m.add_argument("--u-npy", type=Path, required=True)
    m.add_argument("--out-dir", type=Path, required=True)
    m.add_argument("--top-k", type=int, default=16)
    m.add_argument("--freeze-l0", action="store_true")

    args = p.parse_args()
    obs_cache = args.folded_dir / "obs_cache.npz"
    if not obs_cache.exists():  # without it a different set of existing neurons is chosen, and u no longer fits
        p.error(f"{obs_cache} is missing; reclaim.py writes it next to folded.pt")
    obs_nom = np.load(obs_cache)["obs_nom"]
    sub, meta = build_backflip_subspace(
        args.folded_dir / "folded.pt",
        args.folded_dir / "reclaim_info.json",
        args.policy_json,
        obs_sample=obs_nom,
        device="cpu",
        top_existing_k=args.top_k,
        train_l0=not args.freeze_l0,
    )

    if args.cmd == "build":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        export_subspace_spec_npz(sub, args.out_dir / "subspace_spec.npz")
        (args.out_dir / "subspace_meta.json").write_text(json.dumps(meta, indent=2))
        print(f"Built backflip WSP subspace: dim={meta['dim']} ({100*meta['dim']/311261:.3f}% of actor), parity={meta['parity']}")
    elif args.cmd == "materialize":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        u = torch.from_numpy(np.load(args.u_npy)).float()
        actor_mat = sub.materialize_actor(u)
        _, base_ckpt = G1Actor.from_checkpoint(args.folded_dir / "folded.pt", device="cpu")
        ckpt_out = args.out_dir / "wsp_backflip.pt"
        torch.save(actor_mat.write_into_checkpoint(base_ckpt), ckpt_out)
        onnx_diff = export_actor_to_onnx(
            actor_mat, args.out_dir / "export", policy_json_src=args.policy_json,
            checkpoint_name=ckpt_out.name, sample_obs=obs_nom,
        )
        print(f"Materialized {ckpt_out} & export/policy.onnx (onnx_diff={onnx_diff:.2e})")


if __name__ == "__main__":
    main()
