"""Track 2B: Dance J-Polish WSP Subspace Builder & Materializer.

Compiles 2 surgical circuits into (16, 16, 8) reclaimed registers of any Phase-B dance checkpoint:
  - Circuit 1 (r0[0..7] -> r2[0..7] -> r4[0..3]): Preview foot-lift & missed-step amplifier
    (wires preview +5/+10/+20 ankle heights & cmd_q - q knee/hip tracking error to leg joints)
  - Circuit 2 (r0[8..15] -> r2[8..15] -> r4[4..7]): Pre-touchdown impact softener & ankle buzz damper
    (wires downward velocity, knee extension speed, and ankle velocity to sagittal legs)

Restricts readout updates to 10 leg/waist joints [0,1,3,4,6,7,9,10,13,14] (keeping arms untouched!)
and exports pure-NumPy subspace_spec.npz for zero-gap 1 kHz CPU Sep-CMA-ES.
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
if str(WSP_DIR) not in sys.path:
    sys.path.insert(0, str(WSP_DIR))

from common import G1Actor, ObsLayout, compile_threshold_gate, export_actor_to_onnx
from subspace import CircuitSpec, G1WSPSubspace, ReadoutSpec
from track1_subspace import export_subspace_spec_npz

# 10 leg + waist balance/step/landing joints (leaves arms 15..28 untouched!)
DANCE_LEG_JOINTS = [0, 1, 3, 4, 6, 7, 9, 10, 13, 14]


def build_dance_subspace(
    folded_ckpt: Path,
    reclaim_info_json: Path | None,
    policy_json: Path,
    obs_sample: np.ndarray | None = None,
    device: str = "cpu",
    top_existing_k: int = 16,
    train_l0: bool = False,
    joints: list[int] | None = None,
    readout_only: bool = False,
) -> tuple[G1WSPSubspace, dict[str, Any]]:
    actor, _ = G1Actor.from_checkpoint(folded_ckpt, device=device)
    layout = ObsLayout.from_policy_json(policy_json)
    action_joints = joints if joints is not None else DANCE_LEG_JOINTS

    if readout_only:
        readout = ReadoutSpec(
            action_joints=action_joints,
            symmetric_lr=False,
            top_existing_k=top_existing_k,
            tune_bias=True,
            use_wsp_registers=False,
            scale_existing_head=0.035,
            scale_bias=0.05,
        )
        obs_t = torch.from_numpy(obs_sample).float() if obs_sample is not None else None
        sub = G1WSPSubspace(actor, {}, None, readout, obs_sample=obs_t, device=device)
        parity = sub.verify_parity(obs_t, tol=1e-5)
        return sub, {"dim": sub.dim, "parity": parity, "action_joints": action_joints, "top_existing_k": top_existing_k, "readout_only": True}

    assert reclaim_info_json is not None
    reclaimed = json.loads(reclaim_info_json.read_text())["reclaimed"]

    R0, R2, R4 = len(reclaimed["mlp.0"]), len(reclaimed["mlp.2"]), len(reclaimed["mlp.4"])
    assert (R0, R2, R4) == (16, 16, 8), f"Expected (16,16,8), got {(R0,R2,R4)}"

    c_cmd = layout.terms["command"][0]
    c_pos = layout.idx("motion_anchor_pos_b")
    c_ori = layout.idx("motion_anchor_ori_b")
    c_lin = layout.idx("base_lin_vel")
    c_ang = layout.idx("base_ang_vel")
    c_qp = layout.idx("joint_pos")
    c_qv = layout.idx("joint_vel")
    has_prev = "preview" in layout.terms
    if has_prev:
        p0 = layout.terms["preview"][0]  # stride 34: 0..28 q, 29 pel_z, 30 vx, 31 vy, 32 l_ank_z, 33 r_ank_z
        p1 = p0 + 34
        p2 = p0 + 68
        prev_cols_1 = [p0 + 32, p0 + 33, p1 + 32, p1 + 33, p2 + 32, p2 + 33, p0 + 29, p1 + 29]
        prev_cols_2 = [p0 + 29, p0 + 32, p0 + 33, p1 + 29, p1 + 32, p1 + 33]
    else:
        prev_cols_1, prev_cols_2 = [], []

    c1_in = [c_cmd + 0, c_cmd + 3, c_cmd + 6, c_cmd + 9, c_qp[0], c_qp[3], c_qp[6], c_qp[9], c_lin[2]] + prev_cols_1
    c2_in = [c_lin[0], c_lin[2], c_ang[0], c_ang[1], c_qp[0], c_qp[3], c_qp[4], c_qp[6], c_qp[9], c_qp[10],
             c_qv[3], c_qv[4], c_qv[9], c_qv[10]] + prev_cols_2
    l0_inputs = [c1_in] * 8 + [c2_in] * 8

    w0_prior = torch.zeros((R0, actor.obs_dim), dtype=torch.float32)
    b0_prior = torch.zeros(R0, dtype=torch.float32)
    default_q = layout.meta["default_joint_pos"]

    def set_gate(row: int, col: int, thresh: float, sharp: float, greater: bool):
        w, b = compile_threshold_gate(actor, col, thresh, sharpness=sharp, greater=greater)
        w0_prior[row, col] = w
        b0_prior[row] = b

    def set_err(row: int, j: int, sharp: float = 2.0):
        c1, c2 = c_cmd + j, c_qp[j]
        w1 = sharp / actor.xn_slope(c1)
        w2 = -sharp / actor.xn_slope(c2)
        w0_prior[row, c1] = w1
        w0_prior[row, c2] = w2
        b0_prior[row] = -(w1 * actor.xn_val(c1, 0.0) + w2 * actor.xn_val(c2, -float(default_q[j])))

    # Circuit 1: Foot lift & step tracking error detectors
    if has_prev:
        set_gate(0, p0 + 32, 0.065, 25.0, greater=True)   # L ankle lifts soon (+5 frames)
        set_gate(1, p1 + 32, 0.075, 25.0, greater=True)   # L ankle lifts (+10 frames)
        set_gate(2, p0 + 33, 0.065, 25.0, greater=True)   # R ankle lifts soon (+5 frames)
        set_gate(3, p1 + 33, 0.075, 25.0, greater=True)   # R ankle lifts (+10 frames)
    else:
        set_err(0, 0, +2.0); set_err(1, 0, -2.0)
        set_err(2, 6, +2.0); set_err(3, 6, -2.0)
    set_err(4, 3, +2.0)   # L knee shortfall (q_ref - q > 0)
    set_err(5, 0, -2.0)   # L hip flexion shortfall (q_ref - q < 0)
    set_err(6, 9, +2.0)   # R knee shortfall
    set_err(7, 6, -2.0)   # R hip flexion shortfall

    # Circuit 2: Impact softening & ankle buzz damping detectors
    set_gate(8, c_lin[2], -0.35, 3.0, greater=False)      # pelvis descending
    set_gate(9, c_qv[3], -2.5, 0.5, greater=False)        # L knee extending fast
    set_gate(10, c_qv[9], -2.5, 0.5, greater=False)       # R knee extending fast
    set_gate(11, c_qv[4], +2.0, 0.5, greater=True)        # L ankle pitch +vel (buzz/slap)
    set_gate(12, c_qv[4], -2.0, 0.5, greater=False)       # L ankle pitch -vel
    set_gate(13, c_qv[10], +2.0, 0.5, greater=True)       # R ankle pitch +vel
    set_gate(14, c_qv[10], -2.0, 0.5, greater=False)      # R ankle pitch -vel
    if has_prev:
        set_gate(15, p0 + 29, 0.72, 10.0, greater=False)  # low/crouching landing reference
    else:
        set_gate(15, c_ang[1], -1.5, 1.0, greater=False)

    # Block-diagonal w2_mask [16, 16] and w4_mask [8, 16]
    w2_mask = torch.zeros((R2, R0), dtype=torch.bool)
    w2_mask[0:8, 0:8] = True
    w2_mask[8:16, 8:16] = True

    w4_mask = torch.zeros((R4, R2), dtype=torch.bool)
    w4_mask[0:4, 0:8] = True
    w4_mask[4:8, 8:16] = True

    w2_prior = torch.eye(R2, R0, dtype=torch.float32) * 0.7
    b2_prior = torch.zeros(R2, dtype=torch.float32)
    w4_prior = torch.zeros((R4, R2), dtype=torch.float32)
    for k in range(4):
        w4_prior[k, 2 * k] = 0.6; w4_prior[k, 2 * k + 1] = 0.6
        w4_prior[4 + k, 8 + 2 * k] = 0.6; w4_prior[4 + k, 8 + 2 * k + 1] = 0.6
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
        action_joints=action_joints,
        symmetric_lr=False,
        top_existing_k=top_existing_k,
        tune_bias=True,
        use_wsp_registers=True,
        scale_l0=0.20,
        scale_l2=0.25,
        scale_l4=0.25,
        scale_wsp_head=0.10,
        scale_existing_head=0.025,
        scale_bias=0.04,
    )
    obs_t = torch.from_numpy(obs_sample).float() if obs_sample is not None else None
    sub = G1WSPSubspace(actor, reclaimed, circuit, readout, obs_sample=obs_t, device=device)
    parity = sub.verify_parity(obs_t, tol=1e-5)
    return sub, {"dim": sub.dim, "parity": parity, "action_joints": action_joints, "top_existing_k": top_existing_k}


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    for name in ("build", "materialize"):
        subp = sp.add_parser(name)
        subp.add_argument("--folded-dir", type=Path, default=None)
        subp.add_argument("--ckpt", type=Path, default=None, help="raw checkpoint for --readout-only mode")
        subp.add_argument("--policy-json", type=Path, required=True)
        subp.add_argument("--out-dir", type=Path, required=True)
        subp.add_argument("--top-k", type=int, default=16)
        subp.add_argument("--train-l0", action="store_true")
        subp.add_argument("--readout-only", action="store_true")
        if name == "materialize":
            subp.add_argument("--u-npy", type=Path, required=True)

    args = p.parse_args()
    ckpt_path = args.ckpt if args.readout_only else (args.folded_dir / "folded.pt")
    rec_json = None if args.readout_only else (args.folded_dir / "reclaim_info.json")
    obs_nom = None
    if args.folded_dir is not None and (args.folded_dir / "obs_cache.npz").exists():
        obs_nom = np.load(args.folded_dir / "obs_cache.npz")["obs_nom"]
    sub, meta = build_dance_subspace(
        ckpt_path, rec_json, args.policy_json, obs_sample=obs_nom, device="cpu",
        top_existing_k=args.top_k, train_l0=args.train_l0, readout_only=args.readout_only,
    )
    if args.cmd == "build":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        export_subspace_spec_npz(sub, args.out_dir / "subspace_spec.npz")
        (args.out_dir / "subspace_meta.json").write_text(json.dumps(meta, indent=2))
        print(f"Built dance WSP subspace: dim={meta['dim']} (readout_only={args.readout_only}), parity={meta['parity']}")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        u = torch.from_numpy(np.load(args.u_npy)).float()
        actor_mat = sub.materialize_actor(u)
        _, base_ckpt = G1Actor.from_checkpoint(ckpt_path, device="cpu")
        ckpt_out = args.out_dir / "wsp_dance.pt"
        torch.save(actor_mat.write_into_checkpoint(base_ckpt), ckpt_out)
        onnx_diff = export_actor_to_onnx(
            actor_mat, args.out_dir / "export", policy_json_src=args.policy_json,
            checkpoint_name=ckpt_out.name, sample_obs=obs_nom,
        )
        print(f"Materialized {ckpt_out} & export/policy.onnx (onnx_diff={onnx_diff:.2e})")


if __name__ == "__main__":
    main()
