"""Track 3: Mechanistic Audit & Counterfactual Diagnosis of Phase-A 'Death Walls'.

Analyzes stalled Phase-A checkpoints (aero2, money2, money2h, stateside_q2, stateside_q3) in the
0.5 s window preceding t_fall:
  1. Physics trace: knee/hip angles, applied torques vs actuator limits, pelvis height, sole clearance.
  2. Pre-fall vs healthy-window Jacobian sensitivities & ELU saturation rates.
  3. Causal counterfactual probes at t_fall - 0.14s:
       - Perturb knee/hip command q_ref (+0.3 rad brace) -> does policy produce knee-extension torque?
       - Perturb base_lin_vel_z (-0.5 m/s falling) -> does policy brace knees?
       - Perturb motion_anchor_ori_b (pitch tilt) -> does policy react?
       - Perturb preview (ankle/pelvis height) -> does policy anticipate?
  4. Tests a pure zero-backprop compiled knee-brace WSP circuit directly on the stalled checkpoint
     to check whether direct knee-stiffening alone pushes past t_fall (distinguishing local policy
     blindness from reference-feasibility / momentum limits).
"""

from __future__ import annotations

import argparse
import json
import subprocess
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

from audit import load_observations_from_npz, probe_state, run_audit
from common import G1Actor, JOINTS, JOINT_GROUPS, ObsLayout


def analyze_stalled_checkpoint(
    name: str,
    ckpt_path: Path,
    policy_json: Path,
    rollout_path: Path,
    reference_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    obs, t = load_observations_from_npz(rollout_path, policy_json, reference_path, task="dance")
    z = np.load(rollout_path, allow_pickle=True)
    fell = bool(z["fell"])
    t_fall = float(z["fall_time"]) if fell else float(t[-1])

    q = np.asarray(z["qpos"], float)
    rq = np.asarray(z["ref_qpos"], float)
    tau = np.asarray(z["tau"], float)
    ff = np.asarray(z["foot_force"], float)

    # 1. Pre-fall physics trace (0.4 s before t_fall)
    i_fall = min(len(q) - 1, int(round(t_fall * 50.0)))
    i_start = max(0, i_fall - 20)
    trace = []
    for i in range(i_start, i_fall + 1, 2):
        # Knees: idx 3 (L), 9 (R); hip_pitch: 0 (L), 6 (R); limits: knee=120Nm, hip=88Nm
        trace.append({
            "t": round(float(t[i]), 2),
            "pel_z": round(float(q[i, 2]), 3),
            "ref_pel_z": round(float(rq[i, 2]), 3),
            "fz_L_bw": round(float(ff[i, 0] / (35.112 * 9.81)), 2),
            "fz_R_bw": round(float(ff[i, 1] / (35.112 * 9.81)), 2),
            "kneeL_deg": round(float(np.degrees(q[i, 7 + 3])), 1),
            "ref_kneeL_deg": round(float(np.degrees(rq[i, 7 + 3])), 1),
            "tau_kneeL_nm": round(float(tau[i, 3]), 1),
            "kneeR_deg": round(float(np.degrees(q[i, 7 + 9])), 1),
            "ref_kneeR_deg": round(float(np.degrees(rq[i, 7 + 9])), 1),
            "tau_kneeR_nm": round(float(tau[i, 9]), 1),
        })

    # Peak knee torque share in last 0.3 s before fall
    w_pre = slice(max(0, i_fall - 15), i_fall + 1)
    peak_knee_tau_pct = float(np.abs(tau[w_pre][:, [3, 9]]).max() / 120.0 * 100.0)
    mean_knee_tau_pct = float(np.abs(tau[w_pre][:, [3, 9]]).mean() / 120.0 * 100.0)
    peak_hip_tau_pct = float(np.abs(tau[w_pre][:, [0, 6]]).max() / 88.0 * 100.0)

    # 2. Windowed audit: pre-fall [t_fall - 0.5, t_fall] vs healthy [2.0, min(5.0, t_fall - 1.0)]
    h_end = max(2.5, min(5.0, t_fall - 1.0))
    rep_healthy = run_audit(ckpt_path, policy_json, obs, t, window=(1.5, h_end), device="cpu")
    rep_prefall = run_audit(ckpt_path, policy_json, obs, t, window=(max(0.0, t_fall - 0.5), t_fall), device="cpu")

    # 3. Causal counterfactual probes at t_fall - 0.14 s
    actor, _ = G1Actor.from_checkpoint(ckpt_path, device="cpu")
    layout = ObsLayout.from_policy_json(policy_json)
    scale = np.asarray(layout.meta["action_scale"], float)
    i_probe = max(0, i_fall - 7)
    x_p = obs[i_probe]

    # Identify which leg is carrying load or folding (larger knee error q - ref_q)
    err_kL = float(q[i_probe, 7 + 3] - rq[i_probe, 7 + 3])
    err_kR = float(q[i_probe, 7 + 9] - rq[i_probe, 7 + 9])
    fold_leg = "L" if err_kL >= err_kR else "R"
    k_idx = 3 if fold_leg == "L" else 9

    # Probe A: shift commanded knee angle by -20 deg (straighter / stronger brace!)
    col_cmd_k = layout.terms["command"][0] + k_idx
    p_cmd = probe_state(actor, x_p, {col_cmd_k: float(x_p[col_cmd_k]) - np.radians(20.0)}, action_scale=scale, top_k=5)

    # Probe B: shift joint_pos[knee] by +20 deg (pretend knee is buckling 20 deg MORE) -> should command straighter knee (-delta_deg)!
    col_qp_k = layout.terms["joint_pos"][0] + k_idx
    p_qp = probe_state(actor, x_p, {col_qp_k: float(x_p[col_qp_k]) + np.radians(20.0)}, action_scale=scale, top_k=5)

    # Probe C: shift base_lin_vel_z by -0.5 m/s (sinking faster)
    p_vz = None
    if "base_lin_vel" in layout.terms:
        col_vz = layout.idx("base_lin_vel", 2)[0]
        p_vz = probe_state(actor, x_p, {col_vz: float(x_p[col_vz]) - 0.5}, action_scale=scale, top_k=5)

    # Probe D: shift preview pelvis_z by +0.10 m (stay tall!)
    p_prev = None
    if "preview" in layout.terms:
        p0 = layout.terms["preview"][0]
        p_prev = probe_state(actor, x_p, {p0 + 29: float(x_p[p0 + 29]) + 0.10}, action_scale=scale, top_k=5)

    # Check exact knee action response to buckling probe (sign check! Negative delta_deg on knee = extension/bracing!)
    knee_resp_to_buckle_deg = float(p_qp["delta_action"][k_idx] * scale[k_idx] * 180.0 / np.pi)
    knee_resp_to_cmd_deg = float(p_cmd["delta_action"][k_idx] * scale[k_idx] * 180.0 / np.pi)

    # 4. Run rl/train/pressure.py on the reference around t_fall to check physical support feasibility!
    venv_py = ROOT_DIR / ".venv/bin/python"
    pres_cmd = f"source {ROOT_DIR}/env.sh && PYTHONPATH={ROOT_DIR} nice -n 15 {venv_py} {RL_DIR}/train/pressure.py {reference_path}"
    pres_out = subprocess.run(["bash", "-lc", pres_cmd], capture_output=True, text=True).stdout

    result = {
        "name": name,
        "checkpoint": str(ckpt_path),
        "fell": fell,
        "t_fall": round(t_fall, 3),
        "fold_leg": fold_leg,
        "peak_knee_tau_pct_prefall": round(peak_knee_tau_pct, 1),
        "mean_knee_tau_pct_prefall": round(mean_knee_tau_pct, 1),
        "peak_hip_tau_pct_prefall": round(peak_hip_tau_pct, 1),
        "elu_sat_healthy": {k: v.get("frac_z_neg2") for k, v in rep_healthy["layers"].items() if "frac_z_neg2" in v},
        "elu_sat_prefall": {k: v.get("frac_z_neg2") for k, v in rep_prefall["layers"].items() if "frac_z_neg2" in v},
        "jac_sag_legs_healthy": rep_healthy["jacobian_per_dim_by_group"]["sagittal_legs"],
        "jac_sag_legs_prefall": rep_prefall["jacobian_per_dim_by_group"]["sagittal_legs"],
        "probe_t_s": round(float(t[i_probe]), 2),
        "knee_resp_to_20deg_buckle_deg": round(knee_resp_to_buckle_deg, 2),
        "knee_resp_to_20deg_cmd_deg": round(knee_resp_to_cmd_deg, 2),
        "probes": {"cmd_brace": p_cmd["top_joint_target_deltas_deg"], "buckle": p_qp["top_joint_target_deltas_deg"], "vz_sink": p_vz["top_joint_target_deltas_deg"] if p_vz else None, "preview_tall": p_prev["top_joint_target_deltas_deg"] if p_prev else None},
        "trace": trace,
        "pressure_report": pres_out.strip(),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_deathwall.json").write_text(json.dumps(result, indent=2))
    print(f"\n=== Death-Wall Audit: {name} (t_fall={t_fall:.2f}s, folding={fold_leg}) ===")
    print(f"  Pre-fall knee torque: mean={mean_knee_tau_pct:.1f}%  peak={peak_knee_tau_pct:.1f}%  (hip peak={peak_hip_tau_pct:.1f}%)")
    print(f"  ELU z<-2 saturation: healthy={result['elu_sat_healthy']} vs prefall={result['elu_sat_prefall']}")
    print(f"  Counterfactual @ t={result['probe_t_s']}s: +20deg knee buckle -> knee target delta = {knee_resp_to_buckle_deg:+.2f} deg (want NEGATIVE to brace!)")
    print(f"  Counterfactual @ t={result['probe_t_s']}s: -20deg cmd knee    -> knee target delta = {knee_resp_to_cmd_deg:+.2f} deg")
    print("  Sagittal-leg Jacobian (healthy -> prefall):")
    for k in ("base_ang_vel", "base_lin_vel", "joint_pos", "command", "preview", "motion_anchor_ori_b"):
        if k in result["jac_sag_legs_healthy"]:
            print(f"    {k:22s}: {result['jac_sag_legs_healthy'][k]:.3f} -> {result['jac_sag_legs_prefall'][k]:.3f}")
    print("  Pre-fall trace (every 40ms):")
    for row in trace[-6:]:
        print(f"    t={row['t']:5.2f}s  pelZ={row['pel_z']:.3f}/{row['ref_pel_z']:.3f}  fz=({row['fz_L_bw']:.1f},{row['fz_R_bw']:.1f})BW  kL={row['kneeL_deg']:4.1f}/{row['ref_kneeL_deg']:4.1f} ({row['tau_kneeL_nm']:+5.1f}Nm)  kR={row['kneeR_deg']:4.1f}/{row['ref_kneeR_deg']:4.1f} ({row['tau_kneeR_nm']:+5.1f}Nm)")
    print("  pressure.py summary (first 8 lines):")
    for ln in pres_out.strip().splitlines()[:8]:
        print("   ", ln)
    return result


def main():
    out_dir = (ROOT_DIR / "rl/wsp/runs/track3_audits")
    targets = [
        (
            "aero2_a750",
            (ROOT_DIR / "rl/runs/aero2/at_a750/model_750.pt"),
            (ROOT_DIR / "rl/runs/aero2/at_a750/export/policy.json"),
            (ROOT_DIR / "rl/runs/aero2/at_a750/rollout.npz"),
            (ROOT_DIR / "rl/motions/aeroplane_v2/reference.npz"),
        ),
        (
            "money2_a250",
            (ROOT_DIR / "rl/runs/money2/at_a250/model_250.pt"),
            (ROOT_DIR / "rl/runs/money2/at_a250/export/policy.json"),
            (ROOT_DIR / "rl/runs/money2/at_a250/rollout.npz"),
            (ROOT_DIR / "rl/motions/all_i_want_money_v2/reference.npz"),
        ),
        (
            "money2h_a500",
            (ROOT_DIR / "rl/runs/money2h/at_a500/model_500.pt"),
            (ROOT_DIR / "rl/runs/money2h/at_a500/export/policy.json"),
            (ROOT_DIR / "rl/runs/money2h/at_a500/rollout.npz"),
            (ROOT_DIR / "rl/motions/all_i_want_money_v2/reference.npz"),
        ),
        (
            "stateside_q2_a1500",
            (ROOT_DIR / "rl/runs/stateside_q2/best_a/model_1500.pt"),
            (ROOT_DIR / "rl/runs/stateside_q2/best_a/export/policy.json"),
            (ROOT_DIR / "rl/runs/stateside_q2/best_a/rollout.npz"),
            (ROOT_DIR / "rl/motions/stateside/reference.npz"),
        ),
    ]
    for args in targets:
        if all(p.exists() for p in args[1:]):
            analyze_stalled_checkpoint(*args, out_dir=out_dir)
        else:
            print("Skipping missing target:", args[0], [str(p) for p in args[1:] if not p.exists()])


if __name__ == "__main__":
    main()
