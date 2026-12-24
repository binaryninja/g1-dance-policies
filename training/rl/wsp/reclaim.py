"""Sequential Ridge-Folded Hidden-Register Reclamation for ELU G1-29 Policies.

Reclaims (R0, R2, R4) isolated hidden registers from an rsl_rl MLPModel with near-zero behavioral drift:
  1. Collects N=2,000-5,000 diverse observations spanning nominal + domain-randomized mjlab rollouts
     (with nominal frames replicated/upweighted to anchor exact nominal behavior).
  2. Ranks neurons per hidden layer by either:
       - 'impact': exact ELU downstream Jacobian impact
       - 'ridge_loo': ridge-folded leave-one-out downstream output error (measures true redundancy!)
  3. Sequentially from layer 0 -> 2 -> 4:
       - Recomputes activations using already-folded upstream weights.
       - Solves ridge regression H[:, drop] ~= H[:, keep] @ B + c (auto-selecting lambda on val split).
       - Absorbs B, c into W_{l+1}[:, keep] and b_{l+1}.
       - Zeroes W_l[drop], b_l[drop], W_{l+1}[:, drop] for strict zero-cross-talk isolation.
  4. Saves the folded standard rsl_rl checkpoint + fast ONNX export + reclamation metadata,
     and optionally runs the exact 1 kHz CPU common plant v2 gate!
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

WSP_DIR = Path(__file__).resolve().parent
RL_DIR = WSP_DIR.parent
ROOT_DIR = RL_DIR.parent
for p in (str(WSP_DIR), str(RL_DIR / "train"), str(RL_DIR / "flip")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import G1Actor, compute_elu_neuron_impacts, export_actor_to_onnx


@torch.no_grad()
def collect_dr_observations(
    ckpt_path: Path,
    motion_path: Path,
    task: str,
    policy_json: Path,
    *,
    num_envs: int = 64,
    n_target: int = 4000,
    rand: float = 0.5,
    ankle_damping: float | None = None,
    device: str = "cuda:0",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect (nominal_obs [T_nom, D], dr_obs [N_dr, D]) using mjlab ManagerBasedRlEnv.

    Nominal obs are collected deterministically from play=True env (one full clip).
    DR obs are collected across num_envs randomized environments with deterministic policy.
    """
    from mjlab.envs import ManagerBasedRlEnv

    meta = json.loads(policy_json.read_text())
    state_est = bool(meta.get("state_estimation", False))
    has_preview = any(t["name"] == "preview" for t in meta["observation"])

    actor, _ = G1Actor.from_checkpoint(ckpt_path, device=device)
    actor.eval()

    def make_cfg(play: bool, n_e: int, r: float):
        if task == "flip":
            from flip_task import flip_env_cfg
            ad = 0.75 if ankle_damping is None else ankle_damping
            cfg = flip_env_cfg(str(motion_path), num_envs=n_e, play=play, state_estimation=state_est, rand=r, ankle_damping=ad)
            if play:
                cfg.terminations = {}
            return cfg
        else:
            from shuffle_task import DAMPING, env_cfg
            ad = DAMPING if ankle_damping is None else ankle_damping
            cfg = env_cfg(
                str(motion_path), num_envs=n_e, play=play, state_estimation=state_est,
                plant_robot=True, rand=r, preview=has_preview, ankle_damping=ad,
            )
            if play:
                cfg.terminations = {}
            return cfg

    # 1. Nominal rollout (1 env, play=True)
    cfg_nom = make_cfg(play=True, n_e=1, r=0.0)
    cfg_nom.seed = seed
    env_nom = ManagerBasedRlEnv(cfg=cfg_nom, device=device)
    obs_dict, _ = env_nom.reset()
    n_frames = int(env_nom.command_manager.get_term("motion").motion.time_step_total) - 1
    nom_list = []
    for _ in range(n_frames):
        x = obs_dict["actor"]
        nom_list.append(x[0].detach().cpu().numpy().copy())
        a = actor(x)
        obs_dict, _, _, _, _ = env_nom.step(a)
    env_nom.close()
    obs_nom = np.asarray(nom_list, dtype=np.float32)

    # 2. Domain-randomized rollout (num_envs envs, play=False)
    cfg_dr = make_cfg(play=False, n_e=num_envs, r=rand)
    cfg_dr.seed = seed + 1
    env_dr = ManagerBasedRlEnv(cfg=cfg_dr, device=device)
    obs_dict, _ = env_dr.reset()
    steps_needed = max(20, int(np.ceil(n_target / num_envs)))
    dr_chunks = []
    # Warm up 1 step so obs["actions"] isn't only zeros
    for _ in range(steps_needed):
        x = obs_dict["actor"]
        dr_chunks.append(x.detach().cpu().numpy().copy())
        a = actor(x)
        obs_dict, _, _, _, _ = env_dr.step(a)
    env_dr.close()
    obs_dr = np.concatenate(dr_chunks, axis=0)[:n_target].astype(np.float32)
    return obs_nom, obs_dr


def _solve_ridge_fold(
    H_keep_tr: torch.Tensor,
    H_drop_tr: torch.Tensor,
    H_keep_va: torch.Tensor,
    H_drop_va: torch.Tensor,
    W_next_drop: torch.Tensor,
    lambdas: tuple[float, ...] = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0),
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Solve directly in downstream pre-activation space:
      H_keep @ A + 1 d^T ~= H_drop @ W_next_drop^T
    where A has shape [n_keep, H_next] and d has shape [H_next].

    Avoids wasting ridge capacity reconstructing components of H_drop in the nullspace of W_next_drop!
    Returns (dW_keep [H_next, n_keep], db_next [H_next], best_lambda, best_downstream_rmse).
    """
    N, K = H_keep_tr.shape
    X_tr = H_keep_tr.double()
    X_va = H_keep_va.double()
    Wd = W_next_drop.double()  # [H_next, n_drop]
    Y_tr = H_drop_tr.double() @ Wd.T  # [N, H_next]
    Y_va = H_drop_va.double() @ Wd.T  # [N_va, H_next]

    x_mean = X_tr.mean(dim=0, keepdim=True)
    y_mean = Y_tr.mean(dim=0, keepdim=True)
    Xc = X_tr - x_mean
    Yc = Y_tr - y_mean
    XtX = (Xc.T @ Xc) / N
    XtY = (Xc.T @ Yc) / N
    eye = torch.eye(K, dtype=torch.float64, device=X_tr.device)

    best_err = float("inf")
    best_A = None
    best_d = None
    best_lam = lambdas[0]
    for lam in lambdas:
        A = torch.linalg.solve(XtX + lam * eye, XtY)  # [K, H_next]
        d = (y_mean - x_mean @ A).squeeze(0)          # [H_next]
        resid_va = Y_va - (X_va @ A + d.unsqueeze(0))
        rmse = float(torch.sqrt((resid_va ** 2).mean()).item())
        if rmse < best_err:
            best_err = rmse
            best_A = A
            best_d = d
            best_lam = lam

    assert best_A is not None and best_d is not None
    return best_A.T.float(), best_d.float(), float(best_lam), float(best_err)


def _rank_neurons_ridge_loo(
    H: torch.Tensor,
    W_next: torch.Tensor,
    jac_unit_impact: torch.Tensor | None = None,
    lam: float = 1e-2,
) -> torch.Tensor:
    """Estimate each neuron's irreducible downstream error if folded into all other neurons in the layer.

    Combines exact LOO ridge residual std (sqrt(1/P_jj - lam)) with downstream action Jacobian norm
    (or ||W_next[:, j]||_2 if jac_unit_impact is None).
    """
    Hc = (H - H.mean(dim=0, keepdim=True)).double()
    N, K = Hc.shape
    S = (Hc.T @ Hc) / N + lam * torch.eye(K, dtype=torch.float64, device=Hc.device)
    P_diag = torch.linalg.inv(S).diagonal()
    loo_var = torch.clamp(1.0 / torch.clamp(P_diag, min=1e-12) - lam, min=0.0)
    down_norm = jac_unit_impact.double() if jac_unit_impact is not None else W_next.double().norm(dim=0)
    score = torch.sqrt(loo_var) * down_norm
    return score.float()


@torch.no_grad()
def reclaim_registers(
    actor: G1Actor,
    obs_train: torch.Tensor,
    obs_val: torch.Tensor,
    counts: tuple[int, ...],
    *,
    method: str = "ridge_loo",
    lambdas: tuple[float, ...] = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0),
    obs_nom: torch.Tensor | None = None,
) -> tuple[G1Actor, dict[str, Any]]:
    """Sequentially reclaim hidden registers across all hidden layers of G1Actor via ridge folding.

    Returns (folded_actor, info_dict).
    """
    folded = copy.deepcopy(actor).eval()
    device = next(folded.parameters()).device
    X_tr = obs_train.to(device).float()
    X_va = obs_val.to(device).float()
    X_nom = obs_nom.to(device).float() if obs_nom is not None else X_va

    # Baseline actions before reclamation
    a_tr_0 = actor(X_tr)
    a_va_0 = actor(X_va)
    a_nom_0 = actor(X_nom)

    lin_idx = folded.linear_indices  # e.g. [0, 2, 4, 6]
    n_hidden = len(lin_idx) - 1
    assert len(counts) == n_hidden, f"Expected {n_hidden} counts, got {counts}"

    impacts = compute_elu_neuron_impacts(actor, X_tr, max_samples=2048)

    reclaimed: dict[str, list[int]] = {}
    layer_reports: dict[str, Any] = {}

    for li in range(n_hidden):
        r_count = int(counts[li])
        cur_idx = lin_idx[li]
        nxt_idx = lin_idx[li + 1]
        lname = f"mlp.{cur_idx}"

        if r_count == 0:
            reclaimed[lname] = []
            layer_reports[lname] = {"reclaimed": [], "lambda": None, "downstream_val_rmse": 0.0}
            continue

        # Recompute current layer activations using ALREADY-FOLDED upstream layers!
        _, _, hs_tr = folded.forward_with_internals(X_tr)
        _, _, hs_va = folded.forward_with_internals(X_va)
        H_tr = hs_tr[li]
        H_va = hs_va[li]
        W_cur = folded.linear(cur_idx).weight
        b_cur = folded.linear(cur_idx).bias
        W_nxt = folded.linear(nxt_idx).weight
        b_nxt = folded.linear(nxt_idx).bias
        width = H_tr.shape[1]

        if method == "impact":
            scores = impacts[lname].to(device)
        elif method == "ridge_loo":
            # Divide total impact (which multiplied by std(h)) by std(h) -> per-unit action sensitivity!
            h_std = torch.clamp(H_tr.std(dim=0), min=1e-6)
            jac_unit = impacts[lname].to(device) / h_std
            scores = _rank_neurons_ridge_loo(H_tr, W_nxt, jac_unit_impact=jac_unit, lam=1e-2)
        else:
            raise ValueError(f"Unknown selection method: {method}")

        order = torch.argsort(scores, descending=False)
        drop_idx = sorted(order[:r_count].tolist())
        drop_set = set(drop_idx)
        keep_idx = [i for i in range(width) if i not in drop_set]

        drop_t = torch.tensor(drop_idx, dtype=torch.long, device=device)
        keep_t = torch.tensor(keep_idx, dtype=torch.long, device=device)

        # Solve direct downstream-space ridge regression
        dW_keep, db_next, best_lam, down_rmse = _solve_ridge_fold(
            H_tr[:, keep_t], H_tr[:, drop_t],
            H_va[:, keep_t], H_va[:, drop_t],
            W_nxt[:, drop_t],
            lambdas=lambdas,
        )

        # Absorb into downstream layer BEFORE zeroing!
        W_nxt[:, keep_t] += dW_keep
        b_nxt += db_next

        # Clean zero-cross-talk decoupling
        W_cur[drop_t, :] = 0.0
        b_cur[drop_t] = 0.0
        W_nxt[:, drop_t] = 0.0

        reclaimed[lname] = drop_idx
        layer_reports[lname] = {
            "count": r_count,
            "reclaimed": drop_idx,
            "lambda": best_lam,
            "downstream_val_rmse": round(down_rmse, 6),
        }

    # Final open-loop action parity check
    a_tr_1 = folded(X_tr)
    a_va_1 = folded(X_va)
    a_nom_1 = folded(X_nom)

    info = {
        "method": method,
        "counts": list(counts),
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_va)),
        "n_nom": int(len(X_nom)),
        "reclaimed": reclaimed,
        "layers": layer_reports,
        "action_mae_train": round(float((a_tr_1 - a_tr_0).abs().mean().item()), 6),
        "action_mae_val": round(float((a_va_1 - a_va_0).abs().mean().item()), 6),
        "action_mae_nom": round(float((a_nom_1 - a_nom_0).abs().mean().item()), 6),
        "action_max_nom": round(float((a_nom_1 - a_nom_0).abs().max().item()), 6),
    }
    return folded, info


def run_1khz_gate(
    export_dir: Path,
    reference_path: Path,
    out_dir: Path,
    task: str,
    sweep: bool = False,
) -> dict[str, Any]:
    """Invoke exact 1 kHz CPU common plant v2 evaluation in project .venv."""
    venv_py = ROOT_DIR / ".venv/bin/python"
    env_cmd = f"source {ROOT_DIR}/env.sh && PYTHONPATH={ROOT_DIR} nice -n 15 {venv_py}"
    if task == "flip":
        flag = " --sweep" if sweep else ""
        cmd = f"{env_cmd} {RL_DIR}/flip/eval_flip.py {export_dir} {reference_path} {out_dir}{flag}"
        res = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=True)
        metrics = json.loads((out_dir / "metrics.json").read_text())
        return {"stdout_tail": res.stdout[-1200:], "metrics": metrics}
    else:
        cmd = f"{env_cmd} {RL_DIR}/train/score_checkpoint.py {export_dir} {reference_path} {out_dir} 0 -"
        res = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=True)
        last_line = [ln for ln in res.stdout.strip().splitlines() if ln.startswith("{")][-1]
        return {"stdout_tail": res.stdout[-1200:], "metrics": json.loads(last_line)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("policy_json", type=Path)
    p.add_argument("--motion", type=Path, required=True, help="mjlab motion.npz for DR observation collection")
    p.add_argument("--reference", type=Path, default=None, help="reference.npz for 1 kHz common plant v2 gate")
    p.add_argument("--task", choices=["dance", "flip"], required=True)
    p.add_argument("--counts", type=int, nargs="+", default=[16, 16, 8])
    p.add_argument("--method", choices=["ridge_loo", "impact"], default="ridge_loo")
    p.add_argument("--n-dr", type=int, default=4000)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--rand", type=float, default=0.5)
    p.add_argument("--nom-weight", type=int, default=4, help="copies of nominal rollout mixed into training frames")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gate", action="store_true", help="run 1 kHz common plant v2 verification gate")
    p.add_argument("--sweep", action="store_true", help="include full sweep in flip gate")
    args = p.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    obs_cache = args.out_dir / "obs_cache.npz"
    if obs_cache.exists():
        z = np.load(obs_cache)
        obs_nom, obs_dr = z["obs_nom"], z["obs_dr"]
        print(f"Loaded cached obs: nom={obs_nom.shape}, dr={obs_dr.shape}")
    else:
        obs_nom, obs_dr = collect_dr_observations(
            args.checkpoint, args.motion, args.task, args.policy_json,
            num_envs=args.num_envs, n_target=args.n_dr, rand=args.rand, device=args.device,
        )
        np.savez_compressed(obs_cache, obs_nom=obs_nom, obs_dr=obs_dr)
        print(f"Collected obs in {time.perf_counter()-t0:.1f}s: nom={obs_nom.shape}, dr={obs_dr.shape}")

    # Deterministic 80/20 split of DR + nominal frames
    rng = np.random.default_rng(0)
    perm_dr = rng.permutation(len(obs_dr))
    n_tr_dr = int(0.8 * len(obs_dr))
    dr_tr, dr_va = obs_dr[perm_dr[:n_tr_dr]], obs_dr[perm_dr[n_tr_dr:]]

    # Even/odd split on nominal so validation also sees unseen nominal states
    nom_tr = np.repeat(obs_nom[0::2], args.nom_weight, axis=0)
    nom_va = obs_nom[1::2]

    X_tr = torch.from_numpy(np.concatenate([dr_tr, nom_tr], axis=0))
    X_va = torch.from_numpy(np.concatenate([dr_va, nom_va], axis=0))
    X_nom = torch.from_numpy(obs_nom)

    actor, ckpt = G1Actor.from_checkpoint(args.checkpoint, device="cpu")
    folded, info = reclaim_registers(actor, X_tr, X_va, tuple(args.counts), method=args.method, obs_nom=X_nom)

    # Save folded checkpoint + ONNX export
    folded_ckpt = folded.write_into_checkpoint(ckpt)
    ckpt_out = args.out_dir / "folded.pt"
    torch.save(folded_ckpt, ckpt_out)
    export_dir = args.out_dir / "export"
    onnx_diff = export_actor_to_onnx(
        folded, export_dir, policy_json_src=args.policy_json, checkpoint_name=ckpt_out.name, sample_obs=obs_nom[:32]
    )
    info["onnx_max_diff"] = onnx_diff
    info["folded_ckpt"] = str(ckpt_out)
    info["export_dir"] = str(export_dir)
    print(
        f"Reclaimed {tuple(args.counts)} ({args.method}): "
        f"MAE train={info['action_mae_train']:.5f} val={info['action_mae_val']:.5f} "
        f"nom={info['action_mae_nom']:.5f} max_nom={info['action_max_nom']:.5f} onnx_diff={onnx_diff:.2e}"
    )

    if args.gate:
        assert args.reference is not None, "--reference is required for --gate"
        print("Running 1 kHz common plant v2 gate...")
        gate_res = run_1khz_gate(export_dir, args.reference, args.out_dir / "eval_1khz", args.task, sweep=args.sweep)
        info["gate_1khz"] = gate_res["metrics"]
        print(gate_res["stdout_tail"])

    (args.out_dir / "reclaim_info.json").write_text(json.dumps(info, indent=2))
    print(f"Saved reclaim artifacts -> {args.out_dir} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
