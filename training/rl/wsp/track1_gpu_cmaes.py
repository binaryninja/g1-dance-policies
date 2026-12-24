"""Track 1: GPU mjlab Batched Sep-CMA-ES + 200 Hz vs 1 kHz Sim-to-Sim Rank Correlation Test.

Runs P candidates x K randomized/perturbed envs simultaneously on GPU via ManagerBasedRlEnv and
G1WSPSubspace.forward_batched (torch.bmm), then measures the exact Spearman rank correlation
between 200 Hz mjlab landing force / fitness and exact 1 kHz CPU common plant v2 landing force
(explicitly testing Kill Gate B in PROPOSAL.md!).
"""

from __future__ import annotations

import argparse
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
for p in (str(WSP_DIR), str(RL_DIR / "train"), str(RL_DIR / "flip")):
    if p not in sys.path:
        sys.path.insert(0, p)

from cmaes import SepCMAES
from common import G1Actor, export_actor_to_onnx
from flip_task import flip_env_cfg
from mjlab.envs import ManagerBasedRlEnv
from track1_subspace import build_backflip_subspace


@torch.no_grad()
def eval_pop_mjlab(
    env: ManagerBasedRlEnv,
    sub,
    u_pop: torch.Tensor,
    K: int,
    n_steps: int,
) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    """Run all P x K envs from frame 0 through the entire flip in lockstep on GPU."""
    P = u_pop.shape[0]
    B = P * K
    dev = u_pop.device
    mats = sub.unpack_batched(u_pop)

    # Reset all envs deterministically to frame 0 (standing rest)
    cmd = env.command_manager.get_term("motion")
    obs_dict, _ = env.reset()
    all_ids = torch.arange(B, device=dev)
    cmd.time_steps[all_ids] = 0
    # Write reference frame 0 state cleanly so every candidate starts from the exact same initial pose
    pos0 = cmd.body_pos_w[:, 0].clone()
    quat0 = cmd.body_quat_w[:, 0].clone()
    lin0 = torch.zeros_like(cmd.body_lin_vel_w[:, 0])
    ang0 = torch.zeros_like(cmd.body_ang_vel_w[:, 0])
    jpos0 = cmd.joint_pos.clone()
    jvel0 = torch.zeros_like(cmd.joint_vel)
    cmd._write_reference_state_to_sim(all_ids, pos0, quat0, lin0, ang0, jpos0, jvel0)
    env.sim.forward()
    obs_dict = env.observation_manager.compute()

    robot = env.scene["robot"]
    bw = 35.112 * 9.81

    # Track per-env episode metrics across the full clip
    peak_fz_bw = torch.zeros(B, device=dev)
    peak_land_bw = torch.zeros(B, device=dev)
    fast_td_sum = torch.zeros(B, device=dev)
    non_foot_steps = torch.zeros(B, device=dev)
    self_col_steps = torch.zeros(B, device=dev)
    min_rzz = torch.ones(B, device=dev)
    final_z = torch.zeros(B, device=dev)
    final_rzz = torch.zeros(B, device=dev)
    alive = torch.ones(B, dtype=torch.bool, device=dev)

    torso_idx = robot.find_bodies("torso_link")[0][0]
    feet_idx = robot.find_bodies(("left_ankle_roll_link", "right_ankle_roll_link"))[0]

    for step in range(n_steps):
        x = obs_dict["actor"].reshape(P, K, -1)
        a = sub.forward_batched(x, mats).reshape(B, 29)
        obs_dict, _, terminated, truncated, _ = env.step(a)

        # Measure 200 Hz (4-substep history) feet force matching shuffle_task.hard_landing
        ff = env.scene["feet_floor"].data.force_history  # [B, 2, 4, 3]
        fz_step = ff.norm(dim=-1).sum(dim=1).amax(dim=-1) / bw  # [B] peak total foot force across 4 substeps
        peak_fz_bw = torch.maximum(peak_fz_bw, fz_step)
        if step >= 75:  # t >= 1.50s (touchdown window)
            peak_land_bw = torch.maximum(peak_land_bw, fz_step)

        # Pre-impact downward sole speed proxy (exact shuffle_task.fast_touchdown)
        from shuffle_task import fast_touchdown as mj_fast_touchdown
        if 75 <= step <= 95:
            fast_td_sum += mj_fast_touchdown(env, "motion")

        nf_f = env.scene["non_foot_floor"].data.force_history.norm(dim=-1).amax(dim=-1).amax(dim=-1)
        non_foot_steps += (nf_f > 2.0).float()

        sc_f = env.scene["self_collision"].data.found.float().sum(dim=-1) if "self_collision" in env.scene.sensors else torch.zeros(B, device=dev)
        self_col_steps += (sc_f > 0.5).float()

        # Torso vertical alignment R_zz from body_quat_w (WXYZ): 1 - 2*(qx^2 + qy^2)
        qt = robot.data.body_link_quat_w[:, torso_idx]
        rzz = 1.0 - 2.0 * (qt[:, 1] ** 2 + qt[:, 2] ** 2)
        min_rzz = torch.minimum(min_rzz, rzz)
        if step >= n_steps - 25:
            final_z += robot.data.root_link_pos_w[:, 2] / 25.0
            final_rzz += rzz / 25.0

    # Reshape [P, K] and aggregate undiscounted episode fitness
    def rk(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(P, K)

    land_pk = rk(peak_land_bw)
    nf = rk(non_foot_steps)
    sc = rk(self_col_steps)
    mrzz = rk(min_rzz)
    fz_end = rk(final_z)
    frzz = rk(final_rzz)
    ftd = rk(fast_td_sum)

    # Undiscounted fitness (lower is better)
    fit_pk = (
        8.0 * nf
        + 40.0 * torch.clamp(mrzz + 0.85, min=0.0)
        + 40.0 * torch.clamp(0.68 - fz_end, min=0.0)
        + 40.0 * torch.clamp(0.92 - frzz, min=0.0)
        + 1.5 * torch.clamp(land_pk - 5.0, min=0.0)
        + 1.0 * ftd
        + 1.2 * sc
    )
    fit = fit_pk.mean(dim=1) + 0.3 * fit_pk.amax(dim=1) + 0.02 * (u_pop ** 2).mean(dim=1)
    stats = {
        "mj_fit": fit.cpu().numpy(),
        "mj_land_bw": land_pk.mean(dim=1).cpu().numpy(),
        "mj_fast_td": ftd.mean(dim=1).cpu().numpy(),
        "mj_nf": nf.mean(dim=1).cpu().numpy(),
        "mj_sc": sc.mean(dim=1).cpu().numpy(),
    }
    return fit, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folded-dir", type=Path, required=True)
    p.add_argument("--policy-json", type=Path, required=True)
    p.add_argument("--motion", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--spec-npz", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--pop", type=int, default=64)
    p.add_argument("--k-envs", type=int, default=4)
    p.add_argument("--gens", type=int, default=20)
    p.add_argument("--sigma0", type=float, default=0.30)
    p.add_argument("--rand", type=float, default=0.5)
    p.add_argument("--freeze-l0", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    obs_nom = np.load(args.folded_dir / "obs_cache.npz")["obs_nom"]
    sub, meta = build_backflip_subspace(
        args.folded_dir / "folded.pt",
        args.folded_dir / "reclaim_info.json",
        args.policy_json,
        obs_sample=obs_nom,
        device=args.device,
        top_existing_k=16,
        train_l0=not args.freeze_l0,
    )
    print(f"=== Track 1 GPU mjlab Sep-CMA-ES | dim={sub.dim} P={args.pop} K={args.k_envs} gens={args.gens} ===")

    cfg = flip_env_cfg(str(args.motion), num_envs=args.pop * args.k_envs, play=False, state_estimation=True, rand=args.rand, ankle_damping=0.75)
    cfg.terminations = {}  # never auto-reset mid-episode during batched WSP eval!
    cfg.seed = 42
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    n_steps = int(env.command_manager.get_term("motion").motion.time_step_total) - 1

    cma = SepCMAES(sub.dim, pop_size=args.pop, sigma0=args.sigma0, device=args.device, seed=42)
    best_u = torch.zeros(sub.dim, device=args.device)
    best_fit = float("inf")
    history = []
    t0 = time.perf_counter()

    # Save generation-1 random population for exact 200 Hz mjlab vs 1 kHz CPU rank correlation (Kill Gate B!)
    corr_u = None
    corr_mj = None

    for g in range(1, args.gens + 1):
        tg = time.perf_counter()
        u_pop, z_pop = cma.ask(elite=best_u)
        fit, stats = eval_pop_mjlab(env, sub, u_pop, args.k_envs, n_steps)
        if g == 1:
            corr_u = u_pop[:32].detach().cpu().numpy()
            corr_mj = {k: v[:32].tolist() for k, v in stats.items()}
        info = cma.tell(u_pop, z_pop, fit)
        bi = info["best_idx"]
        if info["best_fit"] < best_fit:
            best_fit = info["best_fit"]
            best_u = u_pop[bi].clone()
            np.save(args.out_dir / "best_u.npy", best_u.cpu().numpy())
        dt_g = time.perf_counter() - tg
        print(
            f"GPU Gen {g:2d}/{args.gens} ({dt_g:4.1f}s) | fit={info['best_fit']:6.2f} (best={best_fit:6.2f} med={info['med_fit']:6.1f} sig={info['sigma']:.3f}) | "
            f"mj_land={stats['mj_land_bw'][bi]:5.2f}BW fast_td={stats['mj_fast_td'][bi]:5.2f} nf={stats['mj_nf'][bi]:.2f} sc={stats['mj_sc'][bi]:.1f}",
            flush=True,
        )
        history.append({"gen": g, "best_fit": best_fit, "gen_best": info["best_fit"], "mj_land_bw": float(stats["mj_land_bw"][bi]), "mj_fast_td": float(stats["mj_fast_td"][bi]), "mj_nf": float(stats["mj_nf"][bi]), "mj_sc": float(stats["mj_sc"][bi])})

    env.close()
    (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))
    if corr_u is not None:
        np.save(args.out_dir / "corr_u.npy", corr_u)
        (args.out_dir / "corr_mj.json").write_text(json.dumps(corr_mj, indent=2))

    # Materialize best GPU candidate and evaluate in 1 kHz common plant v2!
    actor_mat = sub.materialize_actor(best_u)
    _, base_ckpt = G1Actor.from_checkpoint(args.folded_dir / "folded.pt", device="cpu")
    ckpt_out = args.out_dir / "wsp_gpu_best.pt"
    torch.save(actor_mat.write_into_checkpoint(base_ckpt), ckpt_out)
    export_actor_to_onnx(actor_mat, args.out_dir / "export", policy_json_src=args.policy_json, checkpoint_name=ckpt_out.name, sample_obs=obs_nom)
    print(f"GPU Sep-CMA-ES done in {time.perf_counter()-t0:.1f}s! Evaluating rank correlation + 1 kHz sweep...")

    # Compute exact 200 Hz mjlab vs 1 kHz CPU Spearman rank correlation on the 32 gen-1 candidates
    venv_py = ROOT_DIR / ".venv/bin/python"
    corr_script = f"""
import json, sys, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "{WSP_DIR}")
import track1_cpu_cmaes as tc
tc._init_worker("{args.spec_npz}", "{args.policy_json}", "{args.reference}")
spec = tc._W_CACHE["spec"]
U = np.load("{args.out_dir}/corr_u.npy")
mj = json.loads(open("{args.out_dir}/corr_mj.json").read())
cpu_bw, cpu_ma20, cpu_sc, cpu_ok = [], [], [], []
for i in range(len(U)):
    m = tc._rollout_fast_1khz(tc.NumpyWSPActor(spec, U[i]), "nominal", extra_hold_s=0.0)
    cpu_bw.append(m["peak_land_bw"]); cpu_ma20.append(m["ma20_bw"]); cpu_sc.append(m["sc_ms"]); cpu_ok.append(m["actual_flip"])
cpu_bw = np.array(cpu_bw); cpu_ma20 = np.array(cpu_ma20); cpu_sc = np.array(cpu_sc); cpu_ok = np.array(cpu_ok)
ok_m = cpu_ok > 0.5
res = dict(
    n_total=len(U), n_actual_flip=int(ok_m.sum()),
    rho_land_bw_all=float(spearmanr(mj["mj_land_bw"], cpu_bw).statistic),
    rho_land_bw_ok=float(spearmanr(np.array(mj["mj_land_bw"])[ok_m], cpu_bw[ok_m]).statistic) if ok_m.sum() >= 5 else None,
    rho_fast_td_vs_bw_ok=float(spearmanr(np.array(mj["mj_fast_td"])[ok_m], cpu_bw[ok_m]).statistic) if ok_m.sum() >= 5 else None,
    rho_fast_td_vs_ma20_ok=float(spearmanr(np.array(mj["mj_fast_td"])[ok_m], cpu_ma20[ok_m]).statistic) if ok_m.sum() >= 5 else None,
    rho_land_bw_vs_ma20_ok=float(spearmanr(np.array(mj["mj_land_bw"])[ok_m], cpu_ma20[ok_m]).statistic) if ok_m.sum() >= 5 else None,
    rho_sc_ok=float(spearmanr(np.array(mj["mj_sc"])[ok_m], cpu_sc[ok_m]).statistic) if ok_m.sum() >= 5 else None,
)
print("SIM2SIM_CORR:", json.dumps(res, indent=2))
open("{args.out_dir}/sim2sim_corr.json", "w").write(json.dumps(res, indent=2))
"""
    res = subprocess.run(["bash", "-lc", f"source {ROOT_DIR}/env.sh && nice -n 15 {venv_py} - << 'EOF'\n{corr_script}\nEOF"], capture_output=True, text=True, check=True)
    print(res.stdout)


if __name__ == "__main__":
    main()
