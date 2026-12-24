"""Warm-start a real-sensor (history=10, no base_lin_vel / motion_anchor_pos_b, +gravity) backflip
checkpoint from an existing finished state-estimation backflip checkpoint.

  - Copies all existing actor weights onto the newest history frame (slot H-1)
  - Sets older history frames (slots 0..H-2) and all gravity columns to 0.0 weight (zero initial effect)
  - Keeps critic_state_dict intact (critic privileged obs are identical!)
  - Clears Adam optimizer state and resets iter to 0
  - Verifies exact observation layout match against flip_env_cfg(..., real=True)

Usage:
    source rl/train/env.sh
    $PY rl/flip/warm_real.py \
        rl/flip/runs/backflip_v4_soft/model_899.pt \
        rl/flip/runs/backflip_v4_soft/export_model_899/policy.json \
        out/real_init.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

FLIP_DIR = Path(__file__).resolve().parent
TRAIN_DIR = FLIP_DIR.parent / "train"
for d in (str(FLIP_DIR), str(TRAIN_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from flip_task import HISTORY, HISTORY_TERMS, flip_env_cfg
from mjlab.envs import ManagerBasedRlEnv


def main():
    a = argparse.ArgumentParser()
    a.add_argument("src_ckpt", type=Path)
    a.add_argument("src_policy_json", type=Path)
    a.add_argument("dst_ckpt", type=Path)
    a.add_argument("--motion", type=Path, default=Path("rl/flip/motion_v3.npz"))
    a = a.parse_args()

    ck = torch.load(a.src_ckpt, map_location="cpu", weights_only=False)
    src_meta = json.loads(a.src_policy_json.read_text())
    src_lay = {t["name"]: (t["start"], t["size"]) for t in src_meta["observation"]}

    # Build target env on CPU to guarantee 100% exact observation term order & sizes!
    cfg = flip_env_cfg(str(a.motion), num_envs=1, play=True, real=True)
    raw = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    om = raw.observation_manager
    target_terms = list(zip(om.active_terms["actor"], [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim["actor"]]))
    raw.close()

    actor = ck["actor_state_dict"]
    hist_set = set(HISTORY_TERMS)
    W_parts, M_parts, V_parts = [], [], []
    hidden0 = actor["mlp.0.weight"].shape[0]

    print("Building warm-started real-sensor actor layout:")
    for name, total_dim in target_terms:
        k = HISTORY if name in hist_set else 1
        unit_dim = total_dim // k
        assert unit_dim * k == total_dim
        if name == "gravity":
            # Gravity sweeps [-1, +1] during a 360-deg backflip; use well-conditioned initial variance!
            w = torch.zeros(hidden0, unit_dim, dtype=actor["mlp.0.weight"].dtype)
            m = torch.tensor([[0.0, 0.0, -0.6]], dtype=actor["obs_normalizer._mean"].dtype)
            v = torch.tensor([[0.25, 0.05, 0.40]], dtype=actor["obs_normalizer._var"].dtype)
        else:
            s, z = src_lay[name]
            assert z == unit_dim, f"Dim mismatch for {name}: src={z}, dst_unit={unit_dim}"
            w = actor["mlp.0.weight"][:, s : s + z].clone()
            m = actor["obs_normalizer._mean"][:, s : s + z].clone()
            v = actor["obs_normalizer._var"][:, s : s + z].clone()
        # mjlab history is oldest-first -> newest frame is slot k-1!
        W_parts += [torch.zeros_like(w)] * (k - 1) + [w]
        M_parts += [m] * k
        V_parts += [v] * k
        print(f"  {name:22s}: unit={unit_dim:3d} x {k:2d} = {total_dim:4d} (copied newest={'yes' if name != 'gravity' else 'zero'})")

    actor["mlp.0.weight"] = torch.cat(W_parts, dim=1)
    actor["obs_normalizer._mean"] = torch.cat(M_parts, dim=1)
    actor["obs_normalizer._var"] = torch.cat(V_parts, dim=1)
    actor["obs_normalizer._std"] = actor["obs_normalizer._var"].sqrt()

    if "optimizer_state_dict" in ck:
        ck["optimizer_state_dict"]["state"] = {}
    ck["iter"] = 0

    a.dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.dst_ckpt)
    print(
        f"Saved warm-started real-sensor checkpoint -> {a.dst_ckpt} "
        f"| mlp.0.weight={tuple(actor['mlp.0.weight'].shape)} "
        f"| mean std_param={float(actor['distribution.std_param'].mean()):.3f}"
    )


if __name__ == "__main__":
    main()
