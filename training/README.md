# Training and weight editing

The code behind [Softening a Robot Backflip by Editing Its Neural Network](https://richards.ai/papers/automation-weight-space-programming-humanoid): the 1 kHz simulator that scores every policy, the PPO training code, and the tools that edit a trained network's weights.

Everything here is simulation. **None of it has run on a real robot.**

## Set up

Needs Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). Scoring and weight search run on a CPU.

```bash
cd training
./setup.sh          # add --gpu to install the PPO training environment too
source env.sh
```

Folding, building a search space and writing checkpoints also need PyTorch: `uv pip install --python .venv/bin/python torch`.

## Check the backflip results

```bash
python rl/flip/eval_flip.py rl/flip/runs/backflip_v4_soft/export_model_899 rl/flip/reference_v3.npz out/original --sweep
python rl/flip/eval_flip.py rl/wsp/runs/track1_wsp_v2_final/export        rl/flip/reference_v3.npz out/edited   --sweep
```

Each takes under a minute and writes `metrics.json` and a contact sheet. The stored results are in `rl/wsp/results/backflip/`.

| Policy | Peak landing | Self-contact | 14 original cases | 4 late-command cases |
|---|---|---|---|---|
| Original PPO policy | 26.06 × body weight | 95 ms | 13 | 1 |
| 300 more PPO iterations | 25.01 × | 95 ms | 12 | 2 |
| Edited v1 | 11.87 × | 0 ms | 14 | **0** |
| Edited v2 | 11.93 × | 0 ms | 14 | **0** |

The edited policies land softer and **fail every late-command case** (20 to 50 ms). The search saw the nominal case and five of the 14 original cases: both slopes, `delay_6_lag_6`, `motors_85%` and `mass_104%`. The other nine were not used in the search.

## Repeat the search

```bash
python rl/wsp/track1_cpu_cmaes.py \
  --spec rl/wsp/runs/track1_backflip_subspace_compact/subspace_spec.npz \
  --policy-json rl/flip/runs/backflip_v4_soft/export_model_899/policy.json \
  --reference rl/flip/reference_v3.npz --out-dir out/search \
  --pop 64 --gens 60 --sigma0 0.18 --workers 16 \
  --cases nominal slope_+1deg slope_-1deg delay_6_lag_6 motors_85% mass_104%
```

These are the settings behind v2, which took 36 minutes on 16 CPU cores. Turn the result into a normal policy with:

```bash
python rl/wsp/track1_subspace.py materialize \
  --folded-dir rl/wsp/runs/gate0_backflip_16_16_8 \
  --policy-json rl/flip/runs/backflip_v4_soft/export_model_899/policy.json \
  --u-npy out/search/best_u.npy --out-dir out/policy --freeze-l0
```

## Train with PPO

```bash
source rl/train/env.sh
$PY rl/flip/train_flip.py rl/flip/motion_v3.npz out/ppo --iters 300 --num-envs 2048 \
  --init rl/flip/runs/backflip_v4_soft/model_899.pt
```

The original policy came from three steps: behaviour cloning (`rl/flip/bc_warmstart_v4.py`), an 1,800-iteration PPO run, then a 900-iteration run with 4,096 environments.

## What is where

| Folder | Contents |
|---|---|
| `dance/` | The simulated G1: model, motor limits, 1 kHz plant |
| `rl/evaluate/` | Dance scoring, 44 stress trials, torque-only replay. `METRICS.md` explains the scores |
| `rl/flip/` | Backflip reference, PPO task, training and evaluation |
| `rl/train/` | Dance PPO training |
| `rl/wsp/` | Audit, folding, hand-built circuits, search spaces, optimizers |
| `rl/wsp/runs/` | Backflip checkpoints, search spaces and search histories |
| `rl/wsp/results/` | Raw scores for the backflip, dances, stalled jumps and simulator comparison |

## What is missing

The dances in the post (`stateside_v2`, `jd_habibi`, `swim`, `i_want_you_back_v2`, `which_one_jyt` and others) came from other people's videos. Their motions and policies are not here, so the dance scripts need your own motion, and the dance results can be read but not re-run. The dances in [`../policies`](../policies) are a separate set.

## Licence

Code is MIT ([LICENSE](../LICENSE)). The policies, checkpoints, search spaces and backflip motion are CC BY-NC 4.0 ([LICENSE-MODELS](../LICENSE-MODELS)).
