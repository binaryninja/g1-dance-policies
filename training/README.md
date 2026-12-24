# Training and weight editing

The code behind [Softening a Robot Backflip by Editing Its Neural Network](https://richards.ai/papers/automation-weight-space-programming-humanoid): the 1 kHz simulator that scores every policy, the PPO training code, and the tools that edit a trained network's weights.

The training itself, including the version that uses only a real robot's sensors, is explained in [Training a Robot Backflip for Sim-to-Real with Reinforcement Learning](https://richards.ai/papers/automation-sim2real-backflip-reinforcement-learning).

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

## Real sensors and late commands

The original policy reads its own exact speed and position, which a real robot can't measure directly. The real-sensor policy doesn't. It reads the last 0.2 seconds of its other sensors, and it trained with commands up to 50 ms late.

```bash
python rl/flip/compare_real_flip.py \
  first=rl/flip/runs/backflip_v4_soft/export_model_899 \
  taught=rl/flip/runs/backflip_real_taught/export \
  real_450=rl/flip/runs/backflip_real_c/export_model_450 \
  --seeds 5 --workers 4 --out out/noisy.json
```

| Clean landings | Original | Taught only | Real-sensor |
|---|---|---|---|
| 40 ms late | 0 of 20 | 0 of 20 | **20 of 20** |
| 50 ms late | 0 of 20 | 0 of 20 | **13 of 20** |
| Speed reads zero | 0 of 20 | 20 of 20 | 20 of 20 |
| Tilt off by 4° | **20 of 20** | 15 of 20 | 12 of 20 |
| 18 changed conditions | 14 | 10 | 15 |
| Peak landing, normal flip | 26.1 × body weight | **21.5 ×** | 35.6 × |

The real-sensor policy **lands harder** and falls on a 1° uphill slope. It was chosen using the 18 conditions and noise seeds 0 to 4, so seeds 5 to 19 are the fairer test. Every result is in `rl/flip/results/`, where `real_300` is another checkpoint from the same run. Most tests there have 20 seeds and some have 5.

To train one, first copy the original policy's weights, then let that policy teach the copy:

```bash
source rl/train/env.sh
$PY rl/flip/warm_real.py rl/flip/runs/backflip_v4_soft/model_899.pt \
  rl/flip/runs/backflip_v4_soft/export_model_899/policy.json out/real_init.pt
$PY rl/flip/distill_real.py --teacher rl/flip/runs/backflip_v4_soft/model_899.pt \
  --teacher-json rl/flip/runs/backflip_v4_soft/export_model_899/policy.json \
  --student-init out/real_init.pt --motion rl/flip/motion_v3.npz --out out/taught/model_0.pt
$PY rl/flip/export_flip.py out/taught --motion rl/flip/motion_v3.npz --real --out out/taught/export
```

Teaching takes about a minute on an RTX 5090, and **the result varies a lot from run to run**. We repeated it five times. Only one of the five landed the normal flip, and they passed 2 to 11 of the 18 changed conditions. The taught policy here passed 10. The scores are in `rl/flip/results/teaching_reruns.json`. Teach several and score each one before moving on.

Then run PPO three times, each starting from a checkpoint of the run before:

```bash
COMMON="--real --friction-lo 0.4 --root-weight 0.4 --anchor-pos 0.75"
$PY rl/flip/train_flip.py rl/flip/motion_v3.npz out/real_a $COMMON --iters 1000 --save-interval 250 --seed 42 \
  --init out/taught/model_0.pt --init-std 0.18 --critic-warmup 30 --lr 2.5e-4 \
  --rand 0.75 --max-delay 8 --impact-weight 0.5 --fall-penalty 2
$PY rl/flip/train_flip.py rl/flip/motion_v3.npz out/real_b $COMMON --iters 800 --save-interval 200 --seed 43 \
  --init out/real_a/model_750.pt --init-std 0.16 --critic-warmup 30 --lr 8e-5 --kl 0.006 --entropy-coef 0.0005 \
  --rand 0.85 --max-delay 8 --impact-weight 3 --impact-limit 3.5 --touchdown-weight 3.5 --fall-penalty 12 \
  --self-col-weight -3.5 --self-col-thresh 6 --action-rate -0.04
$PY rl/flip/train_flip.py rl/flip/motion_v3.npz out/real_c $COMMON --iters 600 --save-interval 150 --seed 44 \
  --init out/real_b/model_600.pt --init-std 0.13 --critic-warmup 25 --lr 6e-5 --kl 0.005 --entropy-coef 0.0002 \
  --rand 0.85 --max-delay 10 --impact-weight 5 --impact-limit 2.5 --touchdown-weight 5.5 --fall-penalty 15 \
  --self-col-weight -7 --self-col-thresh 2 --action-rate -0.045
```

`--max-delay` counts 5 ms steps. We rebuilt these commands from the configs saved with each run. The first run was unstable, and its checkpoint at 750 was the best to continue from. We ran this sequence once, so expect yours to differ, and score several checkpoints.

## What is where

| Folder | Contents |
|---|---|
| `dance/` | The simulated G1: model, motor limits, 1 kHz plant |
| `rl/evaluate/` | Dance scoring, 44 stress trials, torque-only replay. `METRICS.md` explains the scores |
| `rl/flip/` | Backflip reference, PPO task, teaching step, training and evaluation |
| `rl/flip/runs/` | The original, taught and real-sensor policies |
| `rl/flip/results/` | Raw scores with late commands, wrong sensor readings and changed conditions |
| `rl/train/` | Dance PPO training |
| `rl/wsp/` | Audit, folding, hand-built circuits, search spaces, optimizers |
| `rl/wsp/runs/` | Backflip checkpoints, search spaces and search histories |
| `rl/wsp/results/` | Raw scores for the backflip, dances, stalled jumps and simulator comparison |

## What is missing

The dances in the post (`stateside_v2`, `jd_habibi`, `swim`, `i_want_you_back_v2`, `which_one_jyt` and others) came from other people's videos. Their motions and policies are not here, so the dance scripts need your own motion, and the dance results can be read but not re-run. The dances in [`../policies`](../policies) are a separate set.

## Licence

Code is MIT ([LICENSE](../LICENSE)). The policies, checkpoints, search spaces and backflip motion are CC BY-NC 4.0 ([LICENSE-MODELS](../LICENSE-MODELS)).
