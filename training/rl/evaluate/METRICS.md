# How the methods are judged

Version 1.0. Fixed on 2026-12-21, before any Running Man rollout existed. Simulation only.

The rules apply equally to `policy`, `planner` and `planner_tuned`. All thresholds are in `FIXED` in `common.py` and are copied into every `scores.json`, with hashes of the reference, rollouts and scoring code. A later change needs a new version number, a reason in the log at the end, and a rescore of every method.

There is no overall score and no ranking. A method can win on one row and lose on another.

## Common ground

- **Reference.** Every method is scored against `rl/motions/<move>/reference.npz`, even if it tracked an adapted target of its own. The table notes any such difference above 0.5 deg.
- **Clock.** Only the declared `dance_start` lines up the two files. Nothing is time-warped. A method that dances slower is scored on the original clock.
- **Window.** `dance_start` to `dance_end`, at 50 Hz. Lead-in and exit are not scored, but a fall in the lead-in counts as zero dance.
- **Fall.** Pelvis below 0.46 m, or tilted more than 60 deg, or declared by the file. The earliest one counts.
- **Filter.** Joint speeds use a zero-phase 8 Hz low-pass, applied identically to both sides. Shaking therefore earns no credit for expression. It appears as buzz.

## Falls and short files

- `*` marks a whole-dance value. Each moment after the fall is charged the maximum error: joints 60 deg, limb direction 90 deg, keypoints 50 cm, foot orientation 90 deg. Moments before it are limited to the same maximum. Stopping early can therefore never improve these rows. Missed beats and missed stances score zero.
- `†` marks a value from the surviving part only. It must not be compared with a finished dance.
- `scores.json` keeps both forms. A file that ends early without a declared fall is `truncated` and pays the same price.

## Rows

| Row | Definition |
|---|---|
| Joint error | Mean absolute hinge error in degrees: all 29, legs 12, waist 3, arms 14 |
| Limb direction error | Mean angle between matching upper arms, forearms, thighs and shins, after removing pelvis yaw |
| Body keypoint error | Mean distance of 21 landmarks, relative to the pelvis position and yaw. Lean still counts |
| Foot orientation error | Mean rotation angle between matching feet, after removing pelvis yaw |
| Peak drift | Largest pelvis distance in the room, from a common pose at dance start |
| Joint speed | Mean absolute filtered joint speed divided by the reference's |
| Joint range | Sum of each joint's 5th to 95th percentile range, divided by the reference's |
| Foot lift | 95th percentile of the lowest sole point, mean of both feet, as a ratio. Empty if the reference lifts less than 5 mm |
| Pelvis bounce | 5th to 95th percentile range of pelvis height, as a ratio |
| Airborne share | Both feet below 10 N. For the reference, neither foot in contact |
| Lag | Shift, within 0.4 s, with the best normalized correlation of all joint velocities. Positive is late. Empty below a correlation of 0.3 |
| Velocity match | The same correlation with no shift |
| Beat alignment, motion | Accents are dips in mean body speed. Each beat and each accent scores exp(-d²/2σ²) for its nearest partner, σ = 50 ms. The row is the harmonic mean of both directions |
| Beat alignment, footfalls | The same, for feet landing after at least 60 ms in the air |
| By chance | The same accents against beats shifted evenly through one beat. A score near this level shows no timing skill |
| Offset from the beat | Average footfall position within the beat, and its steadiness from 0 to 1. Below about 0.3 the offset means little |
| Unintended slide | Horizontal travel of the touching sole corners while the foot carries over 35 N, at times the reference foot is not sliding |
| Slide distance there | The same at times the reference slides or pivots, divided by the reference's |
| Foot velocity error there | Difference between the two feet's velocity vectors at those times. This catches sliding the wrong way |
| Peak floor force | Both feet, in body weights. 50 Hz samples miss short impacts. The 1 kHz row needs a dense log |
| Stance agreement | Mean of "planted when it should be" and "lifted when it should be", foot by foot. Standing still scores 0.5 |
| Torque and speed use | Share of the limits in `plant.py`. "At a limit" means 98% or more on any joint |
| Over torque-speed curve | Any motor beyond limit × (1 - speed / maximum speed), including the shared ankle and waist budgets. The planner's drive model enforces this curve. Another method's may not |
| Torque change | RMS change between 50 Hz samples, as a share of the limit |
| Joint buzz | RMS joint speed above 8 Hz |
| Self contact, non-foot floor contact | Recomputed from the logged poses at 50 Hz. Brief touches between samples are missed |

The reference counts as sliding when its touching corners move faster than 10 cm/s. That period is widened by 40 ms each way. A corner touches when it is within 10 mm of the floor. The Running Man slides during nearly all of its contact, so its unintended row is almost empty. Use the two "there" rows for it.

The reference column is not always ideal. If its own beat alignment is no better than chance, being like the reference is the goal, not a high score.

## Was the pelvis held up?

| Check | Needs | What it shows |
|---|---|---|
| Dense replay | `rl/eval/rollouts/<move>/dense/<method>.npz` with `qpos` (N+1, 36), `qvel` (N+1, 35) and applied `torque` (N, 29) at 1 kHz from t = 0 | Replays only the joint torques from the first state. An identical trajectory proves that no other force acted, in this plant and MuJoCo version |
| 20 ms restarts | The normal 50 Hz file | Restarts from every logged state. A constant joint torque is added so the joints land on the log. Any remaining pelvis force is one that joint torques did not explain |
| Weight balance | The normal 50 Hz file | Compares reported floor force with body weight and momentum. It trusts the method's own force values |

**The 50 Hz check is not proof.** It can expose a steady lift. It can miss short, small or alternating help, or help that contact can absorb. On the known clean take it reads 0.1 N. A real 20 N harness reads 5 N, and a real 60 N harness reads 14 N. The flag is at 3 N or 2 Nm, provided the load is steady. If torque changes too much between samples it says `inconclusive`. Without a dense log, the claim of no assistance rests on the method's own code.

The replay tries the plant with and without `use_rotor_model`. If two methods appear to have used different settings, the page and table warn that the comparison is unfair.

## Perturbation trials

`stress.py` runs every controller in the same plant at 1 kHz, from rest, with these fixed cases. Controllers are not told which case is active.

- Friction 0.25, 0.35, 0.45, 0.60, 1.00. Mass 96% and 104%. Motor strength 90%, 80%, 70%.
- Delay and lag 4/5, 6/6, 8/8, 10/10 ms. The nominal path is 2 ms delay and 3 ms lag, as in `dance/physics/rollout.py`. An ideal-motor case is also run.
- Slope ±1 and ±2 deg about the side axis.
- Pushes of 4 and 8 N·s on the torso over 0.1 s, in four directions at 25%, 45%, 65% and 85% of the dance.
- 16 mixed cases with a fixed seed: friction 0.5 to 1.0, mass ±4%, motors 85 to 100%, slope ±1 deg, delay 2 to 4 ms.

The torque-speed curve and shared motor budgets apply to everyone. All controllers read the exact state. This is easier than the older trials, where the LQR used noisy odometry, so do not mix those counts with these. A trial passes only if the whole dance and exit finish without a fall.

## Limits

- One simulator and one contact model. A captured reference is an estimate, not ground truth.
- The method developers can read these definitions. The definitions cannot prevent tuning towards them.
- Repeated dance cycles are not independent trials. One nominal rollout has no error bar. Use the perturbation trials for spread.
- Rollouts at 50 Hz interpolate between samples. Peaks shorter than 20 ms may be missing.

## Change log

- 1.0: first version.

## Addendum, 2026-12-22: scores per part of a routine

No definition or threshold above has changed. If `rl/motions/<move>/sections.json` exists, the same measures are also computed for each section, transition, hold and rest, with the part's start and end in place of the dance's. `table_parts.txt` and `parts` in `scores.json` hold them.

- The time shift between rollout and reference is the one of the whole dance. Drift restarts at each part.
- A frame belongs to one part. Parts after `dance_end` are listed but are not in the whole-dance numbers.
- A part that starts after a fall is "not reached" and gets the maximum error.
- Parts shorter than one second have no lag, match or buzz.
- The root assistance check covers the whole rollout only.
