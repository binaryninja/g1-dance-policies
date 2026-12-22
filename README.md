# G1 dance policies

Eight neural networks that make a **simulated** Unitree G1 humanoid dance. Each one was trained with reinforcement learning to follow one dance, and balances using only its 29 joint motors.

![A simulated G1 dancing](preview.gif)

**None of this has run on a real robot yet.** Finding out how much of it survives on real hardware is the next step.

## Try it

```bash
./get_robot.sh                       # Unitree's G1 model, from their GitHub
pip install -r requirements.txt      # Python 3.12, no GPU needed
python play.py deck_the_halls --view # watch it live
python play.py all                   # run all eight
python play.py routine_v4 --delay 8 --lag 8   # delays the joint loop too: this one falls
```

`--video out.mp4` saves a video. On a machine without a screen, put `MUJOCO_GL=egl` in front. On macOS, use `mjpython` in place of `python` for `--view`.

## The dances

| Folder | Length | Joint error | Peak floor force | Stress trials passed |
|---|---|---|---|---|
| `routine_v4` (shuffle mix) | 51.9 s | 4.4° | 6.1 × body weight | 42 of 44 |
| `burst_test_v2` (short shuffle mix) | 20.3 s | 3.8° | 7.1 × | 42 of 44 |
| `deck_the_halls` | 20.1 s | 4.5° | 6.3 × | 42 of 44 |
| `jingle_bell_brazil_v2` | 21.4 s | 3.6° | 5.8 × | 42 of 44 |
| `non_mi_innamorero` | 23.2 s | 3.1° | 4.5 × | 42 of 44 |
| `all_i_want_money_v2` | 16.3 s | 4.7° | 5.4 × | 42 of 44 |
| `huss_huss_huss_v4` | 15.1 s | 4.4° | 5.6 × | 42 of 44 |
| `aeroplane_v3` | 19.9 s | 4.2° | 6.4 × | 41 of 44 |

Joint error is the average distance from the reference dance over all 29 joints. `all_i_want_money_v2` misses one of its 15 foot lifts. The stress trials change floor friction, body mass, motor strength, slope and motor delay, and push the robot. They use exact robot state with no sensor noise, so they are **not** odds of success on hardware.

## What stands between this and a real G1

These figures come from one run per case, in simulation, with every other sensor perfect. The speed and position tests also had targets arrive 10 ms late. Treat them as rough limits.

1. **Speed.** The policies read pelvis velocity (`base_lin_vel`), which a real G1 cannot measure directly, so it needs a state estimator or a policy trained without it. With a random error of 0.1 m/s in that reading, seven of the eight dances finish. With 0.2 m/s, five do. With 0.4 m/s, none do.
   They also read position in the room (`motion_anchor_pos_b`), but hardly need it: all eight finish when it jumps by 40 cm, and when it always says the robot is exactly on its mark. They then drift from that mark by up to 32 cm.
2. **Late commands.** On a real robot the joint loop (`kp`, `kd`) should run in the motor drives, so only the network's targets arrive late. Tested that way, with 3 ms of motor lag, all eight dances finish with targets 20 ms late, seven at 25 ms, five at 30 ms and none at 40 ms. We found no published delay figure for the G1.
   The delay trials in the table, and `--delay` in `play.py`, are harsher: they delay the joint loop too. Every dance falls there at 8 ms of delay plus 8 ms of motor lag.
3. **Landings are hard.** Peak forces are 4.5 to 7 times body weight.
4. **29 joints are needed.** The base G1 has 23 and Unitree lists no secondary development for it, so this needs a G1 EDU with the extra waist and wrist joints.

**Do not run these on a robot as they are.** They have no safety layer, and a falling G1 can hurt people and break itself.

## Files

Each folder in `policies/` has:

- `policy.onnx`: 262 inputs, 29 outputs, run at 50 Hz. Input normalization is inside.
- `policy.json`: what each input means, joint order, gains, torque limits and the control law.
- `reference.npz`: the dance as robot joint angles at 50 Hz. The policy needs it as an input.

`sim.py` is the simulated robot, `policy.py` runs a network, `play.py` puts them together.

## Where the dances come from

The motions were estimated from public dance videos with [ExMR](https://huggingface.co/spaces/twehrbein/ExMR) and adapted to the robot. No footage or music is included. Thank you to the dancers:

- Himanshu Pingal, Dance Marine: [Jingle Bell Rock Brazil](https://www.youtube.com/watch?v=g_sPN2hl1LQ), [Huss Huss Huss](https://www.youtube.com/watch?v=xn0ML-wfFBQ), [All I Want x Money](https://www.youtube.com/watch?v=39feC5C6D_0), [Non Mi Innamorero](https://www.youtube.com/watch?v=7P289lOMvKc), [Aeroplane](https://www.youtube.com/watch?v=juR0kgKZgAw)
- Pearse Olufemi: [Deck the Halls](https://www.youtube.com/watch?v=Zz83BP0eqYQ)
- Zanouji: [47 Shuffle Dance Moves](https://www.youtube.com/watch?v=p2JrE6JICKk), the source of both shuffle mixes

They are not affiliated with this project. If one of these is your dance and you want it removed, open an issue.

Trained with [mjlab](https://github.com/mujocolab/mjlab), tested in [MuJoCo](https://mujoco.org). Robot model by [Unitree](https://github.com/unitreerobotics/unitree_mujoco). Not affiliated with Unitree.

## Licence

Code: MIT. Policies and motions: [CC BY-NC 4.0](LICENSE-MODELS), non-commercial use.
