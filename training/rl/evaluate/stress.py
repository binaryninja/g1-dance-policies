"""Same perturbations, same plant and same scoring for any controller.

    python rl/evaluate/stress.py running_man --controller policy --path EXPORT_DIR
    python rl/evaluate/stress.py running_man --controller lqr --path DIR --name planner_tuned
    python rl/evaluate/stress.py standin --test --controller lqr --path outputs/shuffle_physics

A controller is any object with
    reset(model, data, reference)   nominal model, private state copy, the reference dict
    torque(t, data) -> 29           t in s from the start; data.qpos, qvel and time are current
It is called every 1 ms physics step. It receives copies: it cannot touch the simulation, and
it is never told which perturbation is active. An optional start(reference) -> qpos gives its
standing start pose; otherwise it starts on reference frame 0. Every case starts from rest.
"""

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mujoco as mj
import numpy as np

from common import FIXED, ROOT, Environment, Paths, Plant, load, sha, write_json
from dance.physics.rollout import Drive, bounded
from score import measure, prepare_reference


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    env: Environment = Environment(use_rotor_model=True)
    delay_ms: int = 2  # nominal actuation path of dance/physics/rollout.py Drive
    lag_ms: float = 3.0
    push: tuple = ()  # (direction deg, impulse N s, fraction of the dance)


def cases(mixed=16, seed=361):
    """Values from dance/physics/trials.py where it has them; pushes and 96%/104% mass are new."""
    base = Case("nominal", "nominal")
    env = lambda **k: replace(base.env, **k)
    out = [base, replace(base, name="ideal_motors", family="nominal", delay_ms=0, lag_ms=0.0)]
    out += [replace(base, name=f"friction_{f:.2f}", family="friction", env=env(friction=f))
            for f in (0.25, 0.35, 0.45, 0.6, 1.0)]
    out += [replace(base, name=f"mass_{f:.2f}", family="mass", env=env(mass_factor=f)) for f in (0.96, 1.04)]
    out += [replace(base, name=f"motor_{f:.2f}", family="motor strength", env=env(motor_strength=f))
            for f in (0.9, 0.8, 0.7)]
    out += [replace(base, name=f"delay_{d}ms_lag_{g:.0f}ms", family="delay", delay_ms=d, lag_ms=g)
            for d, g in ((4, 5.0), (6, 6.0), (8, 8.0), (10, 10.0))]
    out += [replace(base, name=f"slope_{s:+.0f}deg", family="slope", env=env(slope=s)) for s in (-2.0, -1.0, 1.0, 2.0)]
    for size in (4.0, 8.0):
        for i, (label, deg) in enumerate((("front", 0), ("left", 90), ("back", 180), ("right", 270))):
            out.append(replace(base, name=f"push_{size:.0f}Ns_to_{label}", family="push",
                               push=(deg, size, (0.25, 0.45, 0.65, 0.85)[i])))
    rng = np.random.default_rng(seed)
    for i in range(mixed):
        out.append(Case(
            f"mixed_{i + 1:02d}", "mixed",
            env(friction=rng.uniform(0.5, 1.0), mass_factor=rng.uniform(0.96, 1.04),
                motor_strength=rng.uniform(0.85, 1.0), slope=rng.uniform(-1, 1)),
            delay_ms=int(rng.integers(2, 5)), lag_ms=rng.uniform(2.0, 5.0)))
    return out


PUSH_SECONDS = 0.1


def simulate(controller, reference, case=Case("nominal", "nominal"), keep_dense=False):
    """One trial. Only motor torque acts, plus the declared push. Returns a contract rollout."""
    r = Plant(case.env)
    m, d = r.model, r.data
    calm = Plant(Environment(use_rotor_model=True))  # what the controller believes
    view = calm.data
    start = np.array(controller.start(reference) if hasattr(controller, "start") else reference["qpos"][0], float)
    clean_start = start.copy()
    if case.env.slope:  # as in dance/physics/rollout.py: rotate the standing pose with the floor
        a = np.deg2rad(case.env.slope)
        start[:3] = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ start[:3]
        mj.mju_mulQuat(start[3:7], np.array([np.cos(a / 2), 0, np.sin(a / 2), 0]), clean_start[3:7])
    r.initialize(start)

    def look():
        view.qpos[:], view.qvel[:], view.time = d.qpos, d.qvel, d.time

    look()
    controller.reset(calm.model, view, reference)
    h = m.opt.timestep
    n = int(round(float(reference["time"][-1]) / h))
    every = int(round(0.02 / h))
    drive = Drive()
    alpha = 1 - np.exp(-h / (case.lag_ms / 1000)) if case.lag_ms else 1.0
    pending = deque([np.zeros(29)] * case.delay_ms)
    motor = np.zeros(29)
    t0, t1 = float(reference["dance_start"]), float(reference["dance_end"])
    hit = (np.inf, np.zeros(3))
    if case.push:
        deg, size, where = case.push
        a = np.deg2rad(deg)
        hit = (t0 + where * (t1 - t0), size / PUSH_SECONDS * np.array([np.cos(a), np.sin(a), 0]))
    body = m.body("torso_link").id
    log = {k: [] for k in ("qpos", "qvel", "tau", "foot_force")}
    full = dict(qpos=[d.qpos.copy()], qvel=[d.qvel.copy()], torque=[]) if keep_dense else None
    fall, local = np.inf, np.empty(6)
    for i in range(n + 1):
        look()
        command = np.asarray(controller.torque(d.time, view), float).reshape(29)
        if not np.isfinite(command).all():
            fall = min(fall, d.time)
            break
        pending.append(command.copy())
        issued = pending.popleft()
        motor = motor + alpha * (bounded(issued, d.qvel[6:], r.limit, drive) - motor)
        u = bounded(motor, d.qvel[6:], r.limit, drive)
        if i % every == 0:
            log["qpos"].append(d.qpos.copy()), log["qvel"].append(d.qvel.copy()), log["tau"].append(u.copy())
        # A push is a horizontal force on the torso centre of mass, in world directions.
        d.xfrc_applied[body, :3] = hit[1] if hit[0] <= d.time < hit[0] + PUSH_SECONDS else 0
        r.step(u)
        if full is not None:
            full["torque"].append(u.copy()), full["qpos"].append(d.qpos.copy()), full["qvel"].append(d.qvel.copy())
        if i % every == 0:
            force = np.zeros(2)
            for j, c in enumerate(d.contact):
                if r.floor in (c.geom1, c.geom2):
                    k = r.foot_map[c.geom2 if c.geom1 == r.floor else c.geom1]
                    if k >= 0:
                        mj.mj_contactForce(m, d, j, local)
                        force[k // 4] += local[0]
            log["foot_force"].append(force)
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
            fall = min(fall, d.time)
            break
        if fall == np.inf and (d.qpos[2] < FIXED["fall_height_m"] or d.xmat[r.base, 8] < 0.5):
            fall = d.time
        if d.time > fall + 0.6:
            break
    out = {k: np.array(v) for k, v in log.items()}
    t = np.arange(len(out["qpos"])) * 0.02
    j = np.clip(np.round(t * 50).astype(int), 0, len(reference["qpos"]) - 1)
    out.update(fps=50.0, time=t, ref_qpos=reference["qpos"][j], dance_start=reference["dance_start"],
               dance_end=reference["dance_end"], beats=reference["beats"], fell=np.isfinite(fall),
               fall_time=fall if np.isfinite(fall) else np.nan)
    if full is not None:
        full = {k: np.array(v) for k, v in full.items()}
        full["time"] = np.arange(len(full["qpos"])) * h
    return out, full


# --- controllers ---------------------------------------------------------------------


class Hold:
    """Joint PD on the reference pose, no balance. A floor every real method should beat."""

    kp = np.r_[[150.0] * 12, [120.0] * 3, [40.0] * 14]

    def __init__(self, path=None):
        pass

    def reset(self, model, data, reference):
        self.q = reference["qpos"][:, 7:]

    def torque(self, t, data):
        k = min(int(t * 50 + 1e-6), len(self.q) - 1)
        return self.kp * (self.q[k] - data.qpos[7:]) - 0.05 * self.kp * data.qvel[6:]


class LQR:
    """dance/physics/control.py on a saved plan.npz + design.npz, at its own 500 Hz.

    Unlike the original rollout it reads the exact state, as every controller here does.
    Its built-in 4 ms feed-forward preview is kept.
    """

    def __init__(self, path):
        path = Path(path)
        self.plan, self.control = load(path / "plan.npz"), load(path / "design.npz")
        self.settle = None

    def prepare(self, reference):
        if self.settle is not None:
            return
        from dance.physics.control import Targets

        # The plan has its own clock. Find the start offset at which it fits the reference best.
        p, q = self.plan, reference["qpos"][:, 7:]
        t = reference["time"]
        best = np.inf
        for s in np.arange(0, max(t[-1] - p["time"][-1], 0) + 1e-9, 0.02):
            x = np.clip(t - s, 0, p["time"][-1])
            mine = np.stack([np.interp(x, p["time"], c) for c in p["qpos"][:, 7:].T], 1)
            e = np.abs(mine - q).mean()
            if e < best:
                best, self.settle = e, float(s)
        self.fit_deg = float(np.degrees(best))
        hold = max(0.5, t[-1] - self.settle - p["time"][-1] + 0.1)
        self.target = Targets(p, self.control, 0.002, hold, self.settle)

    def start(self, reference):
        self.prepare(reference)
        return self.target.q[0]

    def reset(self, model, data, reference):
        self.prepare(reference)
        self.model, self.work, self.last = model, np.empty(70), None

    def torque(self, t, data):
        i = min(int(t / 0.002 + 1e-6), self.target.length)
        if i != self.last:
            z = self.target
            self.u = (z.torque(self.model, data.qpos, data.qvel, i, self.work)
                      + z.feed[min(i + 2, z.length)] - z.feed[i])
            self.last = i
        return self.u


class PolicyRunner:
    """rl/train/policy_runner.py `Policy`, owned by the training agent and used unchanged."""

    def __init__(self, path):
        file = ROOT / "rl/train/policy_runner.py"
        spec = importlib.util.spec_from_file_location("policy_runner", file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.make, self.path, self.policy = module.Policy, Path(path), None

    def reset(self, model, data, reference):
        if self.policy is None:
            self.policy = self.make(self.path, reference, model)
        self.policy.reset()

    def torque(self, t, data):
        return self.policy.torque(data.qpos.copy(), data.qvel.copy())


CONTROLLERS = dict(lqr=LQR, policy=PolicyRunner, hold=Hold)
_worker = {}


def setup(kind, path, move, test):
    raw = load(Paths(move, test).reference)
    _worker.update(controller=CONTROLLERS[kind](path), raw=raw, ref=prepare_reference(raw))


def trial(case):
    z, _ = simulate(_worker["controller"], _worker["raw"], case)
    s, _ = measure(_worker["ref"], z, light=True)
    f = s["fidelity"]
    return dict(
        name=case.name, family=case.family, environment=asdict(case.env), delay_ms=case.delay_ms,
        lag_ms=case.lag_ms, push=case.push, survival=s["survival"], drift=s["drift"],
        joint_deg=f["joint_deg"], limb_direction_deg=f["limb_direction_deg"], keypoint_cm=f["keypoint_cm"],
    )


def summary(results):
    out = {}
    for r in results:
        g = out.setdefault(r["family"], dict(tested=0, completed=0, fractions=[]))
        g["tested"] += 1
        g["completed"] += bool(r["survival"]["completed"] and not r["survival"]["fell"])
        g["fractions"].append(r["survival"]["fraction"])
    return {k: dict(tested=g["tested"], completed=g["completed"], mean_fraction_danced=np.mean(g["fractions"]))
            for k, g in out.items()}


def finish(paths, name, info, grid, results):
    """Write the report. Refuses a set with a missing or repeated trial."""
    want = [c.name for c in grid]
    have = [r["name"] for r in results]
    if sorted(want) != sorted(have):
        raise ValueError(f"Trials missing {sorted(set(want) - set(have))}, unexpected or repeated "
                         f"{sorted(n for n in set(have) if have.count(n) != want.count(n))}")
    by = {r["name"]: r for r in results}
    ordered = [by[n] for n in want]
    out = dict(info, summary=summary(ordered), trials=ordered)
    write_json(paths.out / "stress" / f"{name}.json", out)
    for k, g in out["summary"].items():
        print(f"{k:<16} {g['completed']}/{g['tested']} completed")
    return out


def run(move, kind, path=None, name=None, test=False, workers=1, mixed=16, only=None, nominal_log=False, shard=None):
    paths = Paths(move, test)
    name = name or kind
    path = str((ROOT / path).resolve()) if path else None
    grid = [c for c in cases(mixed) if not only or any(c.name.startswith(o) for o in only)]
    if nominal_log:
        setup(kind, path, move, test)
        z, dense = simulate(_worker["controller"], _worker["raw"], keep_dense=True)
        folder = paths.out / "stress" / f"{name}_nominal"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "rollout.npz", **z)
        np.savez_compressed(folder / "dense.npz", **dense)
        print("nominal log:", folder)
        return
    info = dict(
        move=move, method=name, controller=kind, path=os.path.relpath(path, ROOT) if path else None,
        test_artifact=test, partial=bool(only),
        scope="Simulated sensitivity tests with a fixed controller. Not hardware success probabilities.",
        state="exact simulated state, no sensor noise, for every controller",
        hashes=dict(reference=sha(paths.reference), stress=sha(__file__)),
    )
    mine = grid
    if shard:
        k, n = map(int, shard.split("/"))
        mine = grid[k::n]
    results = []
    with mp.get_context("spawn").Pool(max(1, min(workers, len(mine))), setup, (kind, path, move, test)) as pool:
        for r in pool.imap_unordered(trial, mine):
            results.append(r)
            s = r["survival"]
            word = "ok  " if s["completed"] and not s["fell"] else "FELL" if s["fell"] else "CUT "
            print(f"{len(results):3d}/{len(mine)} {r['name']:<22} {word} {s['fraction']:4.0%} danced, "
                  f"joint error {r['joint_deg']['whole']:.1f} deg", flush=True)
    if shard:
        write_json(paths.out / "stress" / "shards" / f"{name}.{k:03d}.json", dict(info=info, shard=shard, trials=results))
        return
    return finish(paths, name, info, grid, results)


def merge(move, name, folder, test=False, mixed=16, only=None):
    """Join shards. They must come from the same code, reference and settings."""
    parts = [json.loads(p.read_text()) for p in sorted(Path(folder).rglob(f"{name}.[0-9][0-9][0-9].json"))]
    if not parts or any(p["info"] != parts[0]["info"] for p in parts):
        raise ValueError("No shards, or shards from different runs")
    grid = [c for c in cases(mixed) if not only or any(c.name.startswith(o) for o in only)]
    return finish(Paths(move, test), name, parts[0]["info"], grid, [t for p in parts for t in p["trials"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("move")
    p.add_argument("--controller", dest="kind", choices=CONTROLLERS, required=True)
    p.add_argument("--path", help="policy export folder, or folder with plan.npz and design.npz")
    p.add_argument("--name", help="method name, e.g. planner_tuned")
    p.add_argument("--test", action="store_true")
    p.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", 1)))
    p.add_argument("--shard", help="K/N: only every Nth case from K, written to stress/shards for remote.py")
    p.add_argument("--mixed", type=int, default=16)
    p.add_argument("--only", nargs="+", help="case name prefixes, for a quick look; marked partial")
    p.add_argument("--nominal-log", action="store_true", help="only save the nominal run, 50 Hz and 1 kHz")
    run(**vars(p.parse_args()))
