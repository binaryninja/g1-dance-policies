"""One dance, start to finish, in one restartable job.   learn_dance.py DANCE RUN [--init X.pt]
  phase a  learn the dance: foot lift, foot velocity, joints, wrists; almost no landing penalty
  phase b  soft landings (rm-soft4 style, lighter), from the best checkpoint of a
Every checkpoint is exported and danced in the common plant while training goes on (score_checkpoint.py); the
phases end on those scores, because landings keep getting softer by giving up foot lift if left alone.
Everything is in rl/runs/RUN: a/, b/, scores_a.jsonl, scores_b.jsonl, best_a/, best_b/ (export and rollouts)."""
import argparse, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path
R = Path(os.environ.get("DANCE_ROOT", Path(__file__).resolve().parents[2])); T = R / "rl/train"
p = argparse.ArgumentParser(); p.add_argument("dance"); p.add_argument("run"); p.add_argument("--init"); p.add_argument("--envs", type=int, default=4096); p.add_argument("--seconds", type=float, default=15)
p.add_argument("--iters-a", type=int, default=4000); p.add_argument("--min-a", type=int, default=1000); p.add_argument("--iters-b", type=int, default=2500); p.add_argument("--landing-only", action="store_true", help="--init already dances: go straight to phase b"); p.add_argument("--extra-a", default=""); p.add_argument("--extra-b", default="")
o = p.parse_args(); D = R / "rl/runs" / o.run; D.mkdir(parents=True, exist_ok=True); ref = R / f"rl/motions/{o.dance}/reference.npz"; sec = ref.with_name("sections.json")
FLAGS = "--state-estimation --preview --ankle-damping 0.75".split()
COMMON = FLAGS + f"--root-weight 1.0 --friction-lo 0.3 --recentre 1.0 --episode-s {o.seconds} --joint-weight 4 --wrist-weight 1.0 --rest-weight 5 --step-weight 2 --arm-weight 6 --balance-weight 4 --touch-force 1 --num-envs {o.envs}".split()
PHASE = {"a": "--slide-weight 2.0 --impact-weight 0.4 --lift-error-weight 10", "b": "--slide-weight 2.5 --impact-weight 2 --touchdown-weight 6 --flight-weight 0.5 --ringing-weight 0.01 --lift-error-weight 12"}
ok = json.loads((T / "accepted_steps.json").read_text()).get(o.dance)
if ok: COMMON += ["--no-lift"] + [str(x) for t, k in ok["steps"] for x in (t, "LR".index(k))]
PY = sys.executable; SIM = str(R / ".venv/bin/python"); simenv = os.environ | {"PYTHONPATH": str(R)}
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
iters = lambda d: sorted(int(m[1]) for f in d.glob("model_*.pt") if (m := re.fullmatch(r"model_(\d+)\.pt", f.name)))
rows = lambda ph: [r for x in (D / f"scores_{ph}.jsonl").read_text().splitlines() if "arm_cm" in (r := json.loads(x))] if (D / f"scores_{ph}.jsonl").exists() else []
def score(ph, i):
    w = D / f"try_{ph}"; shutil.rmtree(w, ignore_errors=True); w.mkdir(); shutil.copy(D / ph / f"model_{i}.pt", w); shutil.copy(D / ph / "motion.npz", w)
    with open(D / "score.log", "a") as log:
        subprocess.run([PY, T / "export.py", w, *FLAGS], stdout=log, stderr=log, check=True, env=os.environ | {"CUDA_VISIBLE_DEVICES": ""})
        x = subprocess.run([SIM, T / "score_checkpoint.py", w / "export", ref, w, str(i), sec if sec.exists() else "-"], stdout=subprocess.PIPE, stderr=log, check=True, env=simenv, text=True).stdout.strip().splitlines()[-1]
    old = rows(ph)
    with open(D / f"scores_{ph}.jsonl", "a") as f: f.write(x + "\n")
    row = json.loads(x); say(ph, x)
    (D / "attempts").mkdir(exist_ok=True)  # every attempt is kept, falls included: they are used in the videos
    if (w / "rollout.npz").exists(): shutil.copy(w / "rollout.npz", D / "attempts" / f"{ph}_{i:05d}.npz")
    if not old or row["J"] <= min(r["J"] for r in old):
        b = D / f"best_{ph}"; shutil.rmtree(b, ignore_errors=True); w.rename(b)
    return row
def enough(ph, r):
    last = r[-1]["iter"]; best = min(r, key=lambda x: x["J"])
    if ph == "a":
        ok = [x for x in r if x["complete"] and (x["lift"] or 1) >= .9 and (x["worst_part_lift"] or 1) >= .75 and not x["missed"] and not x.get("stumbles")]
        return last >= o.min_a and (len(ok) >= 2 or (best["complete"] and last - best["iter"] >= 1500))
    return last >= 1000 and last - best["iter"] >= 750
def phase(ph, init, cap):
    d = D / ph; d.mkdir(exist_ok=True)
    if (D / f"done_{ph}").exists(): return
    if not (d / "motion.npz").exists():
        subprocess.run([PY, T / "convert.py", ref, d / "motion.npz"], check=True, stdout=subprocess.DEVNULL); subprocess.run([PY, T / "check_reference.py", d / "motion.npz"], stderr=subprocess.DEVNULL)
    cmd = [PY, T / "train.py", d / "motion.npz", d, "--iters", str(cap), *COMMON, *PHASE[ph].split(), *getattr(o, f"extra_{ph}").split()] + (["--init", str(init)] if init else [])
    say("phase", ph, "from", init); log = open(d / "train.log", "a"); t = subprocess.Popen(list(map(str, cmd)), stdout=log, stderr=log, start_new_session=True); bad = 0
    try:
        while True:
            over = t.poll() is not None; seen = {r["iter"] for r in rows(ph)}; new = [i for i in iters(d) if i > 0 and i not in seen]
            if new:
                time.sleep(3)
                try: score(ph, new[0]); bad = 0
                except subprocess.CalledProcessError as e:
                    bad += 1; say("scoring failed", e)
                    if bad >= 3: raise
                if rows(ph) and enough(ph, rows(ph)): say("phase", ph, "is good enough or has stopped improving"); break
            elif over:
                if t.returncode: raise SystemExit(f"training stopped with {t.returncode}; see {d / 'train.log'}")
                break
            else: time.sleep(15)
    finally:
        if t.poll() is None:
            os.killpg(t.pid, signal.SIGTERM)
            try: t.wait(60)
            except subprocess.TimeoutExpired: os.killpg(t.pid, signal.SIGKILL)
    (D / f"done_{ph}").touch()
if o.landing_only:
    phase("b", R / o.init, o.iters_b); say("best of b", min(rows("b"), key=lambda x: x["J"])); (D / "done").touch(); sys.exit()
phase("a", R / o.init if o.init else None, o.iters_a)
a = min(rows("a"), key=lambda x: x["J"]); say("best of a", a)
if not a["complete"]: raise SystemExit("phase a never finished the dance: stalled")
phase("b", D / "best_a" / f"model_{a['iter']}.pt", o.iters_b); say("best of b", min(rows("b"), key=lambda x: x["J"])); (D / "done").touch()
