"""rl/evaluate/stress.py cases for one of our run folders, without writing in the evaluator's area.
  stress_run.py EXPORT_DIR REFERENCE.npz OUT.json [--only friction delay ...]      (project .venv)"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluate"))
import stress
from common import load, write_json
from score import prepare_reference
a = argparse.ArgumentParser(); a.add_argument("export"); a.add_argument("reference"); a.add_argument("out"); a.add_argument("--only", nargs="+")
a = a.parse_args()
raw = load(a.reference)
stress._worker.update(controller=stress.PolicyRunner(a.export), raw=raw, ref=prepare_reference(raw))
rows = []
for c in stress.cases():
    if a.only and not any(c.name.startswith(o) for o in a.only): continue
    r = stress.trial(c); rows.append(r); s = r["survival"]
    print(f"{r['name']:<22} {'FELL' if s['fell'] else 'ok'} {s['fraction']:4.0%} danced, joint error {r['joint_deg']['whole']:.1f} deg", flush=True)
g = stress.summary(rows)
for k, v in g.items(): print(f"{k:<16} {v['completed']}/{v['tested']}")
write_json(a.out, dict(summary=g, trials=rows))
