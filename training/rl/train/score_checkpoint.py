"""One checkpoint in the common plant, frozen metrics, one JSON line.   score_checkpoint.py EXPORT REFERENCE OUT_DIR ITER SECTIONS|-
Runs in .venv. J (rank.py) only ranks checkpoints of one dance; the numbers that count are the frozen ones beside it."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "evaluate")]
import policy_runner as P
import score
from common import load
from rank import J
from stumble import measure as stumble
from dance.physics.plant import Environment, Plant
export, reference, out, it, sections = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
raw = load(reference); z, dense = P.rollout(export, dict(np.load(reference, allow_pickle=True)))
(out / "dense").mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "rollout.npz", **z); np.savez_compressed(out / "dense/rollout.npz", **dense)
ref = score.prepare_reference(raw); m, _ = score.measure(ref, load(out / "rollout.npz"), dense=load(out / "dense/rollout.npz"))
r = Plant(Environment(use_rotor_model=True)); T = np.arange(len(z["qpos"])) / 50
def low(q):
    s = []
    for x in q: r.set(x); s.append(r.bottom()[..., 2].min(1).copy())
    return np.array(s)
a, b = low(z["ref_qpos"]), low(z["qpos"]); parts = {}
for t, k in json.loads((here / "accepted_steps.json").read_text()).get(Path(reference).resolve().parent.name, {}).get("steps", []):
    a[int((t - .3) * 50):int((t + .3) * 50), "LR".index(k)] = 0  # agreed limits of the reference: not counted as steps
if sections != "-":
    s = json.load(open(sections)); s = s.get("parts", s)
    for p in s if isinstance(s, list) else []:
        w = (T >= p["start"]) & (T < p["end"])
        if w.sum() < 50: continue
        x, y = np.percentile(a[w], 95, 0), np.percentile(b[w], 95, 0); k = x > .04
        if k.any(): parts[p["name"]] = round(float((y[k] / x[k]).min()), 2)
steps = []  # every reference step over 5 cm: time, foot, reference cm, policy cm (best within 80 ms)
for k in (0, 1):
    for i in find_peaks(a[:, k], height=.05, distance=8)[0]: steps.append((round(float(i) / 50, 2), "LR"[k], round(100 * float(a[i, k]), 1), round(100 * float(b[max(0, i - 4):i + 5, k].max()), 1)))
steps.sort(); got = [q / p for _, _, p, q in steps]
n = [str(x) for x in z["joint_names"]]; W = [i for i, x in enumerate(n) if "wrist" in x]; K = [i for i, x in enumerate(n) if "knee" in x]; A = [i for i, x in enumerate(n) if "ankle_pitch" in x]
f = butter(4, 8, fs=50, output="sos"); w = slice(int(z["dance_start"] * 50), int(z["dance_end"] * 50)); rms = lambda q: float(np.sqrt((sosfiltfilt(f, np.gradient(q[:, 7:], .02, axis=0), axis=0)[w][:, W] ** 2).mean()))
e, c, t = m["expression"], m["contact"], m["timing"]
lag = lambda k: (t.get(k) or {}).get("lag_ms")  # none when it fell before the dance began
done = bool(m["survival"]["completed"]) and not bool(z["fell"])
if e is None:  # fell before there was enough dance to measure: ranked on the time of the fall alone, always behind any measured attempt
    fell = float(z["fall_time"]); print(json.dumps(dict(iter=it, complete=False, fall_s=round(fell, 3), of_s=float(T[-1]), too_early=True, arm_cm=None, J=round(500 + 100 * (1 - fell / float(T[-1])), 3)))); sys.exit()
row = dict(iter=it, complete=done, fall_s=None if done else float(z["fall_time"]), of_s=float(T[-1]), lift=e["foot_lift"], worst_part_lift=min(parts.values()) if parts else None,
           force_bw=float(dense["foot_force"].sum(1).max() / (35.112 * 9.81)), joint_deg=m["fidelity"]["joint_deg"]["whole"], range_legs=e["range_legs"], bounce=e["pelvis_bounce"],
           air=e["airborne_fraction"], ref_air=e["ref_airborne_fraction"], drift_cm=m["drift"]["peak_position_cm"], lag_ms=lag("whole_body"), lag_legs_ms=lag("legs"),
           wrist=rms(z["qpos"]), ref_wrist=rms(z["ref_qpos"]), buzz=m["plausibility"]["buzz_rad_s"], knee_nm=float(abs(dense["torque"][:, K]).max()), ankle_nm=float(abs(dense["torque"][:, A]).max()), parts=parts, worst_step=float(min(got)) if got else None, missed=int(sum(g < .5 for g in got)), steps=len(got), missed_steps=[x for x, g in zip(steps, got) if g < .5])
up = lambda q: np.degrees(np.arccos(np.clip([(r.set(x), r.data.body("torso_link").xmat[8])[1] for x in q], -1, 1)))
P_ = m["plausibility"]; row |= dict(range_arms=e["range_arms"], range_waist=e["range_waist"], lean=float(np.percentile(up(z["qpos"]), 95)), ref_lean=float(np.percentile(up(z["ref_qpos"]), 95)),
    self_contact=P_["self_contact"], self_depth_mm=P_["self_contact_depth_mm"], self_pairs={str(k): int(v) for k, v in P_["self_pairs"].items()})
arm = [i for i, x in enumerate(n) if any(k in x for k in ("shoulder", "elbow", "wrist", "waist"))]
still = abs(np.gradient(z["ref_qpos"][:, 7:], .02, axis=0)).mean(1) < .1; off = np.degrees(abs(z["qpos"] - z["ref_qpos"])[still][:, 7:][:, arm]) if still.any() else np.zeros((1, 1))
row |= dict(rest_arm_deg=float(off.mean()), rest_arm_worst_deg=float(off.mean(0).max()), slip_cm=c["unintended_slide"]["distance_cm"])
# long holds on one leg: share of the hold the policy's foot is really up, and how high the thigh gets
def thigh(q):
    o = []
    for x in q:
        r.set(x); v = [r.data.body(k + "_knee_link").xpos - r.data.body(k + "_hip_pitch_link").xpos for k in ("left", "right")]
        o.append([np.degrees(np.arcsin(np.clip(u[2] / np.linalg.norm(u), -1, 1))) for u in v])
    return np.array(o)
ta, tb, holds = thigh(z["ref_qpos"]), thigh(z["qpos"]), []
for k in (0, 1):
    d = np.diff(np.r_[0, a[:, k] > .02, 0].astype(int))
    for i, j in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if j - i < 40: continue
        g = slice(i + 5, j - 5); holds.append(dict(foot="LR"[k], start=round(i / 50, 2), end=round(j / 50, 2), up=round(float((b[g, k] > .01)[a[g, k] > .05].mean()), 3) if (a[g, k] > .05).any() else 1.0, thigh_ref=round(float(ta[g, k].max()), 1), thigh=round(float(tb[g, k].max()), 1), thigh_err=round(float(abs(ta[g, k] - tb[g, k]).mean()), 1)))
row |= dict(holds=holds, hold_up=min((h["up"] for h in holds), default=None), thigh_short=max((h["thigh_ref"] - h["thigh"] for h in holds), default=None))
def hands(q):  # elbows and hands in the torso frame
    o = []
    for x in q:
        r.set(x); t = r.data.body("torso_link"); M = t.xmat.reshape(3, 3); o.append([M.T @ (r.data.body(f"{s}_{k}_link").xpos - t.xpos) for k in ("elbow", "wrist_yaw") for s in ("left", "right")])
    return np.array(o)
g = 100 * np.linalg.norm(hands(z["qpos"]) - hands(z["ref_qpos"]), axis=-1)[w]; run = np.convolve(g.mean(1), np.ones(25) / 25, "valid")
row |= dict(arm_cm=float(g.mean()), hand_cm=float(g[:, 2:].mean()), arm_worst_cm=float(run.max()), arm_worst_s=round((w.start + int(run.argmax()) + 12) / 50, 2))
row |= stumble(out / "rollout.npz")
row["J"] = J(row); print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}))
