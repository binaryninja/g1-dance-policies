"""Score every rollout of one move against its reference. Definitions: METRICS.md.

    python rl/evaluate/score.py running_man
    python rl/evaluate/score.py standin --test      # under rl/eval/_test only

A move with rl/motions/<move>/sections.json is also scored part by part, whole dance unchanged.
"""

import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np
from scipy.signal import find_peaks

from common import (
    FIXED, GROUPS, LIMBS, ROOT, URDF_SPEED, VERSION, Paths, clean, envelope_use, frames_in_heading,
    heading, in_heading, interp, kinematics, load, lowpass, plant, resample_pose, rigid, rot2, sha,
    tilt, write_json,
)
import replay

HZ = FIXED["grid_hz"]


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return edges.reshape(-1, 2)


def angle(a, b):
    c = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def prepare_reference(raw):
    """Everything that depends only on the reference, on its own 50 Hz clock."""
    t0 = float(raw["time"][0])
    n = int(round((raw["time"][-1] - t0) * HZ)) + 1
    t = t0 + np.arange(n) / HZ
    q = resample_pose(raw["time"], raw["qpos"], t)
    near = np.clip(np.searchsorted(raw["time"], t - 0.5 / HZ), 0, len(raw["time"]) - 1)
    ref = dict(
        t=t, q=q, contact=np.asarray(raw["contact"], bool)[near], start=float(raw["dance_start"]),
        end=float(raw["dance_end"]), beats=np.atleast_1d(raw.get("beats", np.empty(0))).astype(float),
    )
    ref["window"] = (t >= ref["start"] - 1e-9) & (t <= ref["end"] + 1e-9)
    if ref["window"].sum() < 50:
        raise ValueError("Dance window shorter than one second")
    ref["kin"] = kinematics(q)
    ref["dq"] = np.gradient(lowpass(q[:, 7:], FIXED["lowpass_hz"], HZ), 1 / HZ, axis=0)
    ref["slip"] = sole_speed(ref["kin"]["soles"], ref["contact"], FIXED["ref_touch_m"])
    slide = np.nan_to_num(ref["slip"]) > FIXED["intent_speed_m_s"]
    k = FIXED["intent_margin_frames"]
    ref["intent"] = np.stack(
        [np.convolve(s, np.ones(2 * k + 1), "same") > 0 for s in slide.T], axis=1
    )
    ref["motion"] = body_speed(ref["kin"]["points"])
    w = ref["motion"][ref["window"]]
    ref["prominence"] = FIXED["accent_prominence"] * float(np.ptp(np.percentile(w, [5, 95])))
    return ref


def body_speed(points):
    p = lowpass(points.reshape(len(points), -1), FIXED["lowpass_hz"], HZ)
    v = np.gradient(p, 1 / HZ, axis=0).reshape(points.shape)
    return np.linalg.norm(v, axis=-1).mean(1)


def sole_speed(soles, on, touch):
    """Horizontal speed of the sole corners that stay on the floor over each 20 ms.

    Averaging only touching corners lets a foot roll, tip or pivot on its toe
    without being charged for the parts in the air. NaN where the foot is not loaded.
    """
    down = soles[..., 2] < np.maximum(touch, soles[..., 2].min(-1, keepdims=True) + 1e-9)
    both = down[1:] & down[:-1]
    step = np.linalg.norm(np.diff(soles[..., :2], axis=0), axis=-1)
    count = both.sum(-1)
    v = np.where(count > 0, (step * both).sum(-1) / np.maximum(count, 1), np.nan) * HZ
    v[~(on[1:] & on[:-1])] = np.nan
    return np.vstack([np.full((1, 2), np.nan), v])


def sole_velocity(soles, q, on, touch):
    """Mean horizontal velocity of the same touching corners, in the pelvis heading frame."""
    down = soles[..., 2] < np.maximum(touch, soles[..., 2].min(-1, keepdims=True) + 1e-9)
    both = (down[1:] & down[:-1])[..., None]
    v = (np.diff(soles[..., :2], axis=0) * both).sum(2) / np.maximum(both.sum(2), 1) * HZ
    v = np.einsum("tji,tfj->tfi", rot2(heading(q))[1:], v)
    v[~(on[1:] & on[:-1]) | ~both.any(2)[..., 0]] = np.nan
    return np.concatenate([np.full((1, 2, 2), np.nan), v])


def align(raw, ref):
    """Put a rollout on the reference clock using its declared dance_start only."""
    shift = float(raw["dance_start"]) - ref.get("clock", ref["start"])
    t = ref["t"] + shift
    rt = raw["time"]
    finite = np.isfinite(raw["qpos"]).all(1) & np.isfinite(raw["qvel"]).all(1)
    detected = (raw["qpos"][:, 2] < FIXED["fall_height_m"]) | (
        tilt(raw["qpos"]) > FIXED["fall_tilt_deg"]) | ~finite
    own = float(rt[np.argmax(detected)]) if detected.any() else np.inf
    declared = float(raw["fall_time"]) if bool(raw["fell"]) else np.inf
    if bool(raw["fell"]) and not np.isfinite(declared):
        declared = float(rt[-1])
    fall = min(own, declared)
    good = max(1, int(np.argmax(~finite))) if (~finite).any() else len(rt)
    q = resample_pose(rt[:good], raw["qpos"][:good], t)
    valid = (t >= rt[0] - 1e-6) & (t <= rt[good - 1] + 1e-6)
    alive = valid & (t < fall)
    return dict(
        t=t, q=q, alive=alive, fall=fall - shift, own_fall=own - shift, declared_fall=declared - shift,
        tau=interp(rt[:good], np.asarray(raw["tau"])[:good], t),
        v=interp(rt[:good], raw["qvel"][:good], t),
        force=interp(rt[:good], np.asarray(raw["foot_force"])[:good], t),
        end=float(rt[-1]) - shift, shift=shift,
    )


def capped(error, alive, cap):
    """Whole-dance mean with every frame after a fall charged the cap.

    Living frames are clipped to the same cap, so ending early can never lower it.
    """
    e = np.where(alive, np.minimum(np.nan_to_num(error, nan=cap), cap), cap)
    part = e[alive]
    return dict(
        whole=float(e.mean()), whole_p95=float(np.percentile(e, 95)),
        surviving=float(part.mean()) if len(part) else None,
        clipped=float((error[alive] > cap).mean()) if len(part) else None,
    )


def fidelity(ref, q, kin, w, alive):
    a = alive[w]
    dj = np.degrees(np.abs(q[w, 7:] - ref["q"][w, 7:]))
    out = {"joint_deg": capped(dj.mean(1), a, FIXED["cap_joint_deg"])}
    for name, s in GROUPS.items():
        out[f"joint_{name}_deg"] = capped(dj[:, s].mean(1), a, FIXED["cap_joint_deg"])
    p, r = in_heading(kin["points"], q)[w], in_heading(ref["kin"]["points"], ref["q"])[w]
    limb = np.stack([angle(p[:, j] - p[:, i], r[:, j] - r[:, i]) for i, j in LIMBS], 1)
    out["limb_direction_deg"] = capped(limb.mean(1), a, FIXED["cap_limb_deg"])
    key = 100 * np.linalg.norm(p - r, axis=-1)
    out["keypoint_cm"] = capped(key.mean(1), a, FIXED["cap_keypoint_cm"])
    A, B = frames_in_heading(kin["feet"], q)[w], frames_in_heading(ref["kin"]["feet"], ref["q"])[w]
    trace = np.einsum("tfij,tfij->tf", A, B)
    foot = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    out["foot_orientation_deg"] = capped(foot.mean(1), a, FIXED["cap_foot_deg"])
    return out, dj.mean(1)


def drift(ref, q, w, alive):
    """Where the robot ends up in the room, from a common pose at dance start."""
    i = int(np.argmax(w))
    if not alive[i]:
        return None
    moved = rigid(q, q[i], ref["q"][i])
    use = w & alive
    gap = np.linalg.norm(moved[use, :2] - ref["q"][use, :2], axis=1)
    turn = np.degrees(np.abs(np.angle(np.exp(1j * (heading(moved) - heading(ref["q"]))))))[use]
    return dict(peak_position_cm=100 * gap.max(), final_position_cm=100 * gap[-1],
                peak_heading_deg=turn.max())


def spread(x):
    return np.ptp(np.percentile(x, [5, 95], axis=0), axis=0)


def ratio(a, b, floor):
    return float(a / b) if b > floor else None


def expression(ref, q, dq, kin, force, w, alive):
    use = w & alive
    if use.sum() < 25:
        return None
    out = {}
    for name, s in {"all": slice(0, 29), **GROUPS}.items():
        have, want = np.abs(dq[use][:, s]).mean(), np.abs(ref["dq"][use][:, s]).mean()
        whole = np.abs(ref["dq"][w][:, s]).mean() * w.sum()
        out[f"speed_{name}"] = ratio(have, want, 1e-3)
        out[f"speed_{name}_whole"] = ratio(have * use.sum(), whole, 1e-3)
        out[f"range_{name}"] = ratio(spread(q[use, 7:][:, s]).sum(),
                                     spread(ref["q"][use, 7:][:, s]).sum(), 1e-3)
    low = lambda k: k["soles"][use][..., 2].min(-1)
    high = lambda k: k["soles"][use][..., 2].max(-1)
    lift = [np.percentile(low(k), 95, axis=0).mean() for k in (kin, ref["kin"])]
    tip = [np.percentile(high(k), 95, axis=0).mean() for k in (kin, ref["kin"])]
    bounce = [float(spread(x[use, 2])) for x in (q, ref["q"])]
    air = [float((force[use] < FIXED["contact_N"]).all(1).mean()),
           float((~ref["contact"][use]).all(1).mean())]
    out.update(
        foot_lift=ratio(*lift, 0.005), foot_lift_cm=100 * lift[0], ref_foot_lift_cm=100 * lift[1],
        foot_tip=ratio(*tip, 0.005),
        pelvis_bounce=ratio(*bounce, 0.003), pelvis_bounce_cm=100 * bounce[0],
        ref_pelvis_bounce_cm=100 * bounce[1],
        airborne=ratio(*air, 0.01), airborne_fraction=air[0], ref_airborne_fraction=air[1],
    )
    return out


def lag(a, b, alive_window):
    """Delay of a behind b that best matches joint velocity. Positive means late."""
    idx = np.flatnonzero(alive_window)
    if len(idx) < 50:
        return dict(lag_ms=None, correlation=None, correlation_now=None)
    most = int(round(FIXED["lag_window_s"] * HZ))
    scale = b[idx].std(0)
    use = scale > 0.05
    scores = []
    for k in range(-most, most + 1):
        j = idx + k
        ok = (j >= idx[0]) & (j <= idx[-1])
        x, y = a[j[ok]][:, use] / scale[use], b[idx[ok]][:, use] / scale[use]
        x, y = x - x.mean(0), y - y.mean(0)
        # A still robot has no velocity to match; the floor keeps noise from correlating.
        scores.append((x * y).sum() / max(np.sqrt((x**2).sum() * (y**2).sum()), 0.02 * (y**2).sum()))
    c = np.array(scores)
    i = int(c.argmax())
    sub = 0.0
    if 0 < i < len(c) - 1:
        bend = c[i - 1] - 2 * c[i] + c[i + 1]
        sub = 0.5 * (c[i - 1] - c[i + 1]) / bend if abs(bend) > 1e-12 else 0.0
    found = c[i] >= FIXED["lag_min_correlation"]
    return dict(lag_ms=1000 * (i - most + sub) / HZ if found else None,
                correlation=float(c[i]), correlation_now=float(c[most]),
                at_edge=bool(found and i in (0, len(c) - 1)))


def accents(motion, t, prominence):
    i, _ = find_peaks(-motion, prominence=max(prominence, 1e-4),
                      distance=max(1, round(FIXED["accent_gap_s"] * HZ)))
    return t[i]


def footfalls(on, t):
    out = []
    for foot in on.T:
        for a, _ in runs(foot):
            if a >= 3 and not foot[a - 3:a].any():
                out.append(t[a])
    return np.sort(np.array(out))


def beat_match(beats, marks):
    if not len(marks) or not len(beats):
        return 0.0
    gap = np.abs(beats[:, None] - marks[None])
    hit = lambda d: np.exp(-(d**2) / (2 * FIXED["beat_sigma_s"] ** 2)).mean()
    a, b = hit(gap.min(1)), hit(gap.min(0))
    return float(2 * a * b / max(a + b, 1e-9))


def beat_score(beats, marks):
    """F score in 0..1, and the level reached by the same accents on shifted beats."""
    if len(beats) < 3:
        return dict(score=None, chance=None)
    period = float(np.median(np.diff(beats)))
    chance = np.mean([beat_match(beats + s, marks) for s in np.linspace(0, period, 24, False)])
    out = dict(score=beat_match(beats, marks), chance=float(chance), accents=len(marks))
    if len(marks) >= 3:
        # A steady early or late habit: offset within one beat, and how steady it is (0..1).
        z = np.exp(2j * np.pi * (marks - beats[0]) / period).mean()
        out.update(offset_ms=float(1000 * np.angle(z) / (2 * np.pi) * period), steadiness=float(abs(z)))
    return out


def timing(ref, dq, motion, on, w, alive):
    use = w & alive
    out = {"whole_body": lag(dq, ref["dq"], use)}
    for name in ("legs", "arms"):
        s = GROUPS[name]
        out[name] = lag(dq[:, s], ref["dq"][:, s], use)
    t = ref["t"]
    beats = ref["beats"][(ref["beats"] >= ref["start"]) & (ref["beats"] <= ref["end"])]
    inside = lambda x, m: x[np.isin(np.round(x * HZ), np.round(t[m] * HZ))]
    pairs = dict(
        motion=(accents(np.where(alive, motion, motion[alive][-1] if alive.any() else 0), t,
                        ref["prominence"]), accents(ref["motion"], t, ref["prominence"])),
        footfall=(footfalls(on & alive[:, None], t), footfalls(ref["contact"], t)),
    )
    for name, (mine, theirs) in pairs.items():
        out[f"beat_{name}"] = beat_score(beats, inside(mine, use))
        out[f"beat_{name}"]["reference"] = beat_score(beats, inside(theirs, w))
    out["beats"] = len(beats)
    return out


def contact(ref, q, kin, force, w, alive):
    use = w & alive
    if use.sum() < 5:
        return None
    loaded = (force > FIXED["loaded_N"]) & alive[:, None]
    slip = sole_speed(kin["soles"], loaded, FIXED["sole_touch_m"])
    out = {}
    for name, sel in (("unintended", ~ref["intent"]), ("intended", ref["intent"])):
        m = np.isfinite(slip) & sel & w[:, None]
        v = slip[m]
        out[f"{name}_slide"] = dict(
            loaded_s=len(v) / HZ, distance_cm=100 * v.sum() / HZ,
            speed_cm_s=100 * v.mean() if len(v) else None,
            p95_cm_s=100 * np.percentile(v, 95) if len(v) else None,
        )
    m = np.isfinite(ref["slip"]) & ref["intent"] & use[:, None]
    out["reference_intended_cm"] = 100 * ref["slip"][m].sum() / HZ
    out["slide_ratio"] = ratio(out["intended_slide"]["distance_cm"], out["reference_intended_cm"], 5.0)
    out["intended_share"] = (loaded & ref["intent"] & w[:, None]).sum() / max((loaded & w[:, None]).sum(), 1)
    # A slide is only right if the foot goes the way the dancer's foot goes.
    mine = sole_velocity(kin["soles"], q, loaded, FIXED["sole_touch_m"])
    theirs = sole_velocity(ref["kin"]["soles"], ref["q"], ref["contact"], FIXED["ref_touch_m"])
    gap = np.linalg.norm(mine - theirs, axis=-1)
    m = np.isfinite(gap) & ref["intent"] & w[:, None]
    out["slide_velocity_error_cm_s"] = 100 * gap[m].mean() if m.any() else None
    m = np.isfinite(theirs[..., 0]) & ref["intent"] & w[:, None]
    out["reference_slide_speed_cm_s"] = 100 * np.linalg.norm(theirs, axis=-1)[m].mean() if m.any() else None
    weight = 9.81 * plant().model.body_mass.sum()
    total = force[use].sum(1) / weight
    out["peak_force_bw"] = total.max()
    out["p99_force_bw"] = np.percentile(total, 99)
    # Balanced over stance and swing: standing still scores 0.5, not a high accuracy.
    on = force > FIXED["contact_N"]
    want = ref["contact"][w]
    right = np.where(alive[w][:, None], on[w] == want, False)
    both = [right[want].mean() if want.any() else np.nan, right[~want].mean() if (~want).any() else np.nan]
    out["stance_agreement"] = float(np.nanmean(both))
    out["stance_when_planted"], out["stance_when_lifted"] = both
    return out


def limits(raw, ref, a, kin, w):
    """Torque and speed use on the method's own samples, before any fall."""
    use = (raw["time"] - a["shift"] >= ref["start"] - 1e-9) & (
        raw["time"] - a["shift"] <= min(ref["end"], a["fall"] - 1e-9))
    alive = w & a["alive"]
    if use.sum() < 25 or alive.sum() < 25:
        return None
    cap = plant().limit
    tau, v = np.asarray(raw["tau"])[use], raw["qvel"][use, 6:]
    names = plant().names
    share = np.abs(tau) / cap
    rate = np.abs(v) / URDF_SPEED
    env = envelope_use(tau, v, cap)
    dt = np.median(np.diff(raw["time"]))
    acc = np.diff(raw["qpos"][use, 7:], 2, axis=0) / dt**2
    refacc = np.diff(ref["q"][alive, 7:], 2, axis=0) * HZ**2
    # Share of joint speed above the band used for expression: buzz, not dance.
    fast = raw["qpos"][use, 7:]
    buzz = np.gradient(fast - lowpass(fast, FIXED["lowpass_hz"], 1 / dt), dt, axis=0)
    selfhit = kin["self_depth"][alive]
    refhit = ref["kin"]["self_depth"][alive]
    return dict(
        peak_torque_fraction=share.max(), peak_torque_joint=names[int(share.max(0).argmax())],
        torque_saturated=(share >= FIXED["saturated"]).any(1).mean(),
        over_torque_limit=bool((share > 1.001).any()),
        peak_speed_fraction=rate.max(), peak_speed_joint=names[int(rate.max(0).argmax())],
        speed_saturated=(rate >= FIXED["saturated"]).any(1).mean(),
        over_envelope=(env > 1.001).any(1).mean(),
        torque_step_fraction=np.sqrt(np.mean((np.diff(tau, axis=0) / cap) ** 2)),
        joint_accel_rms=np.sqrt(np.mean(acc**2)),
        reference_joint_accel_rms=np.sqrt(np.mean(refacc**2)),
        buzz_rad_s=np.sqrt(np.mean(buzz**2)),
        self_contact=(selfhit > 0).mean(), self_contact_depth_mm=1000 * selfhit.max(),
        self_contact_beyond_grazing=(selfhit > FIXED["grazing_m"]).mean(),
        reference_self_contact=(refhit > 0).mean(),
        body_floor_contact=kin["body_floor"][alive].mean(),
        self_pairs=kin["self_pairs"],
    )


def provenance(raw, ref, a):
    """Did the method chase the reference we score, at the same tempo?"""
    notes = []
    span = float(raw["dance_end"]) - float(raw["dance_start"])
    want = ref["end"] - ref["start"]
    if abs(span - want) > 1.5 / HZ:
        notes.append(f"dance lasts {span:.2f} s instead of {want:.2f} s; scored on the original clock")
    gap = None
    if "ref_qpos" in raw and len(raw["ref_qpos"]) == len(raw["time"]):
        used = ref["window"] & (a["t"] <= raw["time"][-1])
        if used.any():
            theirs = resample_pose(raw["time"], raw["ref_qpos"], a["t"][used])[:, 7:]
            gap = float(np.degrees(np.abs(theirs - ref["q"][used, 7:])).mean())
            if gap > 0.5:
                notes.append(f"tracked its own adapted target, {gap:.1f} deg from the reference on average")
    if np.isfinite(a["own_fall"]) and not bool(raw["fell"]):
        notes.append("referee detected a fall that the file does not declare")
    return dict(target_difference_deg=gap, dance_seconds=span, notes=notes)


def prepare_rollout(ref, raw):
    """Everything about a rollout that does not depend on the window being judged."""
    a = align(raw, ref)
    alive, q = a["alive"], a["q"]
    # Filters see only the living part, so a crash cannot leak into it.
    live = np.flatnonzero(alive)
    first, last = (live[0], live[-1] + 1) if len(live) else (0, 1)
    kin = kinematics(q)
    dq = np.zeros((len(q), 29))
    motion = np.zeros(len(q))
    if last - first > 2:
        dq[first:last] = np.gradient(
            lowpass(q[first:last, 7:], FIXED["lowpass_hz"], HZ), 1 / HZ, axis=0)
        motion[first:last] = body_speed(kin["points"][first:last])
    return a, kin, dq, motion


def measure(ref, raw, light=False, dense=None, ready=None, assistance=True):
    a, kin, dq, motion = ready or prepare_rollout(ref, raw)
    w, alive, q = ref["window"], a["alive"], a["q"]
    total, lived = int(w.sum()), int((w & alive).sum())
    done = lived == total
    fell = np.isfinite(a["fall"])
    status = "completed" if done else "fell" if fell and a["fall"] <= ref["end"] else "truncated"
    out = dict(
        survival=dict(
            status=status, completed=done, fell=fell,
            fall_after_dance_start_s=a["fall"] - ref["start"] if fell else None,
            fell_after_dance=bool(fell and a["fall"] > ref["end"]),
            danced_s=lived / HZ if not done else ref["end"] - ref["start"],
            dance_s=ref["end"] - ref["start"], fraction=lived / total,
            min_pelvis_height_m=q[w & alive, 2].min() if lived else None,
            max_tilt_deg=tilt(q[w & alive]).max() if lived else None,
        ),
    )
    out["fidelity"], per_frame = fidelity(ref, q, kin, w, alive)
    out["drift"] = drift(ref, q, w, alive)
    out["provenance"] = provenance(raw, ref, a)
    if light:
        return out, None
    on = a["force"] > FIXED["contact_N"]
    out["expression"] = expression(ref, q, dq, kin, a["force"], w, alive)
    out["timing"] = timing(ref, dq, motion, on, w, alive)
    out["contact"] = contact(ref, q, kin, a["force"], w, alive)
    out["plausibility"] = limits(raw, ref, a, kin, w)
    if not assistance:
        return out, None
    before = raw["time"] - a["shift"] < min(a["fall"], ref["end"] + 1e-9)
    part = lambda k: np.asarray(raw[k])[before]
    out["root_assistance"] = dict(short=dict(verdict="not testable", why="no living samples"))
    if before.sum() > 25:
        out["root_assistance"] = dict(
            short=replay.short(part("time"), part("qpos"), part("qvel"), part("tau")),
            impulse=replay.impulse(part("time"), part("qpos"), part("foot_force")),
        )
        if dense is not None:
            until = float(raw["time"][before][-1])
            exact = out["root_assistance"]["dense"] = replay.dense(dense, raw, until)
            if exact["identical"] and out["contact"]:
                # Peaks last a few ms. The replay sees them; 50 Hz samples may not.
                out["contact"]["peak_force_1khz_bw"] = exact["peak_floor_bw"]
    hide = lambda x: np.where(alive, x, np.nan)[w]
    series = dict(
        joint_error=hide(np.r_[np.zeros(int(np.argmax(w))), per_frame,
                               np.zeros(len(w) - int(np.argmax(w)) - len(per_frame))]),
        pelvis_z=hide(q[:, 2]), left_foot=hide(100 * kin["soles"][:, 0, :, 2].min(-1)),
        right_foot=hide(100 * kin["soles"][:, 1, :, 2].min(-1)),
        floor=hide(a["force"].sum(1) / (9.81 * plant().model.body_mass.sum())),
    )
    return out, series


def part_of(ref, part):
    """The same reference judged only from part start to end. Clock and thresholds stay put."""
    t = ref["t"]
    a, b = float(part["start"]), min(float(part["end"]), float(t[-1]))
    # Half-open, so that a frame belongs to one part only.
    return dict(ref, clock=ref["start"], start=a, end=b, window=(t >= a - 1e-9) & (t < b - 1e-9))


def measure_parts(ref, raw, parts, ready):
    out = {}
    for p in parts:
        cut = part_of(ref, p)
        s, _ = measure(cut, raw, ready=ready, assistance=False)
        s.pop("provenance")
        v = s["survival"]
        v["danced_s"], v["dance_s"] = v["fraction"] * int(cut["window"].sum()) / HZ, cut["end"] - cut["start"]
        if v["fell"] and ready[0]["fall"] <= cut["start"]:
            v["status"] = "not reached"
        elif v["fraction"] == 0:
            v["status"] = "not reached"
        if cut["window"].sum() < 50:
            # Under a second: too short for a filter or a correlation to mean anything.
            if s["plausibility"]:
                s["plausibility"]["buzz_rad_s"] = None
            s["timing"]["short"] = True
        out[p["name"]] = dict(type=p["type"], start=cut["start"], end=cut["end"], **s)
    return out


def reference_as_rollout(raw):
    """The reference in the rollout format. It has no torques, so only its shape is meaningful."""
    n = len(raw["time"])
    on = np.asarray(raw["contact"], float)
    weight = 9.81 * plant().model.body_mass.sum()
    return dict(
        time=raw["time"], qpos=raw["qpos"], qvel=raw["qvel"], tau=np.zeros((n, 29)),
        foot_force=weight * on / np.maximum(on.sum(1, keepdims=True), 1), ref_qpos=raw["qpos"],
        dance_start=raw["dance_start"], dance_end=raw["dance_end"], fell=np.bool_(False),
        fall_time=np.nan,
    )


def reference_check(ref):
    """Problems in the target itself, which no method should be blamed for."""
    w, k = ref["window"], ref["kin"]
    r = plant()
    return dict(
        lowest_sole_mm=1000 * k["soles"][w][..., 2].min(),
        self_contact=(k["self_depth"][w] > 0).mean(),
        self_contact_depth_mm=1000 * k["self_depth"][w].max(),
        outside_joint_range_deg=np.degrees(np.maximum(r.lo - ref["q"][w, 7:], ref["q"][w, 7:] - r.hi).max()),
        airborne_fraction=(~ref["contact"][w]).all(1).mean(),
        intended_slide_fraction=(ref["intent"] & ref["contact"])[w].sum() / max(ref["contact"][w].sum(), 1),
        peak_joint_speed_fraction=(np.abs(ref["dq"][w]) / URDF_SPEED).max(),
    )


# (section, label, getter, format, fallen handling: whole | part | plain, better)
def rows():
    f = lambda k: lambda s: s["fidelity"][k]["whole"]
    e = lambda k: lambda s: s["expression"][k]
    t = lambda *k: lambda s: s["timing"][k[0]][k[1]]
    c = lambda k: lambda s: s["contact"][k]
    p = lambda k: lambda s: s["plausibility"][k]
    return [
        ("Survival", "Result", lambda s: s["survival"]["status"], "{}", "plain", ""),
        ("Survival", "Danced (s)", lambda s: s["survival"]["danced_s"], "{:.2f}", "plain", "all"),
        ("Survival", "Share of dance", lambda s: s["survival"]["fraction"], "{:.0%}", "plain", "100%"),
        ("Fidelity", "Joint error (deg)", f("joint_deg"), "{:.1f}", "whole", "low"),
        ("Fidelity", "  legs", f("joint_legs_deg"), "{:.1f}", "whole", "low"),
        ("Fidelity", "  waist", f("joint_waist_deg"), "{:.1f}", "whole", "low"),
        ("Fidelity", "  arms", f("joint_arms_deg"), "{:.1f}", "whole", "low"),
        ("Fidelity", "Limb direction error (deg)", f("limb_direction_deg"), "{:.1f}", "whole", "low"),
        ("Fidelity", "Body keypoint error (cm)", f("keypoint_cm"), "{:.1f}", "whole", "low"),
        ("Fidelity", "Foot orientation error (deg)", f("foot_orientation_deg"), "{:.1f}", "whole", "low"),
        ("Fidelity", "Peak drift in the room (cm)", lambda s: s["drift"]["peak_position_cm"], "{:.0f}", "part", "low"),
        ("Expression", "Joint speed, all", e("speed_all"), "{:.2f}", "part", "1"),
        ("Expression", "  legs", e("speed_legs"), "{:.2f}", "part", "1"),
        ("Expression", "  waist", e("speed_waist"), "{:.2f}", "part", "1"),
        ("Expression", "  arms", e("speed_arms"), "{:.2f}", "part", "1"),
        ("Expression", "  all, over whole dance", e("speed_all_whole"), "{:.2f}", "whole", "1"),
        ("Expression", "Joint range, legs", e("range_legs"), "{:.2f}", "part", "1"),
        ("Expression", "  waist", e("range_waist"), "{:.2f}", "part", "1"),
        ("Expression", "  arms", e("range_arms"), "{:.2f}", "part", "1"),
        ("Expression", "Foot lift", e("foot_lift"), "{:.2f}", "part", "1"),
        ("Expression", "Pelvis bounce", e("pelvis_bounce"), "{:.2f}", "part", "1"),
        ("Expression", "Airborne share of time", e("airborne_fraction"), "{:.1%}", "part", "ref"),
        ("Timing", "Lag (ms, + is late)", t("whole_body", "lag_ms"), "{:+.0f}", "part", "0"),
        ("Timing", "Velocity match, no shift", t("whole_body", "correlation_now"), "{:.2f}", "part", "1"),
        ("Timing", "Beat alignment, motion", t("beat_motion", "score"), "{:.2f}", "whole", "ref"),
        ("Timing", "  same accents by chance", t("beat_motion", "chance"), "{:.2f}", "whole", ""),
        ("Timing", "Beat alignment, footfalls", t("beat_footfall", "score"), "{:.2f}", "whole", "ref"),
        ("Timing", "  same footfalls by chance", t("beat_footfall", "chance"), "{:.2f}", "whole", ""),
        ("Timing", "  offset from the beat (ms)", t("beat_footfall", "offset_ms"), "{:+.0f}", "part", "ref"),
        ("Timing", "  steadiness of that offset", t("beat_footfall", "steadiness"), "{:.2f}", "part", "ref"),
        ("Contact", "Unintended foot slide (cm)", lambda s: s["contact"]["unintended_slide"]["distance_cm"], "{:.1f}", "part", "low"),
        ("Contact", "  mean speed (cm/s)", lambda s: s["contact"]["unintended_slide"]["speed_cm_s"], "{:.1f}", "part", "low"),
        ("Contact", "Share of load time where dance slides", c("intended_share"), "{:.0%}", "part", "ref"),
        ("Contact", "Slide distance there / reference", c("slide_ratio"), "{:.2f}", "part", "1"),
        ("Contact", "  foot velocity error there (cm/s)", c("slide_velocity_error_cm_s"), "{:.0f}", "part", "low"),
        ("Contact", "Peak floor force at 50 Hz (weights)", c("peak_force_bw"), "{:.2f}", "part", "low"),
        ("Contact", "  at 1 kHz, from exact replay", c("peak_force_1khz_bw"), "{:.2f}", "part", "low"),
        ("Contact", "Stance agreement (0.5 = chance)", c("stance_agreement"), "{:.2f}", "whole", "1"),
        ("Plausibility", "Peak torque / limit", p("peak_torque_fraction"), "{:.2f}", "part", "<1"),
        ("Plausibility", "Time at a torque limit", p("torque_saturated"), "{:.1%}", "part", "low"),
        ("Plausibility", "Time over torque-speed curve", p("over_envelope"), "{:.1%}", "part", "low"),
        ("Plausibility", "Peak joint speed / limit", p("peak_speed_fraction"), "{:.2f}", "part", "<1"),
        ("Plausibility", "Torque change per sample / limit", p("torque_step_fraction"), "{:.3f}", "part", "low"),
        ("Plausibility", "Joint buzz above 8 Hz (rad/s)", p("buzz_rad_s"), "{:.2f}", "part", "low"),
        ("Plausibility", "Time in self contact", p("self_contact"), "{:.1%}", "part", "low"),
        ("Plausibility", "Non-foot floor contact", p("body_floor_contact"), "{:.1%}", "part", "0"),
        ("Plausibility", "Root assistance check", root_verdict, "{}", "plain", ""),
    ]


def which_plant(r):
    """Rotor inertia on or off, only where one setting explains the joints clearly better."""
    fit = r.get("joint_misfit_by_rotor_model_Nm")
    if not fit or r["verdict"] == "inconclusive":
        return None
    a, b = fit["True"], fit["False"]
    return a < b if max(a, b) > 1.2 * min(a, b) else None


def root_verdict(s):
    r = s["root_assistance"]
    return r["dense"]["verdict"] if "dense" in r else r["short"]["verdict"]


NO_TORQUE = ("Peak torque", "Time at a torque", "Time over torque", "Torque change", "Root assistance",
             "Peak floor force")


def cell(row, s, is_ref=False):
    _, label, get, fmt, kind, _ = row
    if is_ref and label.startswith(NO_TORQUE):
        return "-"
    try:
        v = get(s)
    except (KeyError, TypeError):
        v = None
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    text = fmt.format(v)
    if not s["survival"]["completed"]:
        text += {"whole": " *", "part": " †", "plain": ""}[kind]
    return text


def table(result):
    names = list(result["methods"])
    cols = [("reference", result["reference_row"], True)] + [
        (n, result["methods"][n], False) for n in names]
    body, last = [], None
    for row in rows():
        if row[0] != last:
            body.append([row[0].upper()] + [""] * len(cols) + [""])
            last = row[0]
        body.append(["  " + row[1]] + [cell(row, s, r) for _, s, r in cols] + [row[5]])
    head = ["", *[c[0] for c in cols], "want"]
    width = [max(len(r[i]) for r in [head] + body) for i in range(len(head))]
    line = lambda r: r[0].ljust(width[0]) + "".join("  " + x.rjust(width[i + 1]) for i, x in enumerate(r[1:]))
    text = [f"{result['move']}   simulation only, no hardware   metrics v{VERSION}"]
    if result["test_artifact"]:
        text.append("TEST ARTEFACT. These are not results.")
    text += ["", line(head), "-" * len(line(head)), *map(line, body), ""]
    if any(not s["survival"]["completed"] for s in result["methods"].values()):
        text += ["*  whole dance; every frame after the fall or cut-off is charged the maximum error",
                 "†  only the part before the fall or cut-off; not comparable with a completed dance"]
    if result["plant_mismatch"]:
        text.append("WARNING: methods appear to use different plants (motor rotor inertia on/off). Not a fair comparison.")
    for n, s in result["methods"].items():
        text += [f"{n}: {note}" for note in s["provenance"]["notes"]]
        r = s["root_assistance"]
        for kind in ("dense", "short"):
            if kind in r:
                text.append(f"{n}: root check ({kind}): {r[kind]['verdict']}; {r[kind]['why']}")
        if "impulse" in r and r["impulse"].get("missing_support_N") is not None:
            text.append(f"{n}: reported floor force falls {r['impulse']['missing_support_N']:+.1f} N short of "
                        f"what carrying the body needs ({r['impulse']['needed_N']:.0f} N)")
    return "\n".join(text) + "\n"


PART_COLUMNS = [
    ("result", lambda s: s["survival"]["status"], "{}", "plain"),
    ("joint", lambda s: s["fidelity"]["joint_deg"]["whole"], "{:.1f}", "whole"),
    ("limb", lambda s: s["fidelity"]["limb_direction_deg"]["whole"], "{:.1f}", "whole"),
    ("body cm", lambda s: s["fidelity"]["keypoint_cm"]["whole"], "{:.1f}", "whole"),
    ("foot", lambda s: s["fidelity"]["foot_orientation_deg"]["whole"], "{:.1f}", "whole"),
    ("drift cm", lambda s: s["drift"]["peak_position_cm"], "{:.0f}", "part"),
    ("speed", lambda s: s["expression"]["speed_all"], "{:.2f}", "part"),
    ("lift", lambda s: s["expression"]["foot_lift"], "{:.2f}", "part"),
    ("bounce", lambda s: s["expression"]["pelvis_bounce"], "{:.2f}", "part"),
    ("lag ms", lambda s: s["timing"]["whole_body"]["lag_ms"], "{:+.0f}", "part"),
    ("match", lambda s: s["timing"]["whole_body"]["correlation_now"], "{:.2f}", "part"),
    ("stance", lambda s: s["contact"]["stance_agreement"], "{:.2f}", "whole"),
    ("slip cm", lambda s: s["contact"]["unintended_slide"]["distance_cm"], "{:.1f}", "part"),
    ("slide", lambda s: s["contact"]["slide_ratio"], "{:.2f}", "part"),
    ("torque", lambda s: s["plausibility"]["peak_torque_fraction"], "{:.2f}", "part"),
]


def parts_table(result):
    """One block per method: rows are sections and transitions in order."""
    text = [f"{result['move']} by part   simulation only   metrics v{VERSION}",
            "joint, limb, foot: mean error in deg. speed, lift, bounce, slide: ratio to the reference.",
            "Drift restarts at each part. * and † as in table.txt.", ""]
    for n, parts in result["parts"].items():
        body = [["", "s"] + [c[0] for c in PART_COLUMNS]]
        for name, s in parts.items():
            line = [("  " if s["type"] == "transition" else "") + name, f"{s['end'] - s['start']:.1f}"]
            body.append(line + [cell(("", c[0], c[1], c[2], c[3], ""), s) for c in PART_COLUMNS])
        width = [max(len(r[i]) for r in body) for i in range(len(body[0]))]
        text.append(n.upper())
        text += [r[0].ljust(width[0]) + "".join("  " + x.rjust(width[i + 1]) for i, x in enumerate(r[1:])) for r in body]
        text.append("")
    return "\n".join(text) + "\n"


_job = {}


def _begin(move, test):
    raw = load(Paths(move, test).reference)
    folder = Paths(move, test).reference.with_name("sections.json")
    parts = json.loads(folder.read_text())["parts"] if folder.exists() else []
    _job.update(ref=prepare_reference(raw), raw=raw, parts=parts, paths=Paths(move, test))


def _score(name):
    """None scores the reference against itself."""
    ref, paths = _job["ref"], _job["paths"]
    if name is None:
        z, log = reference_as_rollout(_job["raw"]), None
    else:
        file = paths.rollouts / f"{name}.npz"
        z, log = load(file), paths.rollouts / "dense" / file.name
        log = load(log) if log.exists() else None
    ready = prepare_rollout(ref, z)
    s, series = measure(ref, z, dense=log, ready=ready)
    if name is not None:
        s["file"], s["sha256"] = str(file.relative_to(ROOT)), sha(file)
    return s, series, measure_parts(ref, z, _job["parts"], ready)


def run(move, test=False, workers=1):
    paths = Paths(move, test)
    if not paths.reference.exists():
        sys.exit(f"No reference yet: {paths.reference}")
    _begin(move, test)
    raw, ref = _job["raw"], _job["ref"]
    if not np.asarray(raw["contact"]).any():
        raise ValueError("Reference contact is empty")
    names = [None] + [f.stem for f in paths.methods()]
    if workers > 1:
        with mp.get_context("spawn").Pool(min(workers, len(names)), _begin, (move, test)) as pool:
            done = pool.map(_score, names, chunksize=1)
    else:
        done = [_score(n) for n in names]
    own, series, own_parts = done[0]
    result = dict(
        move=move, test_artifact=test, scope="Simulation only. No hardware validation.",
        metrics_version=VERSION, fixed=FIXED,
        hashes=dict(reference=sha(paths.reference), score=sha(__file__),
                    common=sha(ROOT / "rl/evaluate/common.py"), replay=sha(ROOT / "rl/evaluate/replay.py")),
        reference_check=reference_check(ref), reference_row=own, methods={},
    )
    plots = dict(time=(ref["t"] - ref["start"])[ref["window"]], start=ref["start"],
                 beats=ref["beats"] - ref["start"], reference=series, methods={})
    for name, (s, series, _) in zip(names[1:], done[1:]):
        result["methods"][name] = s
        plots["methods"][name] = series
        print(f"scored {name}: {s['survival']['status']}", flush=True)
    used = {n: which_plant(s["root_assistance"]["short"]) for n, s in result["methods"].items()}
    result["plant_mismatch"] = len({v for v in used.values() if v is not None}) > 1
    if _job["parts"]:
        result["parts"] = {n or "reference": parts for n, (_, _, parts) in zip(names, done)}
        plots["parts"] = [dict(name=p["name"], type=p["type"], start=p["start"] - ref["start"], end=p["end"] - ref["start"])
                          for p in _job["parts"]]
        (paths.out).mkdir(parents=True, exist_ok=True)
        text = parts_table(clean(result))
        (paths.out / "table_parts.txt").write_text(text)
        print(text)
    write_json(paths.out / "scores.json", result)
    write_json(paths.out / "series.json", plots)
    text = table(clean(result))
    (paths.out / "table.txt").write_text(text)
    print(text)
    if not result["methods"]:
        print(f"No rollouts in {paths.rollouts}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("move")
    p.add_argument("--test", action="store_true", help="use rl/eval/_test instead of real results")
    p.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", 1)), help="one per method is enough")
    a = p.parse_args()
    run(a.move, a.test, a.workers)
