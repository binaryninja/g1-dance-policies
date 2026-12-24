"""Could the logged joint torques alone have produced the logged motion?

Three independent checks, strongest first. METRICS.md states what each can prove.
  dense  : optional 1 kHz log replayed open loop from its first state
  short  : each 20 ms interval of the 50 Hz file re-simulated from its logged start
  impulse: total floor force against weight and centre-of-mass momentum; free fall in flight
"""

import mujoco as mj
import numpy as np

from common import FIXED, kinematics, plant

# Set from the known-clean and known-assisted runs in selftest.py (see METRICS.md).
# The clean run reads 0.1 N. Contact and joint corrections absorb part of a hidden lift,
# so 20 N reads as 5 N and 60 N as 14 N.
FORCE_FLOOR_N = 3.0
MOMENT_FLOOR_NM = 2.0
STEADY = 0.5  # the mean must also be this large a share of the typical size
JOINT_INFORMATIVE_NM = 5.0


def intervals(time, qpos, qvel, tau, rotors=True, limit=1500, fixes=0):
    """Unexplained generalized force needed to land on the next logged state.

    With `fixes`, a constant joint torque is first added in each interval so that the
    joints do land on the log. Only the joints can be corrected this way, so what is
    left at the pelvis is force that joint torques of any size would not explain.
    """
    r = plant(rotors)
    m, d = r.model, r.data
    h = m.opt.timestep
    ks = np.arange(len(time) - 1)
    if len(ks) > limit:
        ks = ks[np.linspace(0, len(ks) - 1, limit).astype(int)]
    force = np.empty((len(ks), 35))
    added = np.zeros((len(ks), 29))
    M = np.empty((35, 35))
    for i, k in enumerate(ks):
        dt = time[k + 1] - time[k]
        n = max(1, round(dt / h))
        extra = np.zeros(29)
        best = np.inf
        for attempt in range(fixes + 1):
            r.initialize(qpos[k], qvel[k])
            if attempt == 0:
                mj.mj_fullM(m, M, d.qM)
                joint = np.linalg.inv(M)[6:, 6:] if fixes else None
            for s in range(n):
                a = (s + 0.5) / n
                d.ctrl[:] = (1 - a) * tau[k] + a * tau[k + 1] + extra
                mj.mj_step(m, d)
            miss = qvel[k + 1] - d.qvel
            size = np.linalg.norm(miss[6:])
            if size < best:
                best = size
                force[i], added[i] = M @ miss / dt, extra
            extra = extra + 0.8 * np.linalg.solve(joint, miss[6:]) / dt if fixes else extra
    return time[ks], force, added


def short(time, qpos, qvel, tau):
    if len(time) < 25:
        return dict(verdict="not testable", why="fewer than 25 samples")
    fit = {}
    for rotors in (True, False):
        _, f, _ = intervals(time, qpos, qvel, tau, rotors, limit=200)
        fit[rotors] = float(np.median(np.abs(f[:, 6:]).max(1)))
    rotors = fit[True] <= fit[False]
    t, f, added = intervals(time, qpos, qvel, tau, rotors, fixes=4)
    F, N = (np.linalg.norm(x, axis=1) for x in (f[:, :3], f[:, 3:6]))
    out = dict(
        rotor_model=rotors, joint_misfit_by_rotor_model_Nm={str(k): v for k, v in fit.items()},
        intervals=len(t),
        mean_root_force_N=f[:, :3].mean(0), mean_root_moment_Nm=f[:, 3:6].mean(0),
        median_root_force_N=float(np.median(F)), p95_root_force_N=float(np.percentile(F, 95)),
        median_root_moment_Nm=float(np.median(N)),
        median_worst_joint_correction_Nm=float(np.median(np.abs(added).max(1))),
        median_worst_joint_left_Nm=float(np.median(np.abs(f[:, 6:]).max(1))),
        mean_force_size_N=float(np.linalg.norm(f[:, :3].mean(0))),
        mean_moment_size_Nm=float(np.linalg.norm(f[:, 3:6].mean(0))),
    )
    F, N = out["mean_force_size_N"], out["mean_moment_size_Nm"]
    if out["median_worst_joint_left_Nm"] > JOINT_INFORMATIVE_NM:
        out.update(verdict="inconclusive", why="even corrected torques do not reproduce the joints; send a dense log")
    elif (F > FORCE_FLOOR_N and F > STEADY * out["median_root_force_N"]) or (
        N > MOMENT_FLOOR_NM and N > STEADY * out["median_root_moment_Nm"]
    ):
        out.update(verdict="unexplained root load", why=f"mean {F:.0f} N, {N:.1f} Nm at the pelvis is not explained")
    else:
        out.update(
            verdict="no steady assistance seen",
            why=f"mean unexplained root load {F:.1f} N, {N:.1f} Nm "
            f"(flagged above {FORCE_FLOOR_N:.0f} N or {MOMENT_FLOOR_NM:.0f} Nm)",
        )
    return out


def impulse(time, qpos, force):
    """Momentum balance from the method's own reported floor force."""
    m = plant().model
    mass = float(m.body_mass.sum())
    k = kinematics(qpos)
    z = k["com"][:, 2]
    dt = np.diff(time)
    vz = np.diff(z) / dt
    total = np.asarray(force).sum(1)
    out = dict(mass_kg=mass)
    span = time[-1] - time[0]
    if span > 1.0:
        given = float(((total[1:] + total[:-1]) @ dt / 2) / span)
        # The mean velocities belong to the interval centres, hence the shorter span.
        need = float(mass * (9.81 + (vz[-1] - vz[0]) / (span - 0.5 * (dt[0] + dt[-1]))))
        out.update(
            mean_floor_N=given, needed_N=need, missing_support_N=need - given, seconds=span
        )
    low = k["soles"][..., 2].min((1, 2))
    air = (low > 0.003) & (total < FIXED["contact_N"]) & ~k["body_floor"]
    acc = (vz[1:] - vz[:-1]) / (0.5 * (dt[1:] + dt[:-1]))
    clear = air[:-2] & air[1:-1] & air[2:]
    out["flight_samples"] = int(clear.sum())
    if clear.any():
        out["flight_com_acceleration_m_s2"] = float(np.mean(acc[clear]))
    return out


def restarts(log, rotors, until, step=20):
    """Restart the dense log every 20 ms; unlike the 50 Hz check no torque is guessed."""
    r = plant(rotors)
    m, d = r.model, r.data
    M = np.empty((35, 35))
    out = []
    for k in range(0, min(len(log["torque"]), int(until / 0.001)) - step, step):
        r.initialize(log["qpos"][k], log["qvel"][k])
        mj.mj_fullM(m, M, d.qM)
        for i in range(step):
            r.step(log["torque"][k + i])
        out.append((M @ (log["qvel"][k + step] - d.qvel))[:6] / (step * 0.001))
    f = np.array(out)
    return dict(mean_root_force_N=f[:, :3].mean(0), mean_root_moment_Nm=f[:, 3:].mean(0),
                median_root_force_N=float(np.median(np.linalg.norm(f[:, :3], axis=1))))


def dense(log, rollout, until):
    """Exact open-loop replay. log: qpos (N+1,36), qvel (N+1,35), torque (N,29) at 1 kHz."""
    best = None
    n = min(len(log["torque"]), int(round(until / 0.001)))
    for rotors in (True, False):
        r = plant(rotors)
        m, d = r.model, r.data
        r.initialize(log["qpos"][0], log["qvel"][0])
        err, floor, over = np.zeros(n), np.zeros(n), np.zeros(n, bool)
        local = np.empty(6)
        for i in range(n):
            r.step(log["torque"][i])
            over[i] = (np.abs(log["torque"][i]) > r.limit * 1.001).any()
            for j, c in enumerate(d.contact):
                if r.floor in (c.geom1, c.geom2):
                    mj.mj_contactForce(m, d, j, local)
                    floor[i] += local[0]
            err[i] = np.abs(d.qpos - log["qpos"][i + 1]).max()
        row = dict(
            rotor_model=rotors, steps=n, peak_state_difference=float(err.max()),
            identical=bool(err.max() < 1e-6),
            peak_floor_bw=float(floor.max() / (9.81 * m.body_mass.sum())), torque_over_limit=bool(over.any()),
            first_step_over_1cm=int(np.argmax(err > 0.01)) if (err > 0.01).any() else None,
        )
        row["rank"] = row["first_step_over_1cm"] if row["first_step_over_1cm"] is not None else n
        if best is None or (row["rank"], -row["peak_state_difference"]) > (best["rank"], -best["peak_state_difference"]):
            best = row
    del best["rank"]
    # Tie the dense log to the file being scored.
    t = rollout["time"]
    ok = t <= min(until, (len(log["qpos"]) - 1) * 0.001) + 1e-9
    j = np.clip(np.round(t[ok] / 0.001).astype(int), 0, len(log["qpos"]) - 1)
    gap = float(np.abs(log["qpos"][j] - rollout["qpos"][ok]).max())
    best["matches_scored_file"] = gap < 5e-3
    best["difference_from_scored_file"] = gap
    good = best["identical"] and best["matches_scored_file"]
    if not best["identical"]:
        best["restarts"] = restarts(log, best["rotor_model"], until)
    best["verdict"] = "proved in this plant" if good else "replay differs"
    best["why"] = (
        "joint torques alone reproduce every step" if good
        else "the dense log belongs to another run" if best["identical"]
        else "joint torques alone do NOT reproduce this motion; mean unexplained root force "
        f"{np.linalg.norm(best['restarts']['mean_root_force_N']):.1f} N"
    )
    return best
