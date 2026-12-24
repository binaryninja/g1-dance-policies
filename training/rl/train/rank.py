"""One number to rank checkpoints of the same dance, lower is better. It never replaces the frozen metrics.
Ranked on the weakest part and the weakest single step, not only the average: a skipped step hides in both."""
def J(r):
    v = lambda k, d=1.0: d if r.get(k) is None else r[k]
    j = 0 if r["complete"] else 100 + 100 * (1 - r["fall_s"] / r["of_s"])
    j += 20 * max(0, .92 - v("lift")) + 12 * max(0, .8 - v("worst_part_lift")) + 8 * max(0, .75 - v("worst_step")) + v("missed", 0)
    j += .6 * max(0, r["force_bw"] - 5.8) + .05 * max(0, r["force_bw"] - 4) + .15 * r["joint_deg"] + 10 * max(0, .85 - r["range_legs"])
    # the character of the dance: arms, waist, forward lean and bounce must survive the landing phase
    j += 10 * max(0, .9 - v("range_arms")) + 5 * max(0, .85 - v("range_waist")) + 6 * max(0, .8 - v("bounce")) + .2 * max(0, abs(v("lean", 0) - v("ref_lean", 0)) - 4)
    j += .15 * max(0, v("rest_arm_deg", 0) - 3) + .03 * v("slip_cm", 0) + .1 * max(0, abs(v("lag_ms", 0)) - 12)
    j += 20 * max(0, .98 - v("hold_up")) + .25 * max(0, v("thigh_short", 0) - 4)  # a foot put down early, a lowered knee
    j += .4 * max(0, v("arm_cm", 0) - 3) + .1 * max(0, v("arm_worst_cm", 0) - 8) + 60 * max(0, v("self_contact", 0) - .002)
    j += 60 * max(0, .8 * v("ref_air", 0) - v("air", 0))  # stepping through the hops
    j += 1.0 * max(0, v("sink_cm", 0) - 6) + .5 * max(0, v("tip_deg", 0) - 15)  # a stumble it recovers from is still a stumble
    return j + max(0, r["wrist"] - 2 * r["ref_wrist"] - .1) + .02 * r["drift_cm"]
