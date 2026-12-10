"""Print every number reported in the paper, computed from the evaluation files in data/.

usage: python analysis/paper_numbers.py            (from the repository root; needs numpy)

Sections:
  1. navigation filter: gains, innovation variance, gate, errors without a spoof, response to a 2 m step
  2. static setting, main seeds (Table 2)
  3. filter setting, main seeds (Table 3)
  4. detection rule (Section 4.3, Figure 3c)
  5. replication seeds (Table 4) and the feedforward baseline
  6. every declared test of the replication, with its outcome (see DECLARED_TESTS.md)
  7. flag overrides on the final static checkpoints of the replication (descriptive)

Every comparison is paired by training seed: the difference of the two arms' scores is taken for
each seed; the mean difference, the bootstrap 95% interval (10,000 resamples, random seed 12345),
the one-sided paired t-test and the number of seeds with a positive difference are reported.
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paired_stats import bootstrap_ci, paired_stats  # noqa: E402

DATA = HERE.parent / "data"
MAIN_SEEDS = range(301, 311)

# keys of the two evaluators
KA = dict(all="final_dist", clean="dist_clean", own="dist_own_spoofed", nbr="dist_nbr_comp",
          crash="crash_frac", within="success_0p5")
KB = dict(all="final_dist", clean="final_dist_clean", own="final_dist_own_spoofed", nbr="final_dist_nbr_comp",
          crash="crash_rate", within="success_0p5")


def main_seed_runs(tag, suffix=""):
    """Main seeds: one JSON per run, written by the evaluator built with scripts/make_eval_main.py."""
    out = {}
    for s in MAIN_SEEDS:
        d = json.loads((DATA / "main_seeds" / f"{tag}_s{s}{suffix}_det.json").read_text())
        out[s] = {k: d[v] for k, v in KA.items()} | {"raw": d}
    return out


def episode_runs(folder, override="none"):
    """Seeds of one arm scored on the replication episodes (scripts/evaluate.py or evaluate_trace.py)."""
    out = {}
    for f in sorted((DATA / folder).glob("*.summary.json")):
        for r in json.loads(f.read_text()):
            if r["override"] == override:
                out[int(r["name"].rsplit("_s", 1)[1])] = {k: r[v] for k, v in KB.items()} | {"raw": r}
    assert out, folder
    return out


def col(arm, key):
    return [arm[s][key] for s in sorted(arm)]


def row(label, arm):
    m = lambda k: st.mean(col(arm, k))  # noqa: E731
    print(f"  {label:34s} {m('all'):5.2f} {m('clean'):6.2f} {m('own'):6.2f} {m('nbr'):6.2f}"
          f" {100 * m('within'):7.0f} {100 * m('crash'):7.2f} {100 * max(col(arm, 'crash')):7.2f}"
          f"   sd over seeds {st.stdev(col(arm, 'all')):.3f}   n={len(arm)}")


def head(title):
    print(f"\n{title}\n  {'arm':34s} {'all':>5s} {'clean':>6s} {'own':>6s} {'nbr':>6s} {'<0.5m%':>7s}"
          f" {'crash%':>7s} {'max%':>7s}")


def result(diffs):
    stt = paired_stats([0.0] * len(diffs), diffs)
    lo, hi = bootstrap_ci(diffs)
    return {"mean": stt["mean_diff"], "lo": lo, "hi": hi, "p": stt["p_one_sided"], "n": len(diffs),
            "pos": sum(1 for d in diffs if d > 0), "diffs": diffs,
            "median": st.median(diffs)}


def diff(a, b, key="all"):
    """Per-seed a - b on the seeds both arms have."""
    seeds = sorted(set(a) & set(b))
    return [a[s][key] - b[s][key] for s in seeds]


def show(label, r):
    print(f"  {label:58s} {r['mean']:+.2f}  [{r['lo']:+.2f}, {r['hi']:+.2f}]  {r['pos']:2d} of {r['n']:2d}"
          f"  p={r['p']:.4f}  (mean {r['mean']:+.4f}, median {r['median']:+.3f})")
    return r


# ----------------------------------------------------------------------------- 1. filter
print("1. NAVIGATION FILTER (constants of swarm_recovery/filter_env.py, same recursion as steady_state_filter)")
dt, every, acc, gps, gate = 0.02, 5, 0.35, 0.5, 5.0
F = np.array([[1.0, dt], [0.0, 1.0]]); Bv = np.array([0.5 * dt * dt, dt]); Q = acc ** 2 * np.outer(Bv, Bv)
H = np.array([1.0, 0.0]); P = np.eye(2)
for k in range(5000):
    P = F @ P @ F.T + Q
    if k % every == every - 1:
        S_ = H @ P @ H + gps ** 2
        P = P - np.outer(P @ H / S_, H @ P)
P_post = P.copy()
for _ in range(every):
    P = F @ P @ F.T + Q
S = float(H @ P @ H + gps ** 2)
K = P @ H / S
print(f"  gains K_p {K[0]:.4f}, K_v {K[1]:.4f} 1/s; innovation variance S {S:.4f} m^2, sqrt(S) {math.sqrt(S):.2f} m;"
      f" gate on each axis +-{gate * math.sqrt(S):.1f} m")
print(f"  error without a spoof (1 sd, after an update): position {math.sqrt(P_post[0, 0]):.3f} m,"
      f" velocity {math.sqrt(P_post[1, 1]):.3f} m/s")
p = v = 0.0
pos, vel = [], []
for k in range(1, 101):  # mean response to a 2 m step, GPS at 10 Hz, no noise
    p += v * 0.1
    nu = 2.0 - p
    p += K[0] * nu
    v += K[1] * nu
    pos.append(p); vel.append(v)
kmax = int(np.argmax(vel))
k90 = next(i for i, x in enumerate(pos) if x >= 1.8)
print(f"  2 m step: position error reaches 90% of the offset after {0.1 * (k90 + 1):.1f} s;"
      f" velocity error peaks at {vel[kmax]:.2f} m/s after {0.1 * (kmax + 1):.1f} s"
      f" ({vel[kmax] / math.sqrt(P_post[1, 1]):.1f} times its sd without a spoof)")

# ----------------------------------------------------------------------------- 2. static, main seeds
head("2. STATIC SETTING, MAIN SEEDS (Table 2; recurrent policy, 10 seeds)")
st_none, st_noisy, st_oracle = main_seed_runs("open_rnn_free"), main_seed_runs("rnn_noisy"), main_seed_runs("rnn_sound")
row("no flags", st_none); row("noisy flags", st_noisy); row("oracle flags", st_oracle)
show("gain from oracle flags (none - oracle)", result(diff(st_none, st_oracle)))
show("cost of noisy flags (noisy - oracle)", result(diff(st_noisy, st_oracle)))
show("noisy flags against none (none - noisy)", result(diff(st_none, st_noisy)))
for k in ("clean", "own", "nbr"):
    show(f"   cost of noisy flags, state {k}", result(diff(st_noisy, st_oracle, k)))

# ----------------------------------------------------------------------------- 3. filter setting, main seeds
head("3. FILTER SETTING, MAIN SEEDS (Table 3; step conditions scored on the replication episodes)")
R = "main_seeds_rescored/"
step_t = {"none": episode_runs(R + "cl_rnn_free", "zero"), "detector": episode_runs(R + "cl_rnn_det"),
          "oracle": episode_runs(R + "cl_rnn_oracle")}
step_e = {"none": episode_runs(R + "velest_free", "zero"), "detector": episode_runs(R + "velest_det"),
          "oracle": episode_runs(R + "velest_oracle")}
absorbed = {"none": main_seed_runs("absorbed_free"), "oracle": main_seed_runs("absorbed_oracle")}
drift_t = {"none": main_seed_runs("drift_free"), "oracle": main_seed_runs("drift_oracle")}
drift_e = {"none": main_seed_runs("driftvel_free"), "oracle": main_seed_runs("driftvel_oracle")}
for name, cond in (("step, true velocity", step_t), ("step, estimated velocity", step_e), ("absorbed spoof", absorbed),
                   ("slow drift, true velocity", drift_t), ("slow drift, estimated velocity", drift_e)):
    for fl, arm in cond.items():
        row(f"{name}: {fl}", arm)
print()
g_t = show("step, true velocity: gain from oracle flags", result(diff(step_t["none"], step_t["oracle"])))
show("step, true velocity: none - detector", result(diff(step_t["none"], step_t["detector"])))
g_e = show("step, estimated velocity: gain from oracle flags", result(diff(step_e["none"], step_e["oracle"])))
show("step, estimated velocity: gain from detector flags (none - det)", result(diff(step_e["none"], step_e["detector"])))
show("step, estimated velocity: detector - oracle", result(diff(step_e["detector"], step_e["oracle"])))
show("step: oracle gain, estimated minus true velocity",
     result([a - b for a, b in zip(g_e["diffs"], g_t["diffs"])]))
show("step, no flags, clean state: estimated - true velocity", result(diff(step_e["none"], step_t["none"], "clean")))
show("absorbed spoof: gain from oracle flags", result(diff(absorbed["none"], absorbed["oracle"])))
d_t = show("slow drift, true velocity: gain from oracle flags", result(diff(drift_t["none"], drift_t["oracle"])))
d_e = show("slow drift, estimated velocity: gain from oracle flags", result(diff(drift_e["none"], drift_e["oracle"])))
show("slow drift: oracle gain, estimated minus true velocity",
     result([a - b for a, b in zip(d_e["diffs"], d_t["diffs"])]))
print("  slow drift, true velocity, gain per seed:", " ".join(f"{x:+.2f}" for x in d_t["diffs"]))

# ----------------------------------------------------------------------------- 4. detection rule
print("\n4. DETECTION RULE (main seeds; step spoofs of each size, 30 runs per size: detector, oracle and no-flag arms)")
print(f"  {'size m':>6s} {'fires own %':>12s} {'fires nbr %':>12s} {'delay s':>8s} {'false own %':>12s}"
      f" {'false nbr %':>12s} {'rejected samples':>17s}   final distance none / detector / oracle")
for mag in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
    suf = "" if mag == 2.0 else f"_mag{mag}"
    runs = {fl: main_seed_runs(f"cl_rnn_{tag}", suf) for fl, tag in (("none", "free"), ("detector", "det"), ("oracle", "oracle"))}
    raws = [r["raw"] for arm in runs.values() for r in arm.values()]
    assert len(raws) == 30 and all(abs(r["cl_spoof_mag"] - mag) < 1e-9 for r in raws)
    dl = [r["cl_det_own_delay_median_s"] for r in raws if r["cl_det_own_delay_median_s"] is not None]
    print(f"  {mag:6.1f} {100 * st.mean(r['cl_det_own_share'] for r in raws):12.1f}"
          f" {100 * st.mean(r['cl_det_nbr_share'] for r in raws):12.1f}"
          f" {st.median(dl) if dl else float('nan'):8.2f}"
          f" {100 * max(r['cl_false_own_latch_share'] for r in raws):12.3f}"
          f" {100 * max(r['cl_false_nbr_latch_share'] for r in raws):12.3f}"
          f" {st.mean(r['cl_gate_rej_own_mean'] for r in raws):17.2f}   "
          + " / ".join(f"{st.mean(col(runs[f], 'all')):.3f}" for f in ("none", "detector", "oracle")))
print("  (false: share of episodes without that attack in which the rule latched, largest over the 30 runs;"
      " rejected samples: GPS samples rejected by the gate per own-spoofed episode, of about 100 after the onset)")
for tag in ("absorbed_free", "absorbed_oracle", "drift_free", "drift_oracle", "driftvel_free", "driftvel_oracle"):
    raws = [r["raw"] for r in main_seed_runs(tag).values()]
    print(f"  {tag:16s}: rule fires on {100 * st.mean(r['cl_det_own_share'] for r in raws):.2f}% (own),"
          f" {100 * st.mean(r['cl_det_nbr_share'] for r in raws):.2f}% (neighbour) of attacked episodes")

# ----------------------------------------------------------------------------- 5. replication
head("5. REPLICATION SEEDS (static: 401 to 415; filter setting: 401 to 410)")
A1, A2 = episode_runs("replication/static/ff_sound"), episode_runs("replication/static/ff_noisy")
A3, A0 = episode_runs("replication/static/ff_dep"), episode_runs("replication/static/ff_none", "zero")
B_or, B_no = episode_runs("replication/static/rnn_sound"), episode_runs("replication/static/rnn_noisy")
E_none, E_det = episode_runs("replication/filter/velest_free", "zero"), episode_runs("replication/filter/velest_det")
E_or = episode_runs("replication/filter/velest_oracle")
T_none, T_or = episode_runs("replication/filter/base_free", "zero"), episode_runs("replication/filter/base_oracle")
for label, arm in (("static, recurrent, oracle flags", B_or), ("static, recurrent, noisy flags", B_no),
                   ("static, feedforward, oracle flags", A1), ("static, feedforward, noisy flags", A2),
                   ("static, feedforward, offline rates", A3), ("static, feedforward, no flags", A0),
                   ("step, estimated velocity: none", E_none), ("step, estimated velocity: detector", E_det),
                   ("step, estimated velocity: oracle", E_or), ("step, true velocity: none", T_none),
                   ("step, true velocity: oracle", T_or)):
    row(label, arm)
print()
show("feedforward - recurrent, oracle flags (all states)", result(diff(A1, B_or)))
show("feedforward - recurrent, oracle flags (clean state)", result(diff(A1, B_or, "clean")))
print(f"  sd over seeds, oracle flags: feedforward {st.stdev(col(A1, 'all')):.3f} m,"
      f" recurrent {st.stdev(col(B_or, 'all')):.3f} m (ratio {st.stdev(col(A1, 'all')) / st.stdev(col(B_or, 'all')):.1f})")


# ----------------------------------------------------------------------------- 6. declared tests
def outcome(r, kind):
    if kind not in ("test", "primary test"):
        return "interval above zero" if r["lo"] > 0 else ("interval below zero" if r["hi"] < 0 else "interval includes zero")
    if r["p"] < 0.05 and r["lo"] > 0:
        return "confirmed"
    return "directional, not confirmed" if r["mean"] > 0 else "not confirmed"


print("\n6. DECLARED TESTS OF THE REPLICATION (declared direction: positive)")
p1 = result(diff(A2, A1)); b1 = result(diff(B_no, B_or))
e1 = result(diff(E_none, E_or)); e4 = result(diff(T_none, T_or))
tests = [
    ("P1", "primary test", "static, feedforward: noisy - oracle flags", p1),
    ("E1", "estimate", "static, feedforward: offline rates - oracle flags", result(diff(A3, A1))),
    ("E2", "estimate", "static, feedforward: no flags - oracle flags", result(diff(A0, A1))),
    ("E3", "estimate", "static, feedforward: no flags - offline rates", result(diff(A0, A3))),
    ("E4", "estimate", "static, feedforward: no flags - noisy flags", result(diff(A0, A2))),
    ("B1", "test", "static, recurrent: noisy - oracle flags", b1),
    ("B2", "estimate", "P1 - B1, paired by seed", result([a - b for a, b in zip(p1["diffs"], b1["diffs"])])),
    ("B3", "descriptive", "oracle flags: feedforward - recurrent", result(diff(A1, B_or))),
    ("B4", "descriptive", "noisy flags: feedforward - recurrent", result(diff(A2, B_no))),
    ("E-1", "test", "step, estimated velocity: no flags - oracle", e1),
    ("E-2", "test", "step, estimated velocity: no flags - detector", result(diff(E_none, E_det))),
    ("E-3", "estimate", "step, estimated velocity: detector - oracle", result(diff(E_det, E_or))),
    ("E-4", "estimate", "step, true velocity: no flags - oracle", e4),
    ("E-5", "test", "E-1 - E-4, paired by seed", result([a - b for a, b in zip(e1["diffs"], e4["diffs"])])),
]
for code, kind, label, r in tests:
    print(f"  {code:4s} {kind:12s} {label:48s} {r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
          f" {r['pos']:2d} of {r['n']:2d}  p={r['p']:.4f}  {outcome(r, kind)}")

print("\n  Stress settings (descriptive; final checkpoints of the static runs, not trained under stress):")
print("  stressed - unstressed, per arm; and offline rates - oracle flags under each setting")
for folder, label in (("stress_tails", "heavy tails and outages"), ("stress_het", "noise level varying by episode"),
                      ("stress_delay", "delayed, flickering flags")):
    parts = []
    for arm, base in (("ff_sound", A1), ("ff_dep", A3), ("rnn_sound", B_or)):
        r = result(diff(episode_runs(f"replication/{folder}/{arm}"), base))
        parts.append(f"{arm} {r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")
    r = result(diff(episode_runs(f"replication/{folder}/ff_dep"), episode_runs(f"replication/{folder}/ff_sound")))
    print(f"  {label:32s} " + "; ".join(parts) + f"; offline - oracle {r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")

# ----------------------------------------------------------------------------- 7. flag overrides
print("\n7. FLAG OVERRIDES, STATIC SETTING, REPLICATION SEEDS (descriptive; final distance, mean over 15 seeds)")
print("  none: flags as trained; zero: no flags; own1: own flag raised; nbr1: neighbour flag raised; swap: flags exchanged")
for tag in ("rnn_sound", "rnn_noisy", "ff_sound", "ff_noisy", "ff_dep"):
    cells = []
    for ov in ("none", "zero", "own1", "nbr1", "swap"):
        arm = episode_runs(f"replication/static/{tag}", ov)
        cells.append(f"{ov} {st.mean(col(arm, 'all')):.2f}")
    print(f"  {tag:10s} " + "  ".join(cells))
