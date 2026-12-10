# Evaluation data

Every number in the paper is computed from these files by `analysis/paper_numbers.py`. The files are those written by the evaluators; only the `checkpoint` field was shortened to the run and file name.

## Names of the arms

A file or folder name starts with the tag of the arm, followed by `_s` and the training seed.

| Tag | Setting and policy | Flags |
|---|---|---|
| `rnn_sound` | static, recurrent | oracle |
| `rnn_noisy` | static, recurrent | 15% errors |
| `open_rnn_free` | static, recurrent | none |
| `ff_sound` | static, feedforward | oracle |
| `ff_noisy` | static, feedforward | 15% errors |
| `ff_dep` | static, feedforward | rates of an offline detection study |
| `ff_none` | static, feedforward | none |
| `cl_rnn_det`, `cl_rnn_free`, `cl_rnn_oracle` | filter, step spoof, true velocity | detector, none, oracle |
| `base_free`, `base_oracle` | filter, step spoof, true velocity | none, oracle |
| `velest_det`, `velest_free`, `velest_oracle` | filter, step spoof, estimated velocity | detector, none, oracle |
| `absorbed_free`, `absorbed_oracle` | filter, spoof absorbed before the start, true velocity | none, oracle |
| `drift_free`, `drift_oracle` | filter, slow drift, true velocity | none, oracle |
| `driftvel_free`, `driftvel_oracle` | filter, slow drift, estimated velocity | none, oracle |

`runs/train_main_seeds.txt` and `runs/train_replication.txt` give the task and the overrides of every tag.

## Folders

| Folder | Seeds | Evaluator | Arms |
|---|---|---|---|
| `main_seeds/` | 301 to 310 | built by `scripts/make_eval_main.py` | static recurrent arms, all filter arms of the main seeds |
| `main_seeds_rescored/` | 301 to 310 | `scripts/evaluate_trace.py` | step conditions of the main seeds on the fixed evaluation episodes |
| `replication/static/` | 401 to 415 | `scripts/evaluate.py` | `rnn_*`, `ff_*` |
| `replication/filter/` | 401 to 410 | `scripts/evaluate_trace.py` | `velest_*`, `base_*` |
| `replication/stress_tails/`, `stress_het/`, `stress_delay/` | 401 to 415 | `scripts/evaluate.py` | `ff_sound`, `ff_dep`, `rnn_sound` under stress settings |

The step conditions of the main seeds appear twice. The paper reports them from `main_seeds_rescored/`, on the same evaluation episodes as the replication, and uses the files in `main_seeds/` for the detector statistics, including the evaluations at other spoof sizes. The stress settings are heavy tailed noise with outages of the neighbour's reference, a noise level that varies by episode, and delayed, flickering flags ([DECLARED_TESTS.md](../DECLARED_TESTS.md)); the paper does not discuss them.

## Files of `main_seeds/`

One JSON file per run, `TAG_sSEED_det.json`, and for the step runs with the true velocity also one per spoof size, `TAG_sSEED_magSIZE_det.json`. The main fields:

| Field | Meaning |
|---|---|
| `n_episodes` | scored episodes (those that end after the first episode length) |
| `final_dist`, `final_dist_median` | final distance to the true setpoint in metres, mean and median |
| `dist_clean`, `dist_own_spoofed`, `dist_nbr_comp` | mean final distance by world state |
| `success_0p5` | share of episodes that end within 0.5 m of the setpoint |
| `crash_frac` | share of episodes that end in a crash |
| `cl_det_own_share`, `cl_det_nbr_share` | share of attacked episodes in which the rule latched after the onset, by channel |
| `cl_det_own_delay_median_s` | median delay from onset to latch, seconds |
| `cl_false_own_latch_share`, `cl_false_nbr_latch_share` | share of episodes without that attack in which the rule latched |
| `cl_gate_rej_own_mean` | GPS samples rejected by the filter's gate per own-spoofed episode |
| `cl_spoof_mag`, `cl_flag_source`, `flag_override`, `overrides` | settings of the evaluation |

## Files of the other folders

Each arm folder holds `TASK.summary.json`, with one record per seed and flag override, and one `.npz` file per seed and override, `TAG_sSEED__OVERRIDE.npz`. The overrides are `none` (flags as trained), `zero` (no flags), `own1`, `nbr1` (one flag held raised) and `swap` (the two flags exchanged). The no-flag arms are evaluated with `zero`, as they were trained.

The `.npz` files hold one entry per environment; only entries with `recorded` true are episodes.

| Array | Meaning |
|---|---|
| `final_dist` | final distance to the true setpoint, metres |
| `tail_dist` | mean distance over the last 2 s of the episode |
| `crash` | the episode ended in a crash |
| `state` | world state: 0 clean, 1 own receiver spoofed, 2 neighbour compromised |
| `flags` | static setting: flags drawn for the episode, own and neighbour, before any override; filter setting: the true attack indicators |
| `disp`, `own_off`, `nbr_off` | final horizontal displacement from the setpoint and the two offsets, metres |
| `outage_frac` | share of steps with an outage of the neighbour's reference |
| `onset`, `latch_own`, `latch_nbr` | filter setting: control step of the spoof onset and of the latch on each channel (-1 if none) |
| `gate_rej` | filter setting: GPS samples rejected by the gate |
| `deliv_t`, `deliv_steps`, `deliv_last` | filter setting: first step at which the flag delivered to the policy is 1, steps at 1, last value |
