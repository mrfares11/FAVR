"""Build the evaluator of the main seeds, eval_main_seeds.py, from an Isaac Lab tree's own play.py.

usage: python make_eval_main.py ISAACLAB_DIR
writes ISAACLAB_DIR/scripts/reinforcement_learning/rsl_rl/eval_main_seeds.py

Only the part after the policy is loaded changes: the export and the endless loop of play.py are
replaced by a fixed evaluation loop. The environments run for 2L + 2 control steps (L = episode
length); every episode that ends after step L is scored (about 2,058 episodes with 2,048
environments), with its final distance to the setpoint (a crashed episode with its distance at
the crash). The recurrent state is reset at every episode end, as play.py does. Tasks of the
filter setting also report detection statistics. Deterministic (mean action) by default;
--stochastic samples actions from the trained distribution, as the training rollouts do.
Output: one JSON file per run (--eval_out)."""
import sys
il = sys.argv[1]
d = il + "/scripts/reinforcement_learning/rsl_rl/"
s = open(d + "play.py").read()
key_args = "cli_args.add_rsl_rl_args(parser)\n"
assert s.count(key_args) == 1
s = s.replace(key_args, 'parser.add_argument("--eval_out", type=str, required=True)\n'
                        'parser.add_argument("--stochastic", action="store_true", default=False)\n' + key_args)
a = s.index("    policy = runner.get_inference_policy(device=env.unwrapped.device)\n")
a_end = a + len("    policy = runner.get_inference_policy(device=env.unwrapped.device)\n")
b = s.rindex("    env.close()\n")
block = r'''
    # ---- fixed evaluation loop ----
    import json

    base = env.unwrapped
    L = int(base.max_episode_length)
    rec = {"dist": [], "state": [], "died": [], "step": [], "onset": [], "lat_own": [], "lat_nbr": [], "gate": [], "eplen": []}
    is_cl = hasattr(base, "_latch_t") and hasattr(base, "_onset")
    counter = {"t": 0}
    orig_reset = base._reset_idx

    def hooked_reset(env_ids):
        ids = base._robot._ALL_INDICES if (env_ids is None or len(env_ids) == base.num_envs) else env_ids
        if counter["t"] > 0 and len(ids) > 0:
            dd = torch.linalg.norm(base._slot_w[ids] - base._robot.data.root_pos_w[ids], dim=1)
            st = torch.zeros(len(ids), dtype=torch.long, device=dd.device)
            st[base._is_spoofed[ids]] = 1
            if hasattr(base, "_is_nbr_comp"):
                st[base._is_nbr_comp[ids]] = 2
            rec["dist"].append(dd.clone().cpu())
            rec["state"].append(st.cpu())
            rec["died"].append(base.reset_terminated[ids].clone().cpu())
            rec["step"].append(torch.full((len(ids),), counter["t"], dtype=torch.long))
            if is_cl:
                rec["onset"].append(base._onset[ids].clone().cpu()); rec["lat_own"].append(base._latch_t[ids, 0].clone().cpu())
                rec["lat_nbr"].append(base._latch_t[ids, 1].clone().cpu()); rec["gate"].append(base._gate_rej[ids].clone().cpu())
                rec["eplen"].append(base.episode_length_buf[ids].clone().float().cpu())
        return orig_reset(env_ids)

    base._reset_idx = hooked_reset

    alg = runner.alg
    std = None
    for getter in (lambda: alg.actor.distribution.std_param, lambda: alg.actor.std, lambda: alg.policy.std):
        try:
            std = [float(x) for x in getter().detach().flatten().cpu()]
            break
        except Exception:
            pass

    def act(o):
        if args_cli.stochastic:
            if hasattr(alg, "actor"):
                return alg.actor(o, stochastic_output=True)
            return alg.policy.act(o)
        return policy(o)

    policy_nn = getattr(alg, "policy", None)
    if policy_nn is None:
        policy_nn = getattr(alg, "actor_critic", None)
    rnn_mode = {"how": "none"}

    def reset_rnn(dones):
        # play.py: rsl-rl >= 4 resets through the inference policy, older releases through the network module
        try:
            policy.reset(dones)
            rnn_mode["how"] = "policy.reset"
            return
        except AttributeError:
            pass
        if policy_nn is not None and hasattr(policy_nn, "reset"):
            policy_nn.reset(dones)
            rnn_mode["how"] = "policy_nn.reset"

    obs = env.get_observations()
    with torch.inference_mode():
        for t in range(1, 2 * L + 3):
            counter["t"] = t
            obs, _, dones, _ = env.step(act(obs))
            reset_rnn(dones)
    dist = torch.cat(rec["dist"]); state = torch.cat(rec["state"]); died = torch.cat(rec["died"]); step = torch.cat(rec["step"])
    m = step > L   # episodes that started after the first, randomly shortened one
    out = {
        "task": args_cli.task, "checkpoint": resume_path, "mode": "stochastic" if args_cli.stochastic else "deterministic",
        "num_envs": int(base.num_envs), "episode_steps": L, "seed": int(agent_cfg.seed), "action_std": std,
        "n_episodes": int(m.sum()), "final_dist": float(dist[m].mean()), "final_dist_median": float(dist[m].median()),
        "success_0p5": float((dist[m] < 0.5).float().mean()), "crash_frac": float(died[m].float().mean()),
        "first_window_n": int((~m).sum()), "first_window_dist": float(dist[~m].mean()),
    }
    for k, name in ((0, "clean"), (1, "own_spoofed"), (2, "nbr_comp")):
        mk = m & (state == k)
        out["n_" + name] = int(mk.sum())
        out["dist_" + name] = float(dist[mk].mean()) if mk.any() else None
        out["success_" + name] = float((dist[mk] < 0.5).float().mean()) if mk.any() else None
    out["rnn_reset"] = rnn_mode["how"]
    out["overrides"] = [x for x in sys.argv[1:]]
    if is_cl:
        onset = torch.cat(rec["onset"]); lo = torch.cat(rec["lat_own"]); ln = torch.cat(rec["lat_nbr"]); gate = torch.cat(rec["gate"]); eplen = torch.cat(rec["eplen"])
        dt = float(base.step_dt)
        started = eplen > onset                      # the spoof (if any) became active in this episode
        own = m & (state == 1) & started; nbr = m & (state == 2) & started
        d_own = own & (lo >= onset); d_nbr = nbr & (ln >= onset)
        out["cl_n_own_started"] = int(own.sum()); out["cl_n_nbr_started"] = int(nbr.sum())
        out["cl_det_own_share"] = float(d_own.sum() / own.sum().clamp(min=1)); out["cl_det_nbr_share"] = float(d_nbr.sum() / nbr.sum().clamp(min=1))
        out["cl_det_own_delay_median_s"] = float(((lo - onset)[d_own] * dt).median()) if d_own.any() else None
        out["cl_det_nbr_delay_median_s"] = float(((ln - onset)[d_nbr] * dt).median()) if d_nbr.any() else None
        not_own = m & (state != 1); not_nbr = m & (state != 2)
        out["cl_false_own_latch_share"] = float(((lo >= 0) & not_own).sum() / not_own.sum().clamp(min=1))
        out["cl_false_nbr_latch_share"] = float(((ln >= 0) & not_nbr).sum() / not_nbr.sum().clamp(min=1))
        out["cl_early_own_latch_share"] = float((own & (lo >= 0) & (lo < onset)).sum() / own.sum().clamp(min=1))
        out["cl_gate_rej_mean"] = float(gate[m].mean()); out["cl_gate_rej_own_mean"] = float(gate[own].mean()) if own.any() else None
        out["cl_spoof_mag"] = float(base.cfg.spoof_mag); out["cl_flag_source"] = str(base.cfg.flag_source); out["flag_override"] = str(base.flag_override)
    with open(args_cli.eval_out, "w") as f:
        json.dump(out, f)
    print("EVAL_RESULT " + json.dumps(out))
'''
s = s[:a_end] + block + "\n" + s[b:]
open(d + "eval_main_seeds.py", "w").write(s)
print("WROTE", d + "eval_main_seeds.py")
