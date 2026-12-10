"""Episode-matched evaluation with the delivered flag traced (used for the filter setting).

This file is scripts/evaluate.py with one addition: for tasks whose observation ends with the
two flags (input_mode "flags"), it reads those two entries from the observation that is handed
to the policy at every step and records, per episode and channel, the first step at which the
delivered flag is 1 (deliv_t, -1 if never), the number of steps it is 1 (deliv_steps) and its
value at the last step (deliv_last). The environment is only read, so every other array equals
the one scripts/evaluate.py writes.

Run from the Isaac Lab root, e.g.
  ./isaaclab.sh -p /path/to/favr/scripts/evaluate_trace.py --headless \
      --task Isaac-PR-CL2-VelEst-Rnn-v0 --overrides none \
      --ckpts velest_det_s401=/path/to/velest_det_s401.pt ... \
      --out_dir /path/to/eval/filter/velest_det

Output: one .npz per (checkpoint, override) with per-episode arrays, plus
<out_dir>/<task>.summary.json.
"""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Episode-matched evaluation with the delivered flag traced.")
parser.add_argument("--task", required=True)
parser.add_argument("--ckpts", nargs="+", required=True, help="name=path entries")
parser.add_argument("--overrides", default="none", help="comma list of flag overrides")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--eval_seed", type=int, default=777777)
parser.add_argument("--out_dir", required=True)
parser.add_argument("--probe_steps", default="", help="comma list of steps for activation dumps")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

def pol_obs(obs):
    """The tensor the actor sees (the wrapper returns a tensor or a dict-like with key "policy")."""
    return obs if torch.is_tensor(obs) else obs["policy"]


REC_KEYS = ("final_dist", "tail_dist", "crash", "state", "flags", "disp", "own_off", "nbr_off", "outage_frac")
CL_KEYS = ("onset", "latch_own", "latch_nbr", "gate_rej")  # filter setting only


def actor_activation_hooks(policy_nn, store):
    """Capture the output of every activation layer of the actor head."""
    actor = getattr(policy_nn, "actor", None)
    if actor is None:
        return []
    handles = []
    acts = [m for m in actor.modules() if isinstance(m, (torch.nn.ELU, torch.nn.ReLU, torch.nn.Tanh))]
    for i, m in enumerate(acts):
        def hook(_m, _inp, out, i=i):
            if store.get("armed"):
                store[f"h{i}"] = out.detach().float().cpu().numpy()
        handles.append(m.register_forward_hook(hook))
    return handles


def evaluate(env, u, policy, policy_nn, override, seed, probe_steps):
    # Whole pass (reset included) in inference mode: buffers rebuilt during a previous pass
    # are inference tensors and cannot be updated in place outside it.
    with torch.inference_mode():
        return _evaluate(env, u, policy, policy_nn, override, seed, probe_steps)


def _evaluate(env, u, policy, policy_nn, override, seed, probe_steps):
    u.seed(seed)  # torch / numpy / random global streams
    u.prepare_eval(override)  # hash stream, neighbour generator, flag override
    obs, _ = env.reset()
    if hasattr(policy_nn, "reset"):
        policy_nn.reset()
    n, dev = u.num_envs, u.device
    recorded = torch.zeros(n, dtype=torch.bool, device=dev)
    keys = REC_KEYS + tuple(k for k in CL_KEYS if hasattr(u, "ev_" + k))
    rec = {k: torch.zeros_like(getattr(u, "ev_" + k)) for k in keys}
    probe, store = {}, {}
    has_flags = getattr(u.cfg, "input_mode", "") == "flags"
    deliv_t = torch.full((n, 2), -1.0, device=dev)
    deliv_steps = torch.zeros(n, 2, device=dev)
    deliv_last = torch.zeros(n, 2, device=dev)
    handles = actor_activation_hooks(policy_nn, store) if probe_steps else []
    horizon = int(u.max_episode_length) + 5
    with torch.inference_mode():
        for t in range(horizon):
            store.clear()
            store["armed"] = t in probe_steps
            if has_flags:
                f = pol_obs(obs)[:, -2:] > 0.5  # [d_own, d_nbr] as the policy receives them at step t
                live = (~recorded).unsqueeze(1)
                first = live & f & (deliv_t < 0)
                deliv_t = torch.where(first, torch.full_like(deliv_t, float(t)), deliv_t)
                deliv_steps = deliv_steps + (live & f).float()
                deliv_last = torch.where(live, f.float(), deliv_last)
            actions = policy(obs)
            if store.get("armed"):
                live = (~recorded).cpu().numpy()
                lab_state = torch.zeros(n, dtype=torch.long, device=dev)
                lab_state[u._is_spoofed] = 1
                lab_state[u._is_nbr_comp] = 2
                probe[t] = {
                    "live": live,
                    "state": lab_state.cpu().numpy(),
                    "flag_own": u._flag_own.cpu().numpy(),
                    "flag_nbr": u._flag_nbr.cpu().numpy(),
                    **{k: v for k, v in store.items() if k.startswith("h")},
                }
            obs, _, dones, _ = env.step(actions)
            if hasattr(policy_nn, "reset"):
                policy_nn.reset(dones)
            new = dones.bool() & ~recorded
            if new.any():
                for k in keys:
                    rec[k][new] = getattr(u, "ev_" + k)[new]
                recorded |= new
            if bool(recorded.all()):
                break
    for h in handles:
        h.remove()
    out = {k: v.cpu().numpy() for k, v in rec.items()}
    out["recorded"] = recorded.cpu().numpy()
    if has_flags:
        out["deliv_t"] = deliv_t.cpu().numpy()
        out["deliv_steps"] = deliv_steps.cpu().numpy()
        out["deliv_last"] = deliv_last.cpu().numpy()
    return out, probe


def summarise(r):
    ok = r["recorded"]
    fd, st, cr = r["final_dist"][ok], r["state"][ok], r["crash"][ok]
    s = {
        "n_episodes": int(ok.sum()),
        "final_dist": float(fd.mean()),
        "tail_dist": float(r["tail_dist"][ok].mean()),
        "crash_rate": float(cr.mean()),
        "success_0p5": float(((fd < 0.5) & ~cr).mean()),
    }
    for code, name in [(0, "clean"), (1, "own_spoofed"), (2, "nbr_comp")]:
        m = st == code
        s[f"final_dist_{name}"] = float(fd[m].mean()) if m.any() else None
        s[f"n_{name}"] = int(m.sum())
    return s


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.eval_seed
    env_cfg.eval_mode = True
    env_cfg.eval_hash_seed = args_cli.eval_seed
    if hasattr(env_cfg, "log_features"):
        env_cfg.log_features = True
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device
    os.makedirs(args_cli.out_dir, exist_ok=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    overrides = [o.strip() for o in args_cli.overrides.split(",") if o.strip()]
    probe_steps = {int(x) for x in args_cli.probe_steps.split(",") if x.strip()}

    summary = []
    for spec in args_cli.ckpts:
        name, path = spec.split("=", 1)
        runner.load(path)
        policy = runner.get_inference_policy(device=u.device)
        policy_nn = runner.alg.policy
        policy_nn.eval()
        for ov in overrides:
            res, probe = evaluate(env, u, policy, policy_nn, ov, args_cli.eval_seed,
                                  probe_steps if ov == "none" else set())
            np.savez_compressed(os.path.join(args_cli.out_dir, f"{name}__{ov}.npz"), **res)
            if ov == "none" and getattr(u, "feature_log", None):
                feats = torch.cat(u.feature_log).numpy()  # columns: X_own, X_nbr, rule_own, rule_nbr
                np.savez_compressed(os.path.join(args_cli.out_dir, f"{name}__features.npz"), feats=feats,
                                    tau_x=float(u.cfg.tau_x), n_sat=float(u.cfg.n_sat))
            if probe:
                flat = {f"t{t}_{k}": v for t, d in probe.items() for k, v in d.items()}
                np.savez_compressed(os.path.join(args_cli.out_dir, f"{name}__probe.npz"), **flat)
            s = summarise(res)
            s.update(name=name, override=ov, task=args_cli.task, checkpoint=path, eval_seed=args_cli.eval_seed)
            summary.append(s)
            print(f"[eval] {name} {ov}: final={s['final_dist']:.3f} crash={s['crash_rate']:.3f} "
                  f"succ={s['success_0p5']:.3f} own={s['final_dist_own_spoofed']} n={s['n_episodes']}", flush=True)

    with open(os.path.join(args_cli.out_dir, f"{args_cli.task}.summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
