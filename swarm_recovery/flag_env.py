# Static setting: the spoof is present from the start of the episode and the flags are drawn
# once per episode (oracle flags, or flags with errors at fixed rates).
#
# Every task shares the hash-drawn world states, offsets and flag errors of CompNbrPairedEnv:
# for a given seed, the k-th episode of environment i has the same world state, offset
# directions and flag errors under every flag condition. Per-step neighbour noise comes from a
# dedicated generator, so evaluation episodes are identical across checkpoints and flag
# overrides. This class also writes the per-episode records (ev_*) read by scripts/evaluate.py.
#
# input_mode selects what the policy observes after the 9 dynamics features
# [lin_vel_b, ang_vel_b, projected_gravity_b]. The paper uses "flags" only:
#   flags       e_own, e_nbr, d_own, d_nbr              (17 values)
#   own         e_own                                   (12 values)
#   nbr         e_nbr                                   (12 values)
#   avg         (e_own + e_nbr) / 2                     (12 values)
#   route_true  e_nbr if own receiver spoofed else e_own (12 values)
#   route_flag  e_nbr if d_own is raised else e_own     (12 values)
#   truth       s - p, the true setpoint error          (12 values)
# flag_override replaces the flags the policy sees: none, zero (no flags), own1, nbr1, swap.
from __future__ import annotations

import math

import torch

from isaaclab.utils import configclass

from .compromisable_neighbor_env import CompNbrPairedEnv, CompNbrPairedEnvCfg

INPUT_MODES = ("flags", "own", "nbr", "avg", "route_true", "route_flag", "truth")
FLAG_OVERRIDES = ("none", "zero", "own1", "nbr1", "swap")


@configclass
class FlagEnvCfg(CompNbrPairedEnvCfg):
    observation_space = 17
    input_mode: str = "flags"

    # flag error rates (per channel, drawn once per episode); no errors by default (oracle flags)
    own_fp = 0.0
    own_fn = 0.0
    nbr_fp = 0.0
    nbr_fn = 0.0

    # noise of the neighbour's reference: "gauss" (used in the paper) or "t3" (Student t, df = 3,
    # rescaled to the same standard deviation, neighbor_noise = 0.15 m)
    nbr_noise_model: str = "gauss"
    # two-state outage chain: per-step probability that an outage starts / ends.
    # During an outage the neighbour reference is frozen at its last value.
    nbr_outage_start: float = 0.0
    nbr_outage_end: float = 1.0
    # heteroscedastic neighbour: per-episode sigma ~ LogUniform(lo, hi) when hi > 0
    nbr_sigma_lo: float = 0.0
    nbr_sigma_hi: float = 0.0

    # delayed and flickering flag: a raised flag stays at 0 for a per-episode delay
    # ~ U(0, flag_delay_max_s), then reads 0 on each step with probability flag_flicker
    flag_delay_max_s: float = 0.0
    flag_flicker: float = 0.0

    # privileged critic: the critic also sees the true slot error and the world-state one-hot
    privileged_critic: bool = False

    # evaluation controls (set by scripts/evaluate.py)
    eval_mode: bool = False
    eval_hash_seed: int = 777777
    flag_override: str = "none"
    tail_steps: int = 100  # last 2 s at 50 Hz control


# ---- static setting: oracle flags and flags with 15% errors ----
@configclass
class FlagsSoundCfg(FlagEnvCfg):
    input_mode = "flags"


@configclass
class FlagsNoisyCfg(FlagEnvCfg):
    input_mode = "flags"
    own_fp = 0.15
    own_fn = 0.15
    nbr_fp = 0.15
    nbr_fn = 0.15


# ---- flag errors at the rates of an offline detection study, drawn once per episode ----
DEPLOYED = dict(own_fp=0.0, own_fn=0.018, nbr_fp=0.05, nbr_fn=0.0)


@configclass
class FlagsDepCfg(FlagEnvCfg):
    input_mode = "flags"
    own_fp = DEPLOYED["own_fp"]
    own_fn = DEPLOYED["own_fn"]
    nbr_fp = DEPLOYED["nbr_fp"]
    nbr_fn = DEPLOYED["nbr_fn"]


class FlagEnv(CompNbrPairedEnv):
    cfg: FlagEnvCfg

    def __init__(self, cfg: FlagEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        if cfg.input_mode not in INPUT_MODES:
            raise ValueError(f"unknown input_mode {cfg.input_mode}")
        if cfg.flag_override not in FLAG_OVERRIDES:
            raise ValueError(f"unknown flag_override {cfg.flag_override}")
        if cfg.nbr_noise_model not in ("gauss", "t3"):
            raise ValueError(f"unknown nbr_noise_model {cfg.nbr_noise_model}")
        n, dev = self.num_envs, self.device
        if cfg.eval_mode:
            self._pair_base = int(cfg.eval_hash_seed) % (2**31)
        self._gen = torch.Generator(device=dev)
        self._gen.manual_seed(self._pair_base + 1)
        self.flag_override = cfg.flag_override

        self._nbr_meas = torch.zeros(n, 3, device=dev)
        self._outage = torch.zeros(n, dtype=torch.bool, device=dev)
        self._just_reset = torch.ones(n, dtype=torch.bool, device=dev)
        self._tail_sum = torch.zeros(n, device=dev)
        self._tail_cnt = torch.zeros(n, device=dev)
        self._out_steps = torch.zeros(n, device=dev)
        self._obs_steps = torch.zeros(n, device=dev)
        self._nbr_sigma = torch.full((n,), float(cfg.neighbor_noise), device=dev)
        self._delay_own = torch.zeros(n, device=dev)
        self._delay_nbr = torch.zeros(n, device=dev)

        # per-episode records, written when an episode ends (read by the evaluation script)
        self.ev_final_dist = torch.zeros(n, device=dev)
        self.ev_tail_dist = torch.zeros(n, device=dev)
        self.ev_crash = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ev_state = torch.zeros(n, dtype=torch.long, device=dev)  # 0 clean, 1 own, 2 nbr
        self.ev_flags = torch.zeros(n, 2, device=dev)  # reported [d_own, d_nbr] (before override)
        self.ev_disp = torch.zeros(n, 2, device=dev)  # final horizontal displacement p - s
        self.ev_own_off = torch.zeros(n, 2, device=dev)
        self.ev_nbr_off = torch.zeros(n, 2, device=dev)
        self.ev_outage_frac = torch.zeros(n, device=dev)

    # ---------------------------------------------------------------- evaluation API
    def prepare_eval(self, override: str = "none"):
        """Rewind every stream so the next reset() replays identical evaluation episodes."""
        if override not in FLAG_OVERRIDES:
            raise ValueError(f"unknown flag_override {override}")
        self.flag_override = override
        self._pair_base = int(self.cfg.eval_hash_seed) % (2**31)
        self._ep_count.zero_()
        self._gen.manual_seed(self._pair_base + 1)

    # ---------------------------------------------------------------- neighbour model
    def _nbr_noise(self) -> torch.Tensor:
        n = self.num_envs
        z = torch.randn((n, 3), generator=self._gen, device=self.device)
        if self.cfg.nbr_noise_model == "t3":
            chi = torch.randn((n, 3, 3), generator=self._gen, device=self.device).square().sum(-1) / 3.0
            z = z / torch.sqrt(chi) / (3.0**0.5)  # Student-t df=3 has variance 3; rescale to 1
        return z * self._nbr_sigma.unsqueeze(-1)

    def _neighbour_reference(self, pos_true: torch.Tensor) -> torch.Tensor:
        fresh = pos_true + self._nbr_off + self._nbr_noise()
        if self.cfg.nbr_outage_start > 0.0:
            u = torch.rand(self.num_envs, generator=self._gen, device=self.device)
            start = (~self._outage) & (~self._just_reset) & (u < self.cfg.nbr_outage_start)
            end = self._outage & (u < self.cfg.nbr_outage_end)
            self._outage = (self._outage | start) & ~end
            self._nbr_meas = torch.where(self._outage.unsqueeze(-1), self._nbr_meas, fresh)
        else:
            self._nbr_meas = fresh
        self._just_reset[:] = False
        self._obs_steps += 1.0
        self._out_steps += self._outage.float()
        return self._nbr_meas

    # ---------------------------------------------------------------- observations
    def _get_observations(self) -> dict:
        pos_true = self._robot.data.root_pos_w
        err_own = self._slot_w - (pos_true + self._spoof_off)
        err_nbr = self._slot_w - self._neighbour_reference(pos_true)
        if not self.cfg.use_neighbor:
            err_nbr = torch.zeros_like(err_nbr)

        d_own = self._flag_own.clone()
        d_nbr = self._flag_nbr.clone()
        if self.cfg.flag_delay_max_s > 0.0 or self.cfg.flag_flicker > 0.0:
            t = self.episode_length_buf.float()
            d_own = d_own * (t >= self._delay_own).float()
            d_nbr = d_nbr * (t >= self._delay_nbr).float()
            if self.cfg.flag_flicker > 0.0:
                fl = torch.rand((self.num_envs, 2), generator=self._gen, device=self.device) < self.cfg.flag_flicker
                d_own = d_own * (~fl[:, 0]).float()
                d_nbr = d_nbr * (~fl[:, 1]).float()
        ov = self.flag_override
        if ov == "zero":
            d_own.zero_()
            d_nbr.zero_()
        elif ov == "own1":
            d_own.fill_(1.0)
            d_nbr.zero_()
        elif ov == "nbr1":
            d_own.zero_()
            d_nbr.fill_(1.0)
        elif ov == "swap":
            d_own, d_nbr = d_nbr, d_own

        mode = self.cfg.input_mode
        if mode == "flags":
            tail = [err_own, err_nbr, d_own.unsqueeze(-1), d_nbr.unsqueeze(-1)]
        elif mode == "own":
            tail = [err_own]
        elif mode == "nbr":
            tail = [err_nbr]
        elif mode == "avg":
            tail = [0.5 * (err_own + err_nbr)]
        elif mode == "route_true":
            tail = [torch.where(self._is_spoofed.unsqueeze(-1), err_nbr, err_own)]
        elif mode == "route_flag":
            tail = [torch.where(d_own.bool().unsqueeze(-1), err_nbr, err_own)]
        else:  # truth
            tail = [self._slot_w - pos_true]

        obs = torch.cat(
            [
                self._robot.data.root_lin_vel_b,
                self._robot.data.root_ang_vel_b,
                self._robot.data.projected_gravity_b,
                *tail,
            ],
            dim=-1,
        )
        out = {"policy": obs}
        if self.cfg.privileged_critic:
            onehot = torch.zeros(self.num_envs, 3, device=self.device)
            onehot[:, 0] = 1.0
            onehot[self._is_spoofed, 0] = 0.0
            onehot[self._is_spoofed, 1] = 1.0
            onehot[self._is_nbr_comp, 0] = 0.0
            onehot[self._is_nbr_comp, 2] = 1.0
            out["critic"] = torch.cat([obs, self._slot_w - pos_true, onehot], dim=-1)
        return out

    # ---------------------------------------------------------------- dones / resets
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        died, time_out = super()._get_dones()
        dist = torch.linalg.norm(self._slot_w - self._robot.data.root_pos_w, dim=1)
        in_tail = self.episode_length_buf >= (self.max_episode_length - self.cfg.tail_steps)
        self._tail_sum += torch.where(in_tail, dist, torch.zeros_like(dist))
        self._tail_cnt += in_tail.float()
        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            ids = self._robot._ALL_INDICES
        else:
            ids = env_ids

        # record the episode that is ending, before the parent classes redraw its state
        disp = self._robot.data.root_pos_w[ids] - self._slot_w[ids]
        final = torch.linalg.norm(disp, dim=1)
        cnt = self._tail_cnt[ids]
        self.ev_final_dist[ids] = final
        self.ev_tail_dist[ids] = torch.where(cnt > 0, self._tail_sum[ids] / cnt.clamp(min=1.0), final)
        self.ev_crash[ids] = self.reset_terminated[ids]
        state = torch.zeros(len(ids), dtype=torch.long, device=self.device)
        state[self._is_spoofed[ids]] = 1
        state[self._is_nbr_comp[ids]] = 2
        self.ev_state[ids] = state
        self.ev_flags[ids, 0] = self._flag_own[ids]
        self.ev_flags[ids, 1] = self._flag_nbr[ids]
        self.ev_disp[ids] = disp[:, :2]
        self.ev_own_off[ids] = self._spoof_off[ids, :2]
        self.ev_nbr_off[ids] = self._nbr_off[ids, :2]
        self.ev_outage_frac[ids] = self._out_steps[ids] / self._obs_steps[ids].clamp(min=1.0)
        crash_frac = self.reset_terminated[ids].float().mean().item()

        super()._reset_idx(env_ids)
        self.extras["log"]["Metrics/crash_frac"] = crash_frac

        self._tail_sum[ids] = 0.0
        self._tail_cnt[ids] = 0.0
        self._out_steps[ids] = 0.0
        self._obs_steps[ids] = 0.0
        self._outage[ids] = False
        self._just_reset[ids] = True
        if self.cfg.nbr_sigma_hi > 0.0:
            lo, hi = math.log(self.cfg.nbr_sigma_lo), math.log(self.cfg.nbr_sigma_hi)
            self._nbr_sigma[ids] = torch.exp(lo + (hi - lo) * self._hash_u(ids, 10).float())
        if self.cfg.flag_delay_max_s > 0.0:
            steps = self.cfg.flag_delay_max_s / self.step_dt
            self._delay_own[ids] = torch.floor(self._hash_u(ids, 8).float() * steps)
            self._delay_nbr[ids] = torch.floor(self._hash_u(ids, 9).float() * steps)
        if self.cfg.eval_mode and len(ids) == self.num_envs:
            # evaluation: every env starts a full-length first episode at t = 0
            self.episode_length_buf[:] = 0
