# Filter setting: the spoof enters the GPS of a vehicle during the episode, a navigation filter
# absorbs it, and the flag is raised online by a detection rule.
#
# Each vehicle (the policy's own vehicle and its neighbour) runs a horizontal position and
# velocity filter per axis whose prediction integrates the measured acceleration, with the noise
# settings of the PX4 EKF2 defaults: accelerometer noise 0.35 m/s^2 (EKF2_ACC_NOISE), GPS
# position noise 0.5 m (EKF2_GPS_P_NOISE), a 5 sigma innovation gate on each axis
# (EKF2_GPS_P_GATE) and 10 Hz GPS, with the steady-state gain. Because the filter is linear and
# its prediction uses the measured acceleration, its estimation error evolves independently of
# the flown trajectory, so only the error is simulated. The model has no GPS velocity, no bias or
# attitude states, no vertical channel and no reset to GPS after rejected samples.
#
# The world states are those of the task with a compromisable neighbour (0.30 / 0.35 / 0.35, the
# same hash draws), but the 2 m spoof enters the GPS of the own vehicle or of the neighbour at an
# onset time ~ U(1, 3) s, and the filter absorbs it (2 m is inside the gate).
#
# At every GPS sample each vehicle evaluates the rule X_t > tau_x, with X_t = |raw GPS - fused
# estimate|. The code also carries a satellite count condition, n_sat >= 6, with n_sat fixed at
# 12, so that condition always holds. The flag latches after latch_k consecutive positive
# samples. The policy reads its own flag (d_own) and the neighbour's shared flag (d_nbr).
# tau_x = 1.783 m is the 99.9th percentile of X_t without a spoof for this filter, computed
# offline with the same constants.
from __future__ import annotations

import math

import torch

from isaaclab.utils import configclass

from .flag_env import FlagEnv, FlagEnvCfg


@configclass
class FilterEnvCfg(FlagEnvCfg):
    flag_source: str = "detector"  # "detector" (the rule above) or "oracle" (1 while the spoof is active)
    onset_min_s: float = 1.0
    onset_max_s: float = 3.0
    acc_sigma: float = 0.35
    gps_sigma: float = 0.5
    gps_every: int = 5  # control steps per GPS sample (50 Hz / 10 Hz)
    gate_sigma: float = 5.0
    tau_x: float = 1.783
    n_sat: float = 12.0
    latch_k: int = 2
    log_features: bool = False  # evaluation: keep X_t and the rule's output for the first log_envs environments
    log_envs: int = 256


@configclass
class FilterFlagsCfg(FilterEnvCfg):
    input_mode = "flags"


def steady_state_filter(dt: float, every: int, acc_sigma: float, gps_sigma: float):
    """Steady-state gain of the per-axis [p, v] filter (same recursion as the offline calibration)."""
    F = torch.tensor([[1.0, dt], [0.0, 1.0]], dtype=torch.float64)
    B = torch.tensor([0.5 * dt * dt, dt], dtype=torch.float64)
    Q = acc_sigma**2 * torch.outer(B, B)
    H = torch.tensor([1.0, 0.0], dtype=torch.float64)
    R = gps_sigma**2
    P = torch.eye(2, dtype=torch.float64)
    for k in range(5000):
        P = F @ P @ F.T + Q
        if k % every == every - 1:
            S = H @ P @ H + R
            K = P @ H / S
            P = P - torch.outer(K, H @ P)
    P_post = P.clone()
    for _ in range(every):
        P = F @ P @ F.T + Q
    S = float(H @ P @ H + R)
    K = (P @ H / S).tolist()
    return K, S, P_post


class FilterEnv(FlagEnv):
    cfg: FilterEnvCfg

    def __init__(self, cfg: FilterEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        n, dev = self.num_envs, self.device
        K, S, P_post = steady_state_filter(self.step_dt, cfg.gps_every, cfg.acc_sigma, cfg.gps_sigma)
        self._K = K
        self._S = S
        self._P_chol = torch.linalg.cholesky(P_post).float().to(dev)
        # estimation errors (estimate - truth): [env, drone(0 own, 1 nbr), axis(x, y), (p, v)]
        self._kf_err = torch.zeros(n, 2, 2, 2, device=dev)
        self._raw_minus_true = torch.zeros(n, 2, 2, device=dev)
        self._run = torch.zeros(n, 2, device=dev)  # consecutive positive rule outputs
        self._latched = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self._latch_t = torch.full((n, 2), -1.0, device=dev)
        self._onset = torch.zeros(n, device=dev)
        self.ev_onset = torch.zeros(n, device=dev)
        self.ev_latch_own = torch.zeros(n, device=dev)
        self.ev_latch_nbr = torch.zeros(n, device=dev)
        self.ev_gate_rej = torch.zeros(n, device=dev)
        self._gate_rej = torch.zeros(n, device=dev)
        self.feature_log: list = []

    def prepare_eval(self, override: str = "none"):
        super().prepare_eval(override)
        self.feature_log = []

    # ---------------------------------------------------------------- filter and detection rule
    def _spoof_active(self) -> torch.Tensor:
        t = self.episode_length_buf.float()
        act = t >= self._onset
        return torch.stack([self._is_spoofed & act, self._is_nbr_comp & act], dim=1)  # [n, 2]

    def _kf_step(self):
        n, dev, dt = self.num_envs, self.device, self.step_dt
        a = torch.randn((n, 2, 2), generator=self._gen, device=dev) * self.cfg.acc_sigma
        e = self._kf_err
        e[..., 0] += e[..., 1] * dt + 0.5 * a * dt * dt
        e[..., 1] += a * dt
        gps_now = (self.episode_length_buf % self.cfg.gps_every) == 0
        if not bool(gps_now.any()):
            return
        active = self._spoof_active()
        spoof = torch.stack([self._spoof_off[:, :2], self._nbr_off[:, :2]], dim=1)  # [n, 2, 2]
        noise = torch.randn((n, 2, 2), generator=self._gen, device=dev) * self.cfg.gps_sigma
        z = torch.where(active.unsqueeze(-1), spoof, torch.zeros_like(spoof)) + noise  # raw GPS - truth
        innov = z - e[..., 0]
        accept = innov.square() <= (self.cfg.gate_sigma**2) * self._S
        upd = gps_now.view(n, 1, 1) & accept
        e[..., 0] += torch.where(upd, self._K[0] * innov, torch.zeros_like(innov))
        e[..., 1] += torch.where(upd, self._K[1] * innov, torch.zeros_like(innov))
        self._gate_rej += (gps_now.view(n, 1, 1) & ~accept)[:, 0, :].any(-1).float()
        # detection rule on X_t = |raw GPS - fused estimate| (n_sat is 12, so its condition holds)
        x_t = torch.linalg.norm(z - e[..., 0], dim=-1)  # [n, 2]
        sat = (x_t > self.cfg.tau_x) & (self.cfg.n_sat >= 6)
        g = gps_now.view(n, 1)
        self._run = torch.where(g, torch.where(sat, self._run + 1.0, torch.zeros_like(self._run)), self._run)
        newly = g & (~self._latched) & (self._run >= self.cfg.latch_k)
        self._latch_t = torch.where(newly, self.episode_length_buf.float().view(n, 1).expand(n, 2), self._latch_t)
        self._latched |= newly
        if self.cfg.log_features:
            m = gps_now[: self.cfg.log_envs]
            if bool(m.any()):
                self.feature_log.append(
                    torch.cat([x_t[: self.cfg.log_envs][m], sat[: self.cfg.log_envs][m].float()], dim=1).cpu()
                )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        died, time_out = super()._get_dones()
        self._kf_step()
        return died, time_out

    # ---------------------------------------------------------------- observations
    def _current_flags(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.flag_source == "oracle":
            act = self._spoof_active().float()
            return act[:, 0], act[:, 1]
        lat = self._latched.float()
        return lat[:, 0], lat[:, 1]

    def _get_observations(self) -> dict:
        pos_true = self._robot.data.root_pos_w
        own_est = pos_true.clone()
        own_est[:, :2] += self._kf_err[:, 0, :, 0]
        nbr_bias = torch.zeros_like(pos_true)
        nbr_bias[:, :2] = self._kf_err[:, 1, :, 0]
        rel = torch.randn((self.num_envs, 3), generator=self._gen, device=self.device) * self.cfg.neighbor_noise
        err_own = self._slot_w - own_est
        err_nbr = self._slot_w - (pos_true + nbr_bias + rel)

        d_own, d_nbr = self._current_flags()
        ov = self.flag_override
        if ov == "zero":
            d_own, d_nbr = torch.zeros_like(d_own), torch.zeros_like(d_nbr)
        elif ov == "own1":
            d_own, d_nbr = torch.ones_like(d_own), torch.zeros_like(d_nbr)
        elif ov == "nbr1":
            d_own, d_nbr = torch.zeros_like(d_own), torch.ones_like(d_nbr)
        elif ov == "swap":
            d_own, d_nbr = d_nbr, d_own

        mode = self.cfg.input_mode
        if mode == "flags":
            tail = [err_own, err_nbr, d_own.unsqueeze(-1), d_nbr.unsqueeze(-1)]
        elif mode == "own":
            tail = [err_own]
        elif mode == "route_true":
            tail = [torch.where(self._spoof_active()[:, 0].unsqueeze(-1), err_nbr, err_own)]
        elif mode == "route_flag":
            tail = [torch.where(d_own.bool().unsqueeze(-1), err_nbr, err_own)]
        else:
            raise ValueError(f"input_mode {mode} not used in the closed loop")
        obs = torch.cat(
            [self._robot.data.root_lin_vel_b, self._robot.data.root_ang_vel_b,
             self._robot.data.projected_gravity_b, *tail], dim=-1)
        return {"policy": obs}

    # ---------------------------------------------------------------- resets
    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            ids = self._robot._ALL_INDICES
        else:
            ids = env_ids
        self.ev_onset[ids] = self._onset[ids]
        self.ev_latch_own[ids] = self._latch_t[ids, 0]
        self.ev_latch_nbr[ids] = self._latch_t[ids, 1]
        self.ev_gate_rej[ids] = self._gate_rej[ids]
        super()._reset_idx(env_ids)  # records, hash draws (indices 0-10)
        m = len(ids)
        lo, hi = self.cfg.onset_min_s / self.step_dt, self.cfg.onset_max_s / self.step_dt
        self._onset[ids] = torch.floor(lo + (hi - lo) * self._hash_u(ids, 11).float())
        z = torch.randn((m, 2, 2, 2), generator=self._gen, device=self.device)
        self._kf_err[ids] = torch.einsum("ij,mdaj->mdai", self._P_chol, z)  # steady-state initial error
        self._run[ids] = 0.0
        self._latched[ids] = False
        self._latch_t[ids] = -1.0
        self._gate_rej[ids] = 0.0
