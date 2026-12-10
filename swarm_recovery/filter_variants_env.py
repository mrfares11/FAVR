# Variants of the filter setting. This file adds a subclass of FilterEnv (filter_env.py) with
# three switches, all off by default. With all three off the subclass is FilterEnv (same random
# draws, same observations).
#
#   vel_obs_filter_error  The velocity the policy observes carries the filter's velocity error
#                         (estimated velocity). FilterEnv adds the filter's error to the position
#                         only and shows the true body velocity. Here the horizontal velocity error
#                         that the filter already simulates (_kf_err[..., 1], world frame) is rotated
#                         into the body frame and added to the observed velocity.
#   spoof_preabsorbed     The spoof is active from the first step of the episode and the filter has
#                         already absorbed it: the position error starts at its steady state plus the
#                         spoof offset. The detection rule then sees ordinary innovations.
#   spoof_ramp_rate       The spoof grows from zero at the onset at this rate (m/s) until it reaches
#                         its size (spoof_mag for the own vehicle, nbr_comp_mag for the neighbour).
#                         0 keeps the step change of FilterEnv (slow drift: 0.25 m/s).
from __future__ import annotations

import torch

from isaaclab.utils import configclass

from .filter_env import FilterEnv, FilterEnvCfg


@configclass
class FilterVariantsCfg(FilterEnvCfg):
    input_mode = "flags"
    vel_obs_filter_error: bool = False
    spoof_preabsorbed: bool = False
    spoof_ramp_rate: float = 0.0


@configclass
class FilterVelEstCfg(FilterVariantsCfg):
    vel_obs_filter_error = True


@configclass
class FilterAbsorbedCfg(FilterVariantsCfg):
    spoof_preabsorbed = True


@configclass
class FilterDriftCfg(FilterVariantsCfg):
    spoof_ramp_rate = 0.25


@configclass
class FilterDriftVelEstCfg(FilterVariantsCfg):
    spoof_ramp_rate = 0.25
    vel_obs_filter_error = True


def rotate_world_to_body(quat_wxyz: torch.Tensor, vec_w: torch.Tensor) -> torch.Tensor:
    """Rotate world-frame vectors into the body frame (inverse of the root orientation, w first)."""
    q_w = quat_wxyz[:, 0:1]
    q_vec = quat_wxyz[:, 1:]
    a = vec_w * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, vec_w, dim=-1) * q_w * 2.0
    c = q_vec * (q_vec * vec_w).sum(dim=-1, keepdim=True) * 2.0
    return a - b + c


class FilterVariantsEnv(FilterEnv):
    cfg: FilterVariantsCfg

    def __init__(self, cfg: FilterVariantsCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        if cfg.spoof_preabsorbed and cfg.spoof_ramp_rate > 0.0:
            raise ValueError("spoof_preabsorbed and spoof_ramp_rate cannot be combined")
        # full offsets of the episode (the parent's hash draws); the ramp scales them
        self._own_full = torch.zeros(self.num_envs, 2, device=self.device)
        self._nbr_full = torch.zeros(self.num_envs, 2, device=self.device)

    def _kf_step(self):
        rate = float(self.cfg.spoof_ramp_rate)
        if rate > 0.0:
            since = (self.episode_length_buf.float() - self._onset).clamp(min=0.0) * self.step_dt  # s
            f_own = (since * rate / max(float(self.cfg.spoof_mag), 1e-6)).clamp(max=1.0).unsqueeze(-1)
            f_nbr = (since * rate / max(float(self.cfg.nbr_comp_mag), 1e-6)).clamp(max=1.0).unsqueeze(-1)
            self._spoof_off[:, :2] = self._own_full * f_own
            self._nbr_off[:, :2] = self._nbr_full * f_nbr
        super()._kf_step()

    def _get_observations(self) -> dict:
        out = super()._get_observations()
        if self.cfg.vel_obs_filter_error:
            err_w = torch.zeros(self.num_envs, 3, device=self.device)
            err_w[:, :2] = self._kf_err[:, 0, :, 1]
            out["policy"][:, 0:3] += rotate_world_to_body(self._robot.data.root_quat_w, err_w)
        return out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        super()._reset_idx(env_ids)  # records, hash draws, onset, steady-state filter error
        if env_ids is None or len(env_ids) == self.num_envs:
            ids = self._robot._ALL_INDICES
        else:
            ids = env_ids
        self._own_full[ids] = self._spoof_off[ids, :2]
        self._nbr_full[ids] = self._nbr_off[ids, :2]
        if self.cfg.spoof_preabsorbed:
            self._onset[ids] = 0.0
            self._kf_err[ids, 0, :, 0] += self._spoof_off[ids, :2]
            self._kf_err[ids, 1, :, 0] += self._nbr_off[ids, :2]
