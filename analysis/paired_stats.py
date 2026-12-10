#!/usr/bin/env python3
"""Paired statistics over training seeds (Python standard library only).

paired_stats(sound, noisy): per-seed differences noisy - sound (positive when the first arm ends
closer to the setpoint), their mean and sample standard deviation, the one-sided paired t-test of
a positive mean difference, and the standardised effect d_z.
bootstrap_ci(diffs): percentile bootstrap 95% interval of the mean difference, 10,000 resamples,
random seed 12345.
"""
from __future__ import annotations

import math
import random


# ---------- t distribution via incomplete beta (stdlib only) ----------
def _betacf(a: float, b: float, x: float) -> float:
    MAXIT, EPS, FPMIN = 200, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _ibeta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: float) -> float:
    """P(T > t) for Student t with df degrees of freedom (one-sided survival)."""
    x = df / (df + t * t)
    p = 0.5 * _ibeta(df / 2.0, 0.5, x)
    return p if t >= 0 else 1.0 - p


def t_ppf_975(df: int) -> float:
    """Two-sided 97.5% t quantile by bisection (for CIs if wanted)."""
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_sf(mid, df) > 0.025:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------- core statistics ----------
def paired_stats(sound: list[float], noisy: list[float]):
    assert len(sound) == len(noisy) and len(sound) >= 2, "need seed-aligned arrays, n>=2"
    n = len(sound)
    d = [b - a for a, b in zip(sound, noisy)]  # positive = sound better (lower dist)
    mean_d = sum(d) / n
    var_d = sum((x - mean_d) ** 2 for x in d) / (n - 1)
    sd_d = math.sqrt(var_d)
    t = mean_d / (sd_d / math.sqrt(n)) if sd_d > 0 else float("inf")
    p_one_sided = t_sf(t, n - 1)  # H1: noisy - sound > 0
    dz = mean_d / sd_d if sd_d > 0 else float("inf")
    return {"n": n, "diffs": d, "mean_diff": mean_d, "sd_diff": sd_d,
            "t": t, "p_one_sided": p_one_sided, "cohens_dz": dz}


def bootstrap_ci(diffs: list[float], iters: int = 10_000, seed: int = 12345):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters)]
