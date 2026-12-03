"""Uncertainty: how sure is the agent, and what is the chance of running out?

Model. Two random things stand between the last shelf photo and today's real stock:
  1. Use since the photo, N(t) after t days:
       * counted items (onions, eggs):    N(t) ~ Poisson(lambda * t)            a Poisson process
       * weighed items (milk, rice, ...): N(t) ~ Normal(lambda * t, sigma^2 * t)
         (many small, random uses add up to something close to normal)
  2. The photo's own counting error e, with variance tau^2 (photos miscount and misjudge cartons).
     For counted items e is -1, 0 or +1; for weighed items it is normal.

With S = photo count + everything bought since, the true stock today is  S + e - N(t).  So:
  P(stock is at or below the low line L) = P(N(t) - e >= S - L)
  P(run out within h more days)          = P(N(t + h) - e >= S)          (if nothing is bought)
This is the reasoning behind a reorder point in inventory theory: restock when the chance of
running out before the next shop is too high.

lambda, sigma^2 and tau^2 are all learned from the flat's own history (see estimator.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class UsageModel:
    kind: str              # "poisson" for counted items, "normal" for weighed ones
    rate: float            # lambda: average use per day
    var: float             # sigma^2: variance of use per day (equals lambda for a Poisson process)
    count_var: float = 0.0  # tau^2: variance of a photo's counting error


def poisson_cdf(k: int, mu: float) -> float:
    """P(N <= k) for N ~ Poisson(mu)."""
    if k < 0:
        return 0.0
    if mu <= 0:
        return 1.0
    term = math.exp(-mu)
    total = term
    for i in range(1, k + 1):
        term *= mu / i
        total += term
    return min(total, 1.0)


def normal_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _count_error_weights(tau2: float) -> list[tuple[int, float]]:
    """Counting error of a photo for counted items: -1, 0 or +1 with variance tau^2 (capped at 1)."""
    p = min(max(tau2, 0.0), 1.0) / 2
    return [(-1, p), (0, 1 - 2 * p), (1, p)]


def prob_use_at_least(model: UsageModel, amount: float, days: float) -> float:
    """P(N(days) - e >= amount): use since the photo, net of the photo's counting error."""
    days = max(days, 0.0)
    mean = model.rate * days
    if model.kind == "poisson":
        total = 0.0
        for e, w in _count_error_weights(model.count_var):
            k = math.ceil(amount + e - 1e-9)           # N must reach amount + e, and N is a whole number
            total += w * (1.0 if k <= 0 else 1.0 - poisson_cdf(k - 1, mean))
        return min(max(total, 0.0), 1.0)
    var = model.var * days + model.count_var
    if var <= 1e-12:
        return 1.0 if amount <= mean + 1e-9 else 0.0
    return 1.0 - normal_cdf((amount - mean) / math.sqrt(var))


def use_quantile(model: UsageModel, q: float, days: float) -> float:
    """The q-th quantile of N(days) - e."""
    days = max(days, 0.0)
    mean = model.rate * days
    if model.kind == "poisson":
        weights = _count_error_weights(model.count_var)
        k = -2
        while sum(w * poisson_cdf(k + e, mean) for e, w in weights) < q:
            k += 1
        return float(k)
    sd = math.sqrt(model.var * days + model.count_var)
    lo, hi = -10.0, 10.0                         # inverse normal by bisection (no scipy needed)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if normal_cdf(mid) < q else (lo, mid)
    return mean + lo * sd


def stock_range(model: UsageModel, s_total: float, days: float, coverage: float = 0.8) -> tuple[float, float]:
    """Interval that holds today's stock with the given probability (80% by default)."""
    tail = (1 - coverage) / 2
    low = max(0.0, s_total - use_quantile(model, 1 - tail, days))
    high = max(0.0, s_total - use_quantile(model, tail, days))
    return low, high


def prob_low_now(model: UsageModel, s_total: float, low_line: float, days: float) -> float:
    """Version 1 (no filter): trusts the last photo as the starting point."""
    return prob_use_at_least(model, s_total - low_line, days)


def prob_run_out(model: UsageModel, s_total: float, days_since: float, horizon: float) -> float:
    return prob_use_at_least(model, s_total, days_since + horizon)


# ---- Recalibration (histogram binning), fitted on training flats by scripts/fit_calibration.py ----
# Pairs of (what the model said, how often it actually happened). The raw model is honest below
# 10% but too pessimistic above that, mostly because real use is lumpier than a normal curve.
CALIBRATION_MAP: list[tuple[float, float]] = [
    (0.0, 0.0), (0.006, 0.016), (0.094, 0.077), (0.197, 0.125), (0.298, 0.163), (0.399, 0.234),
    (0.5, 0.341), (0.6, 0.453), (0.703, 0.541), (0.807, 0.701), (0.898, 0.809), (0.991, 0.892),
    (1.0, 0.892)]


def calibrated(p: float) -> float:
    """Map a raw model probability to an observed frequency by linear interpolation."""
    pts = CALIBRATION_MAP
    if p <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if p <= x1:
            return y0 + (y1 - y0) * (p - x0) / (x1 - x0) if x1 > x0 else y1
    return pts[-1][1]


# ---- Version 2: probabilities from the Kalman filter's mean and variance (see estimator.track) ----
Z80 = 1.2816  # 80% of a normal distribution lies within +-1.2816 standard deviations


def filter_range(mean: float, var: float, coverage_z: float = Z80) -> tuple[float, float]:
    sd = math.sqrt(max(var, 0.0))
    return max(0.0, mean - coverage_z * sd), max(0.0, mean + coverage_z * sd)


def filter_p_low(mean: float, var: float, low_line: float, kind: str) -> float:
    """P(stock <= low line). Counted items get a continuity correction of half a piece."""
    edge = low_line + (0.5 if kind == "poisson" else 0.0)
    if var <= 1e-12:
        return 1.0 if mean <= edge else 0.0
    return normal_cdf((edge - mean) / math.sqrt(var))


def filter_p_run_out(mean: float, var: float, model: UsageModel, horizon: float) -> float:
    """P(nothing left within `horizon` days if nobody buys more).

    Counted items: today's stock X is spread over whole pieces k using the filter's normal, and
    future use N(h) ~ Poisson(lambda * h):   P = sum_k P(X = k) * P(N(h) >= k).
    Weighed items: X - N(h) is normal with mean (mean - lambda * h) and variance (var + sigma^2 * h).
    """
    sd = math.sqrt(max(var, 0.0))
    if model.kind != "poisson":
        total_sd = math.sqrt(var + model.var * horizon)
        if total_sd <= 1e-12:
            return 1.0 if mean - model.rate * horizon <= 0 else 0.0
        return normal_cdf((0.0 - (mean - model.rate * horizon)) / total_sd)
    mu = model.rate * horizon
    top = int(math.ceil(mean + 5 * sd + 1))
    total, mass = 0.0, 0.0
    for k in range(0, top + 1):
        if sd <= 1e-9:
            pk = 1.0 if k == round(mean) else 0.0
        else:
            lo = -math.inf if k == 0 else (k - 0.5 - mean) / sd
            pk = normal_cdf((k + 0.5 - mean) / sd) - (0.0 if lo == -math.inf else normal_cdf(lo))
        mass += pk
        total += pk * (1.0 if k == 0 else 1.0 - poisson_cdf(k - 1, mu))
    return min(total / mass if mass > 0 else 1.0, 1.0)
