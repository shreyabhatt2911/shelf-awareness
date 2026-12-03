"""Estimate what is in the kitchen without anyone logging what they use.

Three imperfect signals are combined:
  1. counts    - the last photo (or manual count) says how much was really there
  2. purchases - receipts say what came in since then
  3. habits    - how fast this stock usually goes down, learned from past counts

Habit learning: between two counts, usage = count_before + purchases_between - count_after.
Summing usage over all such intervals and dividing by the days they cover gives a usage rate
per day for that item and owner (for example 0.55 onions a day for the shared onions).

Between counts the estimate is walked forward day by day:
  stock(day) = max(0, stock(day - 1) + purchases(day) - usage(day))
where usage is the learned rate, unless someone logged more than that.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from .db import Event, PantryDB
from .stochastic import UsageModel, calibrated, filter_p_low, filter_range
from .units import fmt_amount, fmt_range, item_info

MIN_DAYS_TO_LEARN = 4  # need at least this many days between counts before trusting a learned rate

# Calibration. The plain model's variances were too small: real use is lumpier than the model
# assumes (you cook pasta or you don't) and the learned rates have their own error, so its
# "90% sure" was right far less than 90% of the time. One inflation factor for both variances is
# fitted on separate training flats (scripts/fit_calibration.py) and checked on different test flats.
VAR_INFLATION = 2


@dataclass
class Estimate:
    item: str
    owner: str
    amount: float                 # estimated stock in the item's canonical unit
    rate: float                   # learned usage per day
    last_count_day: date | None
    days_since_count: int | None
    oldest_batch_day: date | None
    low: bool
    expiring: bool
    model: UsageModel | None = None
    s_total: float = 0.0          # last count + bought since
    days_since_anchor: int = 0
    range_low: float = 0.0        # 80% interval for today's stock
    range_high: float = 0.0
    p_low: float = 0.0            # P(stock is at or below the low line today)
    var: float = 0.0              # the Kalman filter's variance for today's stock

    @property
    def label(self) -> str:
        return fmt_amount(self.item, self.amount)

    @property
    def range_label(self) -> str:
        return fmt_range(self.item, self.range_low, self.range_high)


def _intervals(events: list[Event]) -> list[tuple[float, int]]:
    """(amount used, days) for every stretch between two consecutive counts."""
    out = []
    prev_count: Event | None = None
    bought_since = 0.0
    for e in events:
        if e.kind == "purchase":
            bought_since += e.amount
        elif e.kind == "count":
            if prev_count is not None:
                days = (e.day - prev_count.day).days
                if days > 0:
                    # Not clipped at zero: a photo that over-counts makes "use" look negative, and
                    # keeping it lets that noise cancel out instead of inflating the usage rate.
                    out.append((prev_count.amount + bought_since - e.amount, days))
            prev_count, bought_since = e, 0.0
    return out


def learn_rate(events: list[Event]) -> tuple[float, int]:
    """Usage per day learned from the intervals between counts. Returns (rate, days of evidence).

    rate = (total used over all intervals) / (total days covered)
    """
    iv = _intervals(events)
    days_total = sum(d for _, d in iv)
    if days_total < MIN_DAYS_TO_LEARN:
        return 0.0, days_total
    return max(sum(u for u, _ in iv) / days_total, 0.0), days_total


def learn_noise(events: list[Event], rate: float, poisson: bool) -> tuple[float, float]:
    """Variance of use per day (sigma^2) and of a photo's counting error (tau^2), by the method of moments.

    Between two photos d days apart:  measured use = true use + error_after - error_before, so
        E[(used - rate * d)^2] = sigma^2 * d + 2 * tau^2
    Counted items follow a Poisson process, so sigma^2 = rate and only tau^2 is estimated.
    Weighed items: least squares of the squared residuals on d gives both.
    """
    iv = _intervals(events)
    if not iv:
        return rate, 0.0
    r2 = [(u - rate * d) ** 2 for u, d in iv]
    ds = [d for _, d in iv]
    if poisson or len(iv) < 3:
        sigma2 = rate if poisson else max(sum(r / d for r, d in zip(r2, ds)) / len(iv), rate)
        tau2 = max(0.0, sum(r - sigma2 * d for r, d in zip(r2, ds)) / (2 * len(iv)))
        return sigma2, tau2
    n, mean_d, mean_r = len(ds), sum(ds) / len(ds), sum(r2) / len(r2)
    sxx = sum((d - mean_d) ** 2 for d in ds)
    slope = sum((d - mean_d) * (r - mean_r) for d, r in zip(ds, r2)) / sxx if sxx > 0 else 0.0
    sigma2 = max(slope, rate)
    tau2 = max(0.0, (mean_r - sigma2 * mean_d) / 2)
    return sigma2, tau2


def estimate(events: list[Event], as_of: date, use_habits: bool = True) -> tuple[float, float, Event | None]:
    """Estimated stock on `as_of` from events up to that day. Returns (amount, rate, last count)."""
    events = [e for e in events if e.day <= as_of]
    if not events:
        return 0.0, 0.0, None
    rate = learn_rate(events)[0] if use_habits else 0.0

    # Anchor: the last count, or zero before the first event.
    anchor_idx = max((i for i, e in enumerate(events) if e.kind == "count"), default=None)
    if anchor_idx is None:
        stock, anchor_day, after = 0.0, events[0].day - timedelta(days=1), events
        last_count = None
    else:
        last_count = events[anchor_idx]
        stock, anchor_day, after = last_count.amount, last_count.day, events[anchor_idx + 1:]

    # Purchases on the anchor day itself that came after the count still count.
    stock += sum(e.amount for e in after if e.kind == "purchase" and e.day == anchor_day)

    by_day_bought: dict[date, float] = {}
    by_day_logged: dict[date, float] = {}
    for e in after:
        if e.day == anchor_day:
            continue
        if e.kind == "purchase":
            by_day_bought[e.day] = by_day_bought.get(e.day, 0.0) + e.amount
        elif e.kind == "use":
            by_day_logged[e.day] = by_day_logged.get(e.day, 0.0) + e.amount

    cum_expected = cum_logged = applied = 0.0
    day = anchor_day
    while day < as_of:
        day += timedelta(days=1)
        cum_expected += rate
        cum_logged += by_day_logged.get(day, 0.0)
        target = max(cum_expected, cum_logged)   # logged use is part of normal use, never counted twice
        stock = max(0.0, stock + by_day_bought.get(day, 0.0) - (target - applied))
        applied = target
    return stock, rate, last_count


def track(events: list[Event], as_of: date, model: UsageModel) -> tuple[float, float, Event | None]:
    """Kalman filter: today's stock as a mean and a variance, fusing photos with predictions.

    Each day   predict:  mean <- mean - lambda (or more if someone logged a bigger use)
                         var  <- var + sigma^2          (uncertainty grows between photos)
    Receipts:            mean <- mean + amount bought   (receipts are exact)
    Each photo update:   K    = var / (var + tau^2)     (how much to trust the photo)
                         mean <- mean + K * (photo - mean)
                         var  <- (1 - K) * var
    A noisy photo no longer overwrites the estimate: it pulls it towards what the photo saw, by an
    amount that depends on how uncertain the prediction was and how noisy photos are.
    """
    events = [e for e in events if e.day <= as_of]
    if not events:
        return 0.0, 0.0, None
    tau2 = max(model.count_var * VAR_INFLATION, 1e-6)
    mean = var = 0.0
    seen_count = False
    last_count = None
    day = events[0].day
    logged: dict[date, float] = {}
    for e in events:
        if e.kind == "use":
            logged[e.day] = logged.get(e.day, 0.0) + e.amount

    cum_rate = cum_logged = applied = 0.0

    def predict_to(target: date) -> None:
        nonlocal day, mean, var, cum_rate, cum_logged, applied
        while day < target:
            day += timedelta(days=1)
            # Logged use is part of normal use: only the part above the usual rate is extra.
            cum_rate += model.rate
            cum_logged += logged.get(day, 0.0)
            used = max(cum_rate, cum_logged) - applied
            applied += used
            mean = max(0.0, mean - used)
            var += model.var * VAR_INFLATION

    for e in events:
        predict_to(e.day)
        if e.kind == "purchase":
            mean += e.amount
        elif e.kind == "count":
            last_count = e
            if not seen_count:
                mean, var, seen_count = e.amount, tau2, True
            else:
                k = var / (var + tau2)
                mean += k * (e.amount - mean)
                var *= (1 - k)
    predict_to(as_of)
    return mean, var, last_count


def anchor_state(events: list[Event], as_of: date) -> tuple[float, int]:
    """S = last count + everything bought since, and the days since that count.

    These are the two inputs of the stochastic model (see stochastic.py).
    """
    events = [e for e in events if e.day <= as_of]
    if not events:
        return 0.0, 0
    idx = max((i for i, e in enumerate(events) if e.kind == "count"), default=None)
    if idx is None:
        return sum(e.amount for e in events if e.kind == "purchase"), (as_of - events[0].day).days + 1
    anchor = events[idx]
    bought = sum(e.amount for e in events[idx + 1:] if e.kind == "purchase")
    return anchor.amount + bought, (as_of - anchor.day).days


def usage_model(events: list[Event], item: str, as_of: date) -> UsageModel:
    events = [e for e in events if e.day <= as_of]
    rate, _ = learn_rate(events)
    kind = "poisson" if item_info(item)["unit"] == "pcs" else "normal"
    var, count_var = learn_noise(events, rate, poisson=(kind == "poisson"))
    return UsageModel(kind, rate, var, count_var)


def oldest_batch(events: list[Event], amount_left: float) -> date | None:
    """First-in-first-out: the purchase date of the oldest batch that is probably still there."""
    remaining = amount_left
    oldest = None
    for e in sorted((e for e in events if e.kind == "purchase"), key=lambda e: e.day, reverse=True):
        if remaining <= 1e-9:
            break
        remaining -= e.amount
        oldest = e.day
    if remaining > 1e-9 and events:
        oldest = events[0].day  # older than any receipt we have
    return oldest


def kitchen_status(db: PantryDB, as_of: date | None = None) -> list[Estimate]:
    """Estimate every (item, owner) stock the pantry knows about."""
    as_of = as_of or db.last_day() or date.today()
    out = []
    for item, owner in db.stocks():
        evs = db.events(item=item, owner=owner, until=as_of)
        if not evs:
            continue
        info = item_info(item)
        model = usage_model(evs, item, as_of)
        amount, var, last_count = track(evs, as_of, model)
        oldest = oldest_batch(evs, amount) if amount > 0 else None
        expiring = bool(oldest and amount > 0 and (as_of - oldest).days >= 0.8 * info["shelf_days"])
        s_total, days_since = anchor_state(evs, as_of)
        lo, hi = filter_range(amount, var)
        out.append(Estimate(
            item=item, owner=owner, amount=amount, rate=model.rate,
            last_count_day=last_count.day if last_count else None,
            days_since_count=(as_of - last_count.day).days if last_count else None,
            oldest_batch_day=oldest,
            low=False,
            expiring=expiring,
            model=model, s_total=s_total, days_since_anchor=days_since,
            range_low=lo, range_high=hi, var=var,
            p_low=calibrated(filter_p_low(amount, var, info["low"], model.kind)),
        ))
        out[-1].low = out[-1].p_low >= 0.5     # alert when it is more likely than not to be low
    return out
