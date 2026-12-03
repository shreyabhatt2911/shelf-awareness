"""How accurate is the agent? Compare its estimates with the simulation's true stock.

Four ways of guessing the stock are compared on every day after a burn-in period:
  * Kalman filter             - photos fused with predictions (receipts + learned habits), the agent
  * Last photo + habits       - start from the last photo, add receipts, subtract usual use
  * Last photo, no habits     - start from the last photo, add receipts
  * Receipts only             - what a "log everything" app knows when nobody logs anything

The two methods with habits also give probabilities (P(stock is low today)). Their calibration is
checked: when a method says 70%, is the stock really low about 70% of the time?
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from .db import PantryDB
from .estimator import anchor_state, estimate, track, usage_model
from .simulate import PEOPLE, SimResult
from .stochastic import calibrated, filter_p_low, prob_low_now
from .units import item_info

KALMAN = "Kalman filter (the agent)"
LAST_PHOTO = "Last photo + receipts + habits"
NO_HABITS = "Last photo + receipts, no habits"
RECEIPTS = "Receipts only"
METHODS = [KALMAN, LAST_PHOTO, NO_HABITS, RECEIPTS]


def load_simulation(db: PantryDB, sim: SimResult) -> None:
    db.reset()
    db.add_people(PEOPLE)
    db.add_many(sim.events)


def daily_estimates(sim: SimResult, burn_in: int = 14) -> pd.DataFrame:
    """One row per stock, day and method: the estimate (and probability) next to the true amount."""
    rows = []
    by_stock: dict[tuple[str, str], list] = {}
    for e in sim.events:
        by_stock.setdefault((e.item, e.owner), []).append(e)
    day = sim.start + timedelta(days=burn_in)
    while day <= sim.end:
        for (item, owner), evs in by_stock.items():
            truth = sim.truth[(item, owner)][day]
            low = item_info(item)["low"]
            model = usage_model(evs, item, day)
            base = {"day": day, "item": item, "owner": owner, "truth": truth}

            mean, var, _ = track(evs, day, model)
            raw = filter_p_low(mean, var, low, model.kind)
            rows.append({**base, "method": KALMAN, "estimate": mean, "p_low": calibrated(raw), "p_raw": raw})

            est, _, _ = estimate(evs, day, use_habits=True)
            s_total, days_since = anchor_state(evs, day)
            rows.append({**base, "method": LAST_PHOTO, "estimate": est,
                         "p_low": prob_low_now(model, s_total, low, days_since)})

            est, _, _ = estimate(evs, day, use_habits=False)
            rows.append({**base, "method": NO_HABITS, "estimate": est, "p_low": None})

            est, _, _ = estimate([e for e in evs if e.kind != "count"], day, use_habits=False)
            rows.append({**base, "method": RECEIPTS, "estimate": est, "p_low": None})
        day += timedelta(days=1)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Error as a share of each stock's typical level, plus how well low-stock alerts work."""
    df = df.copy()
    typical = df[df["method"] == KALMAN].groupby(["item", "owner"])["truth"].mean()
    df["typical"] = [typical[(i, o)] for i, o in zip(df["item"], df["owner"])]
    df["abs_err_pct"] = (df["estimate"] - df["truth"]).abs() / df["typical"].clip(lower=1e-9) * 100
    df["low_line"] = [item_info(i)["low"] for i in df["item"]]
    # The agent alerts when it is more likely than not to be low; the others when the estimate is low.
    p = df["p_low"].astype(float)
    df["alert"] = (df["method"] == KALMAN) & (p >= 0.5) | (df["method"] != KALMAN) & (df["estimate"] <= df["low_line"])
    df["really_low"] = df["truth"] <= df["low_line"]
    out = []
    for method in METHODS:
        g = df[df["method"] == method]
        tp = int((g["alert"] & g["really_low"]).sum())
        fp = int((g["alert"] & ~g["really_low"]).sum())
        fn = int((~g["alert"] & g["really_low"]).sum())
        out.append({
            "method": method,
            "median error (% of usual stock)": round(g["abs_err_pct"].median(), 1),
            "mean error (% of usual stock)": round(g["abs_err_pct"].mean(), 1),
            "low-stock alerts caught (recall)": round(tp / (tp + fn), 2) if tp + fn else None,
            "alerts that were right (precision)": round(tp / (tp + fp), 2) if tp + fp else None,
        })
    return pd.DataFrame(out)


def calibration(df: pd.DataFrame, bins: tuple = (0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Are the probabilities honest? Per method: predicted vs observed frequency, and the Brier score.

    Brier score = mean of (probability - outcome)^2, where outcome is 1 if the stock really was low.
    0 is perfect; a yes/no alert from the point estimate is scored the same way for comparison.
    """
    d = df.dropna(subset=["p_low"]).copy()
    d["low_line"] = [item_info(i)["low"] for i in d["item"]]
    d["really_low"] = (d["truth"] <= d["low_line"]).astype(float)
    d["yes_no"] = (d["estimate"] <= d["low_line"]).astype(float)
    d["bin"] = pd.cut(d["p_low"], bins=list(bins), right=False)
    table = d.groupby(["method", "bin"], observed=True).agg(
        predicted=("p_low", "mean"), actually_low=("really_low", "mean"), days=("p_low", "size")).reset_index()
    table["bin"] = table["bin"].astype(str)
    scores = []
    for method, g in d.groupby("method", sort=False):
        scores.append({
            "method": method,
            "Brier score, probability": round(float(((g["p_low"] - g["really_low"]) ** 2).mean()), 3),
            "Brier score, yes/no alert": round(float(((g["yes_no"] - g["really_low"]) ** 2).mean()), 3),
        })
    return table.round(2), pd.DataFrame(scores)


def duplicates_prevented(sim: SimResult) -> tuple[int, int]:
    """Of the 'just in case' buys of shared items, how many would the agent have stopped?

    The agent stops a buy when, the evening before, it believed there was more than the
    low-stock line left (so it would have answered "no need, there is still some").
    """
    by_stock: dict[tuple[str, str], list] = {}
    for e in sim.events:
        by_stock.setdefault((e.item, e.owner), []).append(e)
    stopped = 0
    for day, _person, item in sim.duplicates:
        evs = by_stock[(item, "shared")]
        before = day - timedelta(days=1)
        mean, _, _ = track(evs, before, usage_model(evs, item, before))
        if mean > item_info(item)["low"]:
            stopped += 1
    return stopped, len(sim.duplicates)
