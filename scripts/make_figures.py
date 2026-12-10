"""Make the README figures (docs/*.png) and print one example of a prevented double buy.

Everything is computed on the 10 held-out test flats (seeds 1-10), the same as the results table.

Run:  python scripts/make_figures.py      (needs matplotlib)
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from pantry.estimator import track, usage_model  # noqa: E402
from pantry.evaluate import KALMAN, LAST_PHOTO, calibration, daily_estimates  # noqa: E402
from pantry.simulate import simulate  # noqa: E402
from pantry.stochastic import filter_range  # noqa: E402
from pantry.units import fmt_amount, item_info  # noqa: E402
from photo_frequency import run as photo_frequency  # noqa: E402

TEST_SEEDS = range(1, 11)
END = date(2026, 12, 3)
OUT = ROOT / "docs"
BLUE, ORANGE, GREY = "#2f6fdb", "#e08a2e", "#888888"


def reliability(sims) -> None:
    table, _ = calibration(pd.concat([daily_estimates(s) for s in sims]))
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], ls="--", c=GREY, lw=1, label="perfectly calibrated")
    for method, colour, label in [(KALMAN, BLUE, "Kalman filter, recalibrated"),
                                  (LAST_PHOTO, ORANGE, "last photo + habits, uncalibrated")]:
        t = table[table["method"] == method]
        ax.plot(t["predicted"], t["actually_low"], marker="o", c=colour, label=label)
    ax.set_xlabel("predicted chance that the stock is low")
    ax.set_ylabel("how often it really was low")
    ax.set_title("Calibration on 10 unseen test flats")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "calibration.png", dpi=150); plt.close(fig)


def photo_plot() -> None:
    d = photo_frequency()
    fig, ax = plt.subplots(figsize=(5.4, 4))
    for method, colour, label in [(KALMAN, BLUE, "Kalman filter"), (LAST_PHOTO, ORANGE, "last photo + habits")]:
        g = d[d["method"] == method]
        ax.plot(g["fridge photo every (days)"], g["Brier"], marker="o", c=colour, label=label)
    ax.set_xlabel("fridge photographed every ... days (cupboard half as often)")
    ax.set_ylabel("Brier score of P(low)  (lower is better)")
    ax.set_xticks([2, 4, 7, 14])
    ax.set_title("Fewer photos: the filter degrades more slowly")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "photo_frequency.png", dpi=150); plt.close(fig)


def onion_trace(sim) -> None:
    key = ("onion", "Shreya")
    evs = [e for e in sim.events if (e.item, e.owner) == key]
    days, mean, lo, hi, truth = [], [], [], [], []
    day = sim.start + timedelta(days=14)
    while day <= sim.end:
        m, v, _ = track(evs, day, usage_model(evs, "onion", day))
        a, b = filter_range(m, v)
        days.append((day - sim.start).days + 1); mean.append(m); lo.append(a); hi.append(b); truth.append(sim.truth[key][day])
        day += timedelta(days=1)
    photos = [e for e in evs if e.kind == "count" and (e.day - sim.start).days + 1 >= days[0]]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.fill_between(days, lo, hi, step="post", color=BLUE, alpha=0.15, label="80% range")
    ax.step(days, mean, where="post", c=BLUE, label="agent's estimate")
    ax.step(days, truth, where="post", c="black", lw=1.2, label="true stock")
    ax.scatter([(e.day - sim.start).days + 1 for e in photos], [e.amount for e in photos], marker="x", c=ORANGE, zorder=3,
               label="shelf photo (can miscount)")
    ax.axhline(item_info("onion")["low"], ls=":", c=GREY, lw=1, label="low line")
    ax.set_ylabel("onions"); ax.set_title("Shreya's onions in one test flat (flatmates quietly use some)")
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper right")
    ax.set_xlabel("day of the 8-week simulation"); fig.tight_layout(); fig.savefig(OUT / "onion_trace.png", dpi=150); plt.close(fig)


def double_buy_example(sim) -> None:
    """The first 'just in case' buy in test flat 1, after the 14-day warm-up, that the agent would have stopped."""
    for day, person, item in sim.duplicates:
        if (day - sim.start).days < 14:
            continue
        evs = [e for e in sim.events if (e.item, e.owner) == (item, "shared")]
        before = day - timedelta(days=1)
        m, v, _ = track(evs, before, usage_model(evs, item, before))
        if m > item_info(item)["low"]:
            a, b = filter_range(m, v)
            print(f"Day {(day - sim.start).days + 1} of 56: {person} buys {item} 'just in case'. The evening before, "
                  f"the agent estimated {fmt_amount(item, m)} (likely {fmt_amount(item, a)} to {fmt_amount(item, b)}); "
                  f"the true stock was {fmt_amount(item, sim.truth[(item, 'shared')][before])}.")
            return


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    sims = [simulate(seed=s, end=END) for s in TEST_SEEDS]
    reliability(sims); photo_plot(); onion_trace(sims[0]); double_buy_example(sims[0])
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.png"))))
