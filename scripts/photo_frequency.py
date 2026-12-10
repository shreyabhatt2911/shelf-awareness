"""How much does accuracy depend on how often someone photographs the shelves?

Re-runs the test-flat evaluation (seeds 1-10) with fewer or more shelf photos. The calibration
map is kept as fitted at the default schedule (fridge every 4 days, cupboard every 7).

Run:  python scripts/photo_frequency.py
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pantry.evaluate import KALMAN, LAST_PHOTO, calibration, daily_estimates, summarise  # noqa: E402
from pantry.simulate import simulate  # noqa: E402

TEST_SEEDS = range(1, 11)
END = date(2026, 12, 3)
SCHEDULES = [(2, 4), (4, 7), (7, 14), (14, 28)]   # (fridge every n days, cupboard every n days)


def run() -> pd.DataFrame:
    rows = []
    for fridge, cupboard in SCHEDULES:
        daily = [daily_estimates(simulate(seed=s, end=END, photo_every_fridge=fridge, photo_every_cupboard=cupboard))
                 for s in TEST_SEEDS]
        summary = pd.concat([summarise(d) for d in daily]).groupby("method").mean()
        _, brier = calibration(pd.concat(daily))
        brier = brier.set_index("method")["Brier score, probability"]
        for method in (KALMAN, LAST_PHOTO):
            rows.append({"fridge photo every (days)": fridge, "cupboard photo every (days)": cupboard,
                         "method": method,
                         "median error %": round(summary.loc[method, "median error (% of usual stock)"], 1),
                         "alerts caught": round(summary.loc[method, "low-stock alerts caught (recall)"], 2),
                         "alerts right": round(summary.loc[method, "alerts that were right (precision)"], 2),
                         "Brier": round(float(brier[method]), 3)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(run().to_string(index=False))
