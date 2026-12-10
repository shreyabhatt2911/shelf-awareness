"""Reproduce the results table in the README: every method scored on the 10 held-out test flats.

The test flats (seeds 1-10) are never used for calibration, which is fitted on seeds 101-120
(scripts/fit_calibration.py). Each flat is simulated for 8 weeks; scores are averaged over the flats.

Run:  python scripts/evaluate_test_flats.py
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pantry.evaluate import METHODS, calibration, daily_estimates, duplicates_prevented, summarise  # noqa: E402
from pantry.simulate import simulate  # noqa: E402

TEST_SEEDS = range(1, 11)
END = date(2026, 12, 3)   # fixed, so the numbers do not change with the day you run it


def main() -> None:
    sims = [simulate(seed=s, end=END) for s in TEST_SEEDS]
    daily = [daily_estimates(s) for s in sims]

    table = pd.concat([summarise(d) for d in daily]).groupby("method", sort=False).mean().reindex(METHODS)
    print(f"Averaged over {len(sims)} test flats:\n")
    print(table.round(2).to_string())

    cal, brier = calibration(pd.concat(daily))
    print("\nBrier scores (lower is better):\n" + brier.to_string(index=False))
    print("\nCalibration of the agent's probabilities:\n" +
          cal[cal["method"] == METHODS[0]][["bin", "predicted", "actually_low", "days"]].to_string(index=False))

    stopped, total = map(sum, zip(*(duplicates_prevented(s) for s in sims)))
    print(f"\n'Just in case' buys of shared items: {total}; the agent would have stopped {stopped}.")


if __name__ == "__main__":
    main()
