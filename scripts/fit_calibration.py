"""Calibrate the agent's probabilities on TRAINING flats, then check them on different TEST flats.

Step 1: choose the variance-inflation factor with the lowest Brier score on the training flats.
Step 2: histogram binning - on the training flats, how often was the stock really low when the raw
        model said p? Those (said, happened) pairs become CALIBRATION_MAP.
Step 3: report calibration on the test flats, before and after.

Run:  python scripts/fit_calibration.py
Then copy the printed values into pantry/estimator.py and pantry/stochastic.py.
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pantry.estimator as est  # noqa: E402
import pantry.stochastic as sto  # noqa: E402
from pantry.evaluate import KALMAN, calibration, daily_estimates  # noqa: E402
from pantry.simulate import simulate  # noqa: E402
from pantry.units import item_info  # noqa: E402

TRAIN_SEEDS = range(101, 121)
TEST_SEEDS = range(1, 11)
GRID = [1, 1.5, 2, 3, 4]
MAP_BINS = [0, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0001]
END = date(2026, 12, 3)


def kalman_rows(seeds) -> pd.DataFrame:
    d = pd.concat([daily_estimates(simulate(seed=s, end=END)) for s in seeds])
    d = d[d["method"] == KALMAN].copy()
    d["really_low"] = (d["truth"] <= [item_info(i)["low"] for i in d["item"]]).astype(float)
    return d


def brier(d: pd.DataFrame, col: str) -> float:
    return float(((d[col] - d["really_low"]) ** 2).mean())


def main() -> None:
    sto.CALIBRATION_MAP = [(0.0, 0.0), (1.0, 1.0)]   # identity while fitting
    scores = []
    for c in GRID:
        est.VAR_INFLATION = c
        scores.append((c, brier(kalman_rows(TRAIN_SEEDS), "p_raw")))
        print(f"inflation {c:>4}: Brier on training flats {scores[-1][1]:.4f}")
    best = min(scores, key=lambda r: r[1])[0]
    est.VAR_INFLATION = best

    train = kalman_rows(TRAIN_SEEDS)
    train["bin"] = pd.cut(train["p_raw"], MAP_BINS, right=False)
    g = train.groupby("bin", observed=True).agg(x=("p_raw", "mean"), y=("really_low", "mean"))
    pts, running = [(0.0, 0.0)], 0.0
    for x, y in zip(g["x"], g["y"]):
        running = max(running, y)                       # keep the map increasing
        pts.append((round(float(x), 3), round(float(running), 3)))
    pts.append((1.0, running))          # never claim more certainty than was ever observed
    print(f"\nVAR_INFLATION = {best}")
    print(f"CALIBRATION_MAP = {pts}\n")

    test = kalman_rows(TEST_SEEDS)
    print("Test flats, raw model:       Brier", round(brier(test, "p_raw"), 4))
    sto.CALIBRATION_MAP = pts
    test["p_low"] = [sto.calibrated(p) for p in test["p_raw"]]
    print("Test flats, recalibrated:    Brier", round(brier(test, "p_low"), 4))
    table, _ = calibration(test)
    print(table[["bin", "predicted", "actually_low", "days"]].to_string(index=False))


if __name__ == "__main__":
    main()
