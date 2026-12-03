"""A simulated flat of three people, so the agent can be built and tested without real flatmates.

The simulation knows the TRUE stock of every item on every day. The pantry only sees what a real
flat would produce: receipts on shopping days, shelf photos every few days (which sometimes miss
an item or miscount it), and the odd "used 3 onions" message. Comparing the estimator's guess with
the true stock tells us how accurate the agent is.

Built-in habits that cause the problems this project is about:
  * shared milk and bread get bought twice because nobody knows someone else already bought them
  * flatmates quietly use Shreya's onions
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import date, timedelta

from .db import Event
from .units import item_info

PEOPLE = ["Shreya", "Flatmate A", "Flatmate B"]

# (item, owner): average use per day in the item's canonical unit, pack size bought, packs per shop
HABITS: dict[tuple[str, str], dict] = {
    ("onion", "Shreya"): {"rate": 0.6, "pack": 6},
    ("chicken", "Shreya"): {"rate": 70, "pack": 500},
    ("rice", "Shreya"): {"rate": 90, "pack": 1000},
    ("tomato", "Shreya"): {"rate": 0.4, "pack": 6},
    ("ginger", "Shreya"): {"rate": 4, "pack": 100},
    ("yogurt", "Shreya"): {"rate": 40, "pack": 500},
    ("garlic", "Shreya"): {"rate": 0.1, "pack": 3},
    ("lentils", "Shreya"): {"rate": 40, "pack": 500},
    ("pasta", "Flatmate A"): {"rate": 70, "pack": 500},
    ("cheese", "Flatmate A"): {"rate": 20, "pack": 400},
    ("tomato", "Flatmate A"): {"rate": 0.5, "pack": 6},
    ("spinach", "Flatmate A"): {"rate": 30, "pack": 300},
    ("egg", "Flatmate B"): {"rate": 0.9, "pack": 10},
    ("potato", "Flatmate B"): {"rate": 0.6, "pack": 8},
    ("butter", "Flatmate B"): {"rate": 10, "pack": 250},
    ("bell pepper", "Flatmate B"): {"rate": 0.3, "pack": 3},
    ("milk", "shared"): {"rate": 300, "pack": 1000},
    ("bread", "shared"): {"rate": 0.25, "pack": 1},
}
BORROWED = {("onion", "Shreya"): 0.25}       # extra daily use by flatmates who don't say so
SHOP_DAY = {"Shreya": 0, "Flatmate A": 2, "Flatmate B": 5}   # weekday of the big weekly shop
TARGET_DAYS = 9          # people restock to about this many days of use
SHARED_GUESS_PROB = 0.35  # chance someone buys a shared item "just in case" without checking


@dataclass
class SimResult:
    start: date
    end: date
    events: list[Event]
    truth: dict[tuple[str, str], dict[date, float]]
    duplicates: list[tuple[date, str, str]] = field(default_factory=list)   # (day, person, item)


def _draw_use(rng: random.Random, item: str, mean: float) -> float:
    """One day's use: whole pieces for counted items, a lumpy amount for weighed ones."""
    if item_info(item)["unit"] == "pcs":
        # Poisson draw for counted items
        lam, k, p = mean, 0, 1.0
        threshold = math.exp(-lam)
        while True:
            p *= rng.random()
            if p <= threshold:
                return float(k)
            k += 1
    cooks_today = rng.random() < 0.65
    return mean / 0.65 * rng.uniform(0.6, 1.4) if cooks_today else 0.0


def _observe(rng: random.Random, item: str, true_amount: float, noise: float) -> float:
    """What a shelf photo reports: pieces are usually counted right, liquids and packs only roughly."""
    if item_info(item)["unit"] == "pcs":
        err = rng.choice([-1, 0, 0, 0, 0, 0, 1]) if true_amount > 0 else 0
        return max(0.0, round(true_amount) + err)
    return max(0.0, round(true_amount * (1 + rng.gauss(0, noise)), -1))


def simulate(days: int = 56, seed: int = 7, end: date | None = None, photo_every_fridge: int = 4,
             photo_every_cupboard: int = 7, miss_prob: float = 0.12, noise: float = 0.15,
             log_prob: float = 0.08) -> SimResult:
    rng = random.Random(seed)
    end = end or date.today()
    start = end - timedelta(days=days - 1)
    stock = {k: h["rate"] * TARGET_DAYS for k, h in HABITS.items()}
    truth: dict[tuple[str, str], dict[date, float]] = {k: {} for k in HABITS}
    events: list[Event] = []
    duplicates: list[tuple[date, str, str]] = []

    # Day 0: one full inventory round of photos so the pantry starts from a real count.
    for (item, owner), amount in stock.items():
        events.append(Event(start, "count", item, owner, _observe(rng, item, amount, noise),
                            person="Shreya", source="photo"))

    for d in range(days):
        day = start + timedelta(days=d)

        # 1. People use things. Nobody logs this, apart from the odd unusual amount.
        for key, h in HABITS.items():
            item, owner = key
            use = _draw_use(rng, item, h["rate"] + BORROWED.get(key, 0.0))
            use = min(use, stock[key])
            stock[key] -= use
            if use > 0 and rng.random() < log_prob and owner != "shared":
                events.append(Event(day, "use", item, owner, round(use, 1), person=owner,
                                    source="chat", note="logged by hand"))

        # 2. Shopping. Own items: restock when running low. Shared items: often bought blind.
        for person in PEOPLE:
            if day.weekday() != SHOP_DAY[person]:
                continue
            for key, h in HABITS.items():
                item, owner = key
                low = item_info(item)["low"]
                if owner == person:
                    if stock[key] <= max(low, h["rate"] * 4):
                        packs = max(1, round((h["rate"] * TARGET_DAYS - stock[key]) / h["pack"]))
                        amount = packs * h["pack"]
                        stock[key] += amount
                        events.append(Event(day, "purchase", item, owner, amount, person=person,
                                            source="receipt"))
                elif owner == "shared":
                    really_low = stock[key] <= max(low, h["rate"] * 2)
                    if really_low or rng.random() < SHARED_GUESS_PROB:
                        if not really_low:
                            duplicates.append((day, person, item))
                        stock[key] += h["pack"]
                        events.append(Event(day, "purchase", item, owner, h["pack"], person=person,
                                            source="receipt"))

        # 3. Shelf photos at the end of the day. A photo can miss an item completely.
        for key in HABITS:
            item, owner = key
            every = photo_every_cupboard if item_info(item)["place"] == "cupboard" else photo_every_fridge
            if d > 0 and d % every == 0 and rng.random() > miss_prob:
                events.append(Event(day, "count", item, owner, _observe(rng, item, stock[key], noise),
                                    person="Shreya", source="photo"))

        for key in HABITS:
            truth[key][day] = stock[key]

    return SimResult(start=start, end=end, events=events, truth=truth, duplicates=duplicates)
