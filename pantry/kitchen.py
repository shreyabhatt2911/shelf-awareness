"""The actions the agent can take. Each one reads or writes the pantry and returns plain data.

The LLM never changes stock itself: it can only call these functions, and every number it says
comes from what they return.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

from .db import Event, PantryDB
from .estimator import Estimate, kitchen_status
from .stochastic import calibrated, filter_p_run_out
from .units import fmt_amount, item_info, normalize_name, to_item_unit

RECIPES_PATH = Path(__file__).resolve().parent.parent / "data" / "recipes.json"


class Kitchen:
    def __init__(self, db: PantryDB, today: date | None = None, recipes_path: Path = RECIPES_PATH):
        self.db = db
        self._today = today
        self.recipes = json.loads(Path(recipes_path).read_text())

    @property
    def today(self) -> date:
        return self._today or self.db.last_day() or date.today()

    # ---------- reading ----------
    def status(self) -> list[Estimate]:
        return kitchen_status(self.db, self.today)

    @staticmethod
    def _describe(e: Estimate) -> dict:
        return {
            "item": e.item,
            "owner": e.owner,
            "estimated_amount": e.label,
            "likely_range_80pct": e.range_label,
            "low_line": fmt_amount(e.item, item_info(e.item)["low"]),
            "chance_at_or_below_low_line_now": round(e.p_low, 2),   # running low, NOT the chance it is empty
            "amount": round(e.amount, 2),
            "unit": item_info(e.item)["unit"],
            "last_photo_days_ago": e.days_since_count,
            "low": e.low,
            "may_be_going_off": e.expiring,
            "oldest_batch_bought": e.oldest_batch_day.isoformat() if e.oldest_batch_day else None,
        }

    def check_stock(self, item: str) -> dict:
        name = normalize_name(item)
        found = [self._describe(e) for e in self.status() if e.item == name]
        if not found:
            return {"item": name, "found": False, "note": "No record of this item in the kitchen."}
        return {"item": name, "found": True, "stocks": found,
                "note": "Amounts are estimates: last photo + receipts since - usual use."}

    def chance_of_running_out(self, item: str, days: int) -> dict:
        """P(the stock runs out within `days`), per owner, if nobody buys more (Poisson/normal model)."""
        name = normalize_name(item)
        out = []
        for e in self.status():
            if e.item != name or e.model is None:
                continue
            p = calibrated(filter_p_run_out(e.amount, e.var, e.model, days))
            out.append({"owner": e.owner, "estimated_now": e.label, "likely_range_80pct": e.range_label,
                        "chance_run_out": round(p, 2), "usual_use_per_day": round(e.model.rate, 2)})
        if not out:
            return {"item": name, "found": False}
        return {"item": name, "days": days, "stocks": out,
                "assumption": "Nobody buys more in that time. Use per day is random around the usual rate."}

    def low_stock(self, person: str | None = None) -> list[dict]:
        return [self._describe(e) for e in self.status()
                if e.low and (person is None or e.owner in (person, "shared"))]

    def expiring_soon(self) -> list[dict]:
        return [self._describe(e) for e in self.status() if e.expiring]

    def list_recipes(self, max_minutes: int | None = None, cook: str | None = None) -> list[dict]:
        out = []
        for r in self.recipes:
            if max_minutes and r["minutes"] > max_minutes:
                continue
            check = self.check_recipe(r["name"], cook=cook)
            out.append({"name": r["name"], "minutes": r["minutes"], "effort": r["effort"],
                        "serves": r["serves"], "missing": [m["item"] for m in check["missing"]],
                        "needs_borrowing": [m["item"] for m in check["ask_first"]]})
        return sorted(out, key=lambda r: (len(r["missing"]), len(r["needs_borrowing"]), r["minutes"]))

    def check_recipe(self, recipe: str | None = None, ingredients: list[dict] | None = None,
                     servings: float | None = None, cook: str | None = None) -> dict:
        """What is missing for a recipe? Own and shared stock can be used; someone else's means asking."""
        if recipe:
            match = next((r for r in self.recipes if r["name"].lower() == recipe.lower()), None) or \
                next((r for r in self.recipes if recipe.lower() in r["name"].lower()), None)
            if not match and not ingredients:
                return {"error": f"Unknown recipe '{recipe}'. Known: {[r['name'] for r in self.recipes]}"}
        else:
            match = None
        if match:
            ings, serves, name = match["ingredients"], match["serves"], match["name"]
        else:
            ings, serves, name = ingredients or [], servings or 1, recipe or "your recipe"
        scale = (servings or serves) / serves
        status = self.status()
        have, missing, ask_first = [], [], []
        for ing in ings:
            item = normalize_name(ing["item"])
            try:
                need = to_item_unit(item, ing["amount"] * scale, ing.get("unit", ""))
            except ValueError as exc:   # one ingredient we can't convert must not break the whole check
                missing.append({"item": item, "need": f"{ing['amount'] * scale:g} {ing.get('unit', '')}",
                                "note": f"Could not check this one: {exc}"})
                continue
            mine = sum(e.amount for e in status if e.item == item and e.owner in (cook, "shared")) \
                if cook else sum(e.amount for e in status if e.item == item)
            others = {e.owner: e.amount for e in status
                      if e.item == item and cook and e.owner not in (cook, "shared") and e.amount > 0}
            row = {"item": item, "need": fmt_amount(item, need, decimals=1), "have": fmt_amount(item, mine, decimals=1)}
            if mine + 1e-9 >= need:
                have.append(row)
            elif cook and mine + sum(others.values()) + 1e-9 >= need:
                row["belongs_to"] = [f"{o} ({fmt_amount(item, a)})" for o, a in others.items()]
                ask_first.append(row)
            else:
                row["short_by"] = fmt_amount(item, need - mine, decimals=1)
                missing.append(row)
        return {"recipe": name, "servings": servings or serves, "have": have,
                "ask_first": ask_first, "missing": missing}

    def shopping_list(self, person: str) -> list[dict]:
        return [{"item": e.item, "owner": e.owner, "left": e.label} for e in self.status()
                if e.low and e.owner in (person, "shared")]

    # ---------- writing ----------
    def _owner_for(self, item: str, person: str) -> str:
        owners = {o for i, o in self.db.stocks() if i == item}
        if "shared" in owners:
            return "shared"
        return person

    def log_use(self, item: str, amount: float, unit: str, person: str, owner: str | None = None) -> dict:
        name = normalize_name(item)
        qty = to_item_unit(name, amount, unit)
        owners = {o for i, o in self.db.stocks() if i == name}
        if owner is None:
            owner = person if person in owners else ("shared" if "shared" in owners else
                                                       (sorted(owners)[0] if owners else person))
        self.db.add(Event(self.today, "use", name, owner, qty, person=person, source="chat"))
        result = {"logged": f"{person} used {fmt_amount(name, qty)} of {owner}'s {name}"
                  if owner not in (person, "shared") else f"{person} used {fmt_amount(name, qty)} of {name}"}
        if owner not in (person, "shared"):
            result["tell_owner"] = f"Heads-up for {owner}: {person} used {fmt_amount(name, qty)} of your {name}."
        return result

    @staticmethod
    def _read_item(it: dict, amount_key: str) -> tuple[str, float]:
        """Name and amount in the item's own unit. Raises ValueError with a readable reason."""
        raw = it.get("item") or it.get("name")
        name = normalize_name(raw) if isinstance(raw, str) else ""
        if not name:
            raise ValueError("no item name")
        try:
            amount = float(it.get(amount_key))
        except (TypeError, ValueError):
            raise ValueError("the amount is missing or not a number") from None
        if not math.isfinite(amount) or amount < 0:
            raise ValueError("the amount is missing or not valid")
        unit = it.get("unit")
        return name, to_item_unit(name, amount, unit if isinstance(unit, str) else "")

    def add_purchase(self, items: list[dict], buyer: str, day: date | None = None) -> dict:
        """Save what can be saved. One unreadable item is reported, and does not block the others."""
        added, skipped, events = [], [], []
        for it in items:
            try:
                name, qty = self._read_item(it, "quantity")
                if qty <= 0:
                    raise ValueError("the amount must be more than zero")
            except ValueError as exc:
                skipped.append(f"{it.get('item') or it.get('name') or 'unnamed item'}: {exc}")
                continue
            owner = it.get("owner") or self._owner_for(name, buyer)
            events.append(Event(day or self.today, "purchase", name, owner, qty, person=buyer, source="receipt"))
            added.append(f"{fmt_amount(name, qty)} {'(shared)' if owner == 'shared' else 'for ' + owner}")
        self.db.add_many(events)
        return {"added": added, "skipped": skipped}

    def add_count(self, items: list[dict], owner: str, person: str, day: date | None = None) -> dict:
        """Record what a shelf photo saw. Items not seen are NOT set to zero: a photo can miss them."""
        events, added, skipped = [], [], []
        for it in items:
            try:
                name, qty = self._read_item(it, "amount")
            except ValueError as exc:
                skipped.append(f"{it.get('item') or it.get('name') or 'unnamed item'}: {exc}")
                continue
            events.append(Event(day or self.today, "count", name, owner, qty, person=person, source="photo"))
            added.append(f"{name}: {fmt_amount(name, qty)}")
        self.db.add_many(events)
        return {"added": added, "skipped": skipped}
