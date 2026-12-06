"""Item names and units: turn whatever a receipt, photo or recipe says into one name and one unit.

Every item is stored in a single canonical unit: pieces ("pcs"), grams ("g") or millilitres ("ml").
A recipe that asks for "200 g onion" and a pantry that counts "3 onions" can then be compared,
using the typical weight of one piece.
"""

from __future__ import annotations

import re

# name -> canonical unit, grams per piece (for pcs items), shelf life in days,
# where it is kept, and the low-stock line in the canonical unit.
CATALOG: dict[str, dict] = {
    "onion": {"unit": "pcs", "grams": 150, "shelf_days": 30, "place": "cupboard", "low": 2},
    "egg": {"unit": "pcs", "grams": 60, "shelf_days": 21, "place": "fridge", "low": 3},
    "milk": {"unit": "ml", "shelf_days": 7, "place": "fridge", "low": 500},
    "chicken": {"unit": "g", "shelf_days": 90, "place": "freezer", "low": 250},
    "rice": {"unit": "g", "shelf_days": 365, "place": "cupboard", "low": 300},
    "tomato": {"unit": "pcs", "grams": 120, "shelf_days": 7, "place": "fridge", "low": 2},
    "garlic": {"unit": "pcs", "grams": 50, "shelf_days": 60, "place": "cupboard", "low": 1},
    "ginger": {"unit": "g", "shelf_days": 21, "place": "fridge", "low": 30},
    "yogurt": {"unit": "ml", "shelf_days": 10, "place": "fridge", "low": 200},
    "spinach": {"unit": "g", "shelf_days": 5, "place": "fridge", "low": 100},
    "pasta": {"unit": "g", "shelf_days": 365, "place": "cupboard", "low": 250},
    "cheese": {"unit": "g", "shelf_days": 21, "place": "fridge", "low": 100},
    "butter": {"unit": "g", "shelf_days": 60, "place": "fridge", "low": 50},
    "bread": {"unit": "pcs", "grams": 800, "shelf_days": 4, "place": "cupboard", "low": 1},
    "potato": {"unit": "pcs", "grams": 200, "shelf_days": 30, "place": "cupboard", "low": 2},
    "bell pepper": {"unit": "pcs", "grams": 160, "shelf_days": 7, "place": "fridge", "low": 1},
    "lentils": {"unit": "g", "shelf_days": 365, "place": "cupboard", "low": 200},
}

# Dutch and English spellings seen on Albert Heijn / Jumbo receipts and in recipes.
SYNONYMS: dict[str, str] = {
    "ui": "onion", "uien": "onion", "onions": "onion", "rode ui": "onion", "red onion": "onion",
    "ei": "egg", "eieren": "egg", "eggs": "egg", "scharreleieren": "egg", "vrije uitloop eieren": "egg",
    "melk": "milk", "halfvolle melk": "milk", "volle melk": "milk", "magere melk": "milk",
    "kip": "chicken", "kipfilet": "chicken", "kippendijen": "chicken", "chicken breast": "chicken",
    "chicken thighs": "chicken", "chicken thigh": "chicken", "chicken fillet": "chicken",
    "chicken thigh fillet": "chicken", "chicken breast fillet": "chicken", "kipdijfilet": "chicken",
    "rijst": "rice", "basmati rijst": "rice", "basmati rice": "rice",
    "tomaat": "tomato", "tomaten": "tomato", "tomatoes": "tomato", "trostomaten": "tomato",
    "knoflook": "garlic", "gember": "ginger",
    "yoghurt": "yogurt", "griekse yoghurt": "yogurt", "greek yogurt": "yogurt", "curd": "yogurt",
    "dahi": "yogurt",
    "spinazie": "spinach", "kaas": "cheese", "geraspte kaas": "cheese", "boter": "butter",
    "brood": "bread", "volkoren brood": "bread", "aardappel": "potato", "aardappelen": "potato",
    "potatoes": "potato", "paprika": "bell pepper", "bell peppers": "bell pepper",
    "linzen": "lentils", "rode linzen": "lentils", "dal": "lentils", "masoor dal": "lentils",
    "spaghetti": "pasta", "penne": "pasta",
}

# unit spelling -> (canonical unit, multiplier)
UNIT_ALIASES: dict[str, tuple[str, float]] = {
    "g": ("g", 1), "gr": ("g", 1), "gram": ("g", 1), "grams": ("g", 1),
    "kg": ("g", 1000), "kilo": ("g", 1000),
    "ml": ("ml", 1), "cl": ("ml", 10), "dl": ("ml", 100), "l": ("ml", 1000), "liter": ("ml", 1000),
    "litre": ("ml", 1000), "liters": ("ml", 1000), "litres": ("ml", 1000), "ltr": ("ml", 1000),
    "kgs": ("g", 1000), "kilos": ("g", 1000), "kilogram": ("g", 1000), "kilograms": ("g", 1000),
    "gramme": ("g", 1), "grammes": ("g", 1),
    "millilitre": ("ml", 1), "millilitres": ("ml", 1), "milliliter": ("ml", 1), "milliliters": ("ml", 1),
    "pcs": ("pcs", 1), "pc": ("pcs", 1), "piece": ("pcs", 1), "pieces": ("pcs", 1), "st": ("pcs", 1),
    "stuk": ("pcs", 1), "stuks": ("pcs", 1), "x": ("pcs", 1), "": ("pcs", 1), "whole": ("pcs", 1),
    "clove": ("pcs", 0.1), "cloves": ("pcs", 0.1),  # a garlic clove is roughly a tenth of a bulb
    "dozen": ("pcs", 12),
    "tbsp": ("g", 15), "tsp": ("g", 5), "cup": ("ml", 240), "cups": ("ml", 240),
}


def normalize_name(name: str) -> str:
    """Lower-case, trim, singularise simple plurals and map Dutch/English synonyms to one name."""
    n = re.sub(r"\s+", " ", (name or "").strip().lower())
    n = re.sub(r"[^a-z0-9 \-]", "", n)
    if n in SYNONYMS:
        return SYNONYMS[n]
    if n in CATALOG:
        return n
    for suffix in ("es", "s"):
        if n.endswith(suffix) and n[: -len(suffix)] in CATALOG:
            return n[: -len(suffix)]
    return n


def item_info(item: str) -> dict:
    """Catalog entry for an item, with sensible defaults for items the catalog does not know."""
    return CATALOG.get(item, {"unit": "pcs", "shelf_days": 14, "place": "fridge", "low": 0})


def to_item_unit(item: str, amount: float, unit: str) -> float:
    """Convert an amount in any unit into the item's canonical unit.

    Example: 300 g of onion -> 2.0 pcs (an onion weighs about 150 g); 1 kg of chicken -> 1000 g.
    """
    info = item_info(item)
    target = info["unit"]
    u = (unit or "").strip().lower().rstrip(".")
    base_unit, mult = UNIT_ALIASES.get(u, (u, 1.0))
    value = float(amount) * mult
    if base_unit == target:
        return value
    grams_per_piece = info.get("grams")
    if base_unit == "g" and target == "pcs" and grams_per_piece:
        return value / grams_per_piece
    if base_unit == "pcs" and target == "g" and grams_per_piece:
        return value * grams_per_piece
    if {base_unit, target} == {"g", "ml"}:  # treat 1 ml as 1 g for liquids like milk and yogurt
        return value
    if base_unit == "pcs" and target in ("g", "ml"):
        # e.g. "1 milk" on a receipt usually means a 1 litre carton; "1 cheese" a 400 g pack
        pack = {"milk": 1000, "yogurt": 500, "cheese": 400, "butter": 250, "rice": 1000,
                "pasta": 500, "lentils": 500, "spinach": 300, "ginger": 100, "chicken": 500}
        return value * pack.get(item, 1)
    raise ValueError(f"Cannot convert {amount} {unit} of {item} to {target}")


NOUNS = {"bread": ("loaf of bread", "loaves of bread"), "garlic": ("garlic bulb", "garlic bulbs")}


def noun(item: str, n: float) -> str:
    one, many = NOUNS.get(item, (item, item + ("es" if item.endswith("o") else "s")))
    return one if n == 1 else many


def fmt_amount(item: str, value: float, decimals: int = 0) -> str:
    """Human-friendly amount in the item's canonical unit, e.g. '2 onions', '750 ml', '1.2 kg'.

    Counted items are rounded to whole pieces unless decimals is set (a recipe can need half an onion).
    """
    unit = item_info(item)["unit"]
    if unit == "pcs":
        v = round(value, decimals) if decimals else round(value)
        v = int(v) if v == int(v) else v
        return f"{v} {noun(item, v)}"
    if value >= 1000:
        return f"{value / 1000:.1f} {'kg' if unit == 'g' else 'l'}"
    return f"{round(value)} {unit}"


def fmt_range(item: str, lo: float, hi: float) -> str:
    """'1 to 3 onions', '200 to 450 g'."""
    a, b = fmt_amount(item, lo), fmt_amount(item, hi)
    if a == b:
        return a
    unit = item_info(item)["unit"]
    if unit == "pcs":
        return f"{round(lo)} to {b}"
    return f"{a} to {b}"
