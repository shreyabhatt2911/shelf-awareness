import json
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from pantry.agent import run_agent
from pantry.db import Event, PantryDB
from pantry.estimator import estimate, learn_rate, track, usage_model
from pantry.evaluate import calibration, daily_estimates, load_simulation
from pantry.kitchen import Kitchen
from pantry.llm import parse_json, read_receipt, receipt_check
from pantry.simulate import simulate
from pantry.stochastic import UsageModel, calibrated, filter_p_run_out, poisson_cdf, prob_use_at_least
from pantry.units import fmt_amount, normalize_name, to_item_unit

D0 = date(2026, 11, 1)


# ---------- units ----------
def test_dutch_names_and_units():
    assert normalize_name("Uien") == "onion"
    assert normalize_name("HALFVOLLE MELK") == "milk"
    assert normalize_name("tomatoes") == "tomato"
    assert to_item_unit("onion", 300, "g") == pytest.approx(2.0)
    assert to_item_unit("milk", 1, "l") == 1000
    assert to_item_unit("garlic", 4, "cloves") == pytest.approx(0.4)
    assert fmt_amount("tomato", 2) == "2 tomatoes"
    assert to_item_unit("milk", 2, "litres") == 2000 and to_item_unit("rice", 2, "kilos") == 2000
    assert normalize_name("chicken thigh fillet") == "chicken"


# ---------- estimator ----------
def _onion_history():
    # counts every 4 days, 4 onions used per 4 days -> 1 onion a day
    return [Event(D0, "count", "onion", "Shreya", 10),
            Event(D0 + timedelta(4), "count", "onion", "Shreya", 6),
            Event(D0 + timedelta(5), "purchase", "onion", "Shreya", 6),
            Event(D0 + timedelta(8), "count", "onion", "Shreya", 8)]


def test_learns_usage_rate_from_counts_and_receipts():
    rate, days = learn_rate(_onion_history())
    assert days == 8 and rate == pytest.approx(1.0)


def test_estimate_subtracts_usual_use_between_photos():
    est, rate, last = estimate(_onion_history(), D0 + timedelta(10))
    assert last.amount == 8 and est == pytest.approx(6.0)


def test_kalman_filter_fuses_photo_with_prediction():
    evs = _onion_history()
    model = usage_model(evs, "onion", D0 + timedelta(8))
    mean, var, _ = track(evs, D0 + timedelta(10), model)
    assert 4.5 < mean < 7.5 and var > 0


def test_logged_use_is_not_counted_twice():
    evs = _onion_history() + [Event(D0 + timedelta(9), "use", "onion", "Shreya", 1, person="Shreya")]
    model = usage_model(evs, "onion", D0 + timedelta(10))
    no_log, _, _ = track(_onion_history(), D0 + timedelta(10), model)
    with_log, _, _ = track(evs, D0 + timedelta(10), model)
    assert with_log == pytest.approx(no_log)          # 1 logged onion = the usual 1 a day


# ---------- stochastic ----------
def test_poisson_probabilities():
    assert poisson_cdf(0, 2.0) == pytest.approx(0.1353, abs=1e-4)
    m = UsageModel("poisson", rate=1.0, var=1.0)
    # P(N(2) >= 3) for Poisson(2) = 1 - P(N <= 2) = 0.3233
    assert prob_use_at_least(m, 3, 2) == pytest.approx(0.3233, abs=1e-4)


def test_run_out_probability_grows_with_time():
    m = UsageModel("poisson", rate=0.6, var=0.6)
    p = [filter_p_run_out(3.0, 0.5, m, h) for h in (1, 3, 7)]
    assert p[0] < p[1] < p[2] <= 1


def test_calibration_map_is_increasing():
    ps = [calibrated(x / 20) for x in range(21)]
    assert all(a <= b + 1e-12 for a, b in zip(ps, ps[1:]))


def test_simulation_is_reproducible_and_evaluable():
    a, b = simulate(seed=3, end=D0 + timedelta(55)), simulate(seed=3, end=D0 + timedelta(55))
    assert [e.__dict__ for e in a.events] == [e.__dict__ for e in b.events]
    df = daily_estimates(a)
    table, scores = calibration(df)
    assert not table.empty and (scores["Brier score, probability"] < 0.25).all()


# ---------- kitchen ----------
@pytest.fixture
def kitchen():
    db = PantryDB(":memory:")
    load_simulation(db, simulate(seed=7, end=D0 + timedelta(55)))
    return Kitchen(db, today=D0 + timedelta(55))


def test_kitchen_answers(kitchen):
    milk = kitchen.check_stock("melk")
    assert milk["found"] and milk["stocks"][0]["owner"] == "shared"
    check = kitchen.check_recipe("chicken curry", cook="Shreya")
    assert {r["item"] for r in check["have"] + check["missing"] + check["ask_first"]} >= {"chicken", "onion"}
    risk = kitchen.chance_of_running_out("onion", 3)
    assert 0 <= risk["stocks"][0]["chance_run_out"] <= 1


def test_using_someone_elses_food_tells_them(kitchen):
    res = kitchen.log_use("onion", 2, "pcs", person="Flatmate A")
    assert "tell_owner" in res and "Shreya" in res["tell_owner"]


# ---------- LLM layer, with a fake model ----------
def _msg(content=None, tool_calls=None):
    m = SimpleNamespace(content=content, tool_calls=tool_calls, role="assistant")
    calls = [{"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
             for c in (tool_calls or [])] or None
    m.model_dump = lambda exclude_none=True: {k: v for k, v in
                                              {"role": "assistant", "content": content, "tool_calls": calls}.items()
                                              if v is not None}
    return SimpleNamespace(choices=[SimpleNamespace(message=m)])


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return self.replies.pop(0)


def test_agent_calls_tools_then_answers(kitchen):
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name="check_stock", arguments=json.dumps({"item": "milk"})))
    client = FakeClient([_msg(tool_calls=[call]), _msg(content="Yes, there's milk.")])
    reply = run_agent(kitchen, client, "fake", "Do we have milk?", "Shreya")
    assert reply.text == "Yes, there's milk."
    assert reply.trace[0]["tool"] == "check_stock" and reply.trace[0]["result"]["found"]
    sent = client.calls[1]["messages"]
    tool_idx = next(i for i, m in enumerate(sent) if m["role"] == "tool")
    assert sent[tool_idx - 1]["tool_calls"][0]["id"] == sent[tool_idx]["tool_call_id"] == "c1"


def test_receipt_reader_retries_when_lines_do_not_add_up():
    bad = {"total_eur": 5.0, "lines": [{"item_english": "milk", "quantity": 1, "unit": "l", "price_eur": 1.19}]}
    good = {"total_eur": 5.0, "lines": [{"item_english": "milk", "quantity": 1, "unit": "l", "price_eur": 1.19},
                                        {"item_english": "onion", "quantity": 1, "unit": "kg", "price_eur": 3.81}]}
    client = FakeClient([_msg(content="```json\n" + json.dumps(bad) + "\n```"), _msg(content=json.dumps(good))])
    res = read_receipt(b"img", "image/png", client, "fake")
    assert res.attempts == 2 and res.check_passed
    assert "3.81" in client.calls[1]["messages"][-1]["content"] or "difference" in client.calls[1]["messages"][-1]["content"]
    assert receipt_check(good)[0] is True and parse_json("noise {\"a\": 1} noise") == {"a": 1}


# ---------- one bad item must not block the rest ----------
def test_bad_items_are_reported_and_good_ones_saved_on_the_receipt_date():
    k = Kitchen(PantryDB(":memory:"), today=D0)
    res = k.add_purchase([{"item": "carrot", "quantity": 1, "unit": "kg"},
                          {"item": "onion", "quantity": float("nan"), "unit": "pcs"},
                          {"item": float("nan"), "quantity": 1, "unit": "pcs"},
                          {"item": "milk", "quantity": 1, "unit": "l"}], buyer="Shreya", day=D0 - timedelta(1))
    assert len(res["added"]) == 1 and len(res["skipped"]) == 3
    assert [(e.item, e.day) for e in k.db.events()] == [("milk", D0 - timedelta(1))]


def test_recipe_check_survives_an_ingredient_it_cannot_convert():
    kitchen = Kitchen(PantryDB(":memory:"), today=D0)
    kitchen.add_purchase([{"item": "rice", "quantity": 1, "unit": "kg"}], buyer="Shreya")
    res = kitchen.check_recipe(ingredients=[{"item": "carrot", "amount": 200, "unit": "g"},
                                            {"item": "rice", "amount": 1, "unit": "g"}], cook="Shreya")
    assert "carrot" in [m["item"] for m in res["missing"]] and "rice" in [h["item"] for h in res["have"]]
