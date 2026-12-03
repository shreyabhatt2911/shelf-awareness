"""Flat kitchen agent: a shared-pantry assistant for a student flat.

Run:  streamlit run app.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from pantry.agent import run_agent
from pantry.db import PantryDB
from pantry.evaluate import (KALMAN, LAST_PHOTO, NO_HABITS, calibration, daily_estimates, duplicates_prevented,
                             load_simulation, summarise)
from pantry.kitchen import Kitchen
from pantry.llm import describe_error, get_client, read_receipt, read_shelf, test_connection
from pantry.simulate import simulate

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "pantry.db"
SAMPLE_RECEIPT = ROOT / "data" / "samples" / "sample_receipt.png"
SEED = 7

st.set_page_config(page_title="Flat kitchen agent", layout="wide")


@st.cache_resource
def get_db() -> PantryDB:
    return PantryDB(DB_PATH)


@st.cache_data(show_spinner="Simulating 8 weeks in the flat...")
def evaluation(seed: int, end: date):
    sim = simulate(seed=seed, end=end)
    df = daily_estimates(sim)
    events = pd.DataFrame([e.__dict__ for e in sim.events])
    return df, summarise(df), duplicates_prevented(sim), events, calibration(df)


def load_demo(db: PantryDB) -> None:
    load_simulation(db, simulate(seed=SEED, end=date.today()))
    st.session_state.pop("history", None)
    st.session_state.pop("chat", None)


def show_saved(key: str) -> None:
    """Show once, after the rerun, what was saved and what was not."""
    saved = st.session_state.pop(key, None)
    if saved and saved["added"]:
        st.success("Saved: " + "; ".join(saved["added"]))
    if saved and saved["skipped"]:
        st.warning("Not saved: " + "; ".join(saved["skipped"]))


db = get_db()
if not db.people():
    load_demo(db)
kitchen = Kitchen(db, today=date.today())
client, model = get_client()

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Flat kitchen agent")
    person = st.selectbox("I am", db.people())
    st.caption("Demo data: a simulated flat of three people over the last 8 weeks.")
    if st.button("Reset to the simulated flat"):
        load_demo(db)
        st.rerun()
    st.divider()
    if client:
        st.success(f"LLM key found. Model: {model}")
        if st.button("Test the connection"):
            with st.spinner("Testing..."):
                for name, ok, info in test_connection(client, model):
                    (st.success if ok else st.error)(f"**{name}**: {info}")
    else:
        st.warning("No API key yet. Open the .env file in the project folder and replace "
                   "'paste-your-key-here' with your key from Google AI Studio, then save. "
                   "The kitchen view and the accuracy tab work without it.")

tab_chat, tab_now, tab_receipt, tab_shelf, tab_eval = st.tabs(
    ["Chat", "Kitchen now", "Add a receipt", "Add a shelf photo", "How accurate is it?"])

# ---------------- chat ----------------
with tab_chat:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("chat", [])
    examples = ["Do we have milk?", "I'm making chicken curry tonight", "I'm tired, what can I make in 15 minutes?",
                "What should I buy today?", "Is anything about to go off?"]
    cols = st.columns(len(examples))
    clicked = next((ex for ex, c in zip(examples, cols) if c.button(ex, width="stretch")), None)
    for role, text, trace in st.session_state.chat:
        with st.chat_message(role):
            st.markdown(text)
            if trace:
                with st.expander(f"What the agent did ({len(trace)} tool calls)"):
                    st.json(trace)
    prompt = st.chat_input(f"Message the kitchen as {person}...") or clicked
    if prompt:
        if not client:
            st.error("Add an LLM key to .env first (see README).")
        else:
            st.session_state.chat.append(("user", prompt, None))
            with st.spinner("Checking the kitchen..."):
                try:
                    reply = run_agent(kitchen, client, model, prompt, person, st.session_state.history)
                    st.session_state.history = reply.messages[1:]   # keep everything but the system prompt
                    st.session_state.chat.append(("assistant", reply.text, reply.trace))
                except Exception as exc:
                    st.session_state.chat.append(("assistant", describe_error(exc), None))
            st.rerun()

# ---------------- kitchen now ----------------
with tab_now:
    rows = []
    for e in kitchen.status():
        state = "Low" if e.low else ("May go off" if e.expiring else "OK")
        rows.append({"item": e.item, "owner": e.owner, "estimated": e.label,
                     "likely range (80%)": e.range_label, "chance it's low": f"{e.p_low:.0%}",
                     "status": state, "last photo (days ago)": e.days_since_count,
                     "usual use per day": round(e.rate, 2)})
    df_now = pd.DataFrame(rows)
    if df_now.empty:
        st.info("The kitchen is empty. Add a receipt or a shelf photo.")
    else:
        order = {"Low": 0, "May go off": 1, "OK": 2}
        df_now = df_now.sort_values(["status", "item"], key=lambda s: s.map(order) if s.name == "status" else s)
        c1, c2, c3 = st.columns(3)
        c1.metric("Items running low", int((df_now["status"] == "Low").sum()))
        c2.metric("May go off soon", int((df_now["status"] == "May go off").sum()))
        c3.metric("Stocks tracked", len(df_now))
        st.dataframe(df_now, hide_index=True, width="stretch")
        st.caption("A Kalman filter fuses each shelf photo with a prediction (receipts in, usual use out). "
                   "Use is modelled as a Poisson process for counted items and as normal for weighed ones, "
                   "which gives the range and the chance of being low.")

# ---------------- receipt ----------------
with tab_receipt:
    buyer = st.selectbox("Who bought this?", db.people(), index=db.people().index(person), key="buyer")
    up = st.file_uploader("Receipt photo", type=["jpg", "jpeg", "png"], key="receipt_up",
                          on_change=lambda: st.session_state.pop("receipt", None))
    use_sample = st.button("Try the sample test receipt") if SAMPLE_RECEIPT.exists() else False
    image, mime = None, None
    if up:
        st.image(up.getvalue(), width=320)
        # Only read on a click: Streamlit reruns this script on every interaction.
        if st.button("Read this receipt"):
            image, mime = up.getvalue(), up.type
    if use_sample:
        image, mime = SAMPLE_RECEIPT.read_bytes(), "image/png"
    if image is not None:
        if use_sample:
            st.image(image, width=320)
        st.session_state.pop("receipt", None)
        st.session_state.pop("receipt_edit", None)
        if not client:
            st.error("Add an LLM key to .env first (see README).")
        else:
            with st.spinner("Reading the receipt..."):
                try:
                    st.session_state.receipt = read_receipt(image, mime, client, model)
                except Exception as exc:
                    st.error(f"Could not read the receipt. {describe_error(exc)}")
    res = st.session_state.get("receipt")
    if res:
        (st.success if res.check_passed else st.warning)(
            f"{res.check_message} (read {res.attempts} time{'s' if res.attempts > 1 else ''})")
        lines = [l for l in res.data.get("lines", []) if l.get("is_food", True)]
        edited = st.data_editor(pd.DataFrame(lines, columns=["name_on_receipt", "item_english", "quantity",
                                                             "unit", "price_eur"]),
                                hide_index=True, width="stretch", key="receipt_edit")
        try:
            found_day = min(date.fromisoformat(str(res.data.get("date"))), date.today())
        except ValueError:
            found_day = date.today()
            st.warning("No readable date on the receipt. Check the date below.")
        bought_on = st.date_input("Bought on", value=found_day, max_value=date.today())
        if st.button("Add to the pantry", type="primary"):
            items = [{"item": r.item_english, "quantity": r.quantity, "unit": r.unit}
                     for r in edited.itertuples() if r.item_english]
            st.session_state.receipt_saved = kitchen.add_purchase(items, buyer=buyer, day=bought_on)
            st.session_state.pop("receipt")
            st.rerun()
    show_saved("receipt_saved")

# ---------------- shelf photo ----------------
with tab_shelf:
    owners = db.people() + ["shared"]
    shelf_owner = st.selectbox("Whose shelf is this?", owners, index=owners.index(person))
    up2 = st.file_uploader("Shelf photo (fridge or cupboard)", type=["jpg", "jpeg", "png"], key="shelf_up",
                           on_change=lambda: st.session_state.pop("shelf", None))
    if up2:
        st.image(up2.getvalue(), width=360)
        if not client:
            st.error("Add an LLM key to .env first (see README).")
        elif st.button("Read this shelf"):
            with st.spinner("Looking at the shelf..."):
                try:
                    st.session_state.shelf = read_shelf(up2.getvalue(), up2.type, client, model)
                except Exception as exc:
                    st.error(f"Could not read the photo. {describe_error(exc)}")
    shelf = st.session_state.get("shelf")
    if shelf:
        edited2 = st.data_editor(pd.DataFrame(shelf.get("items", []),
                                              columns=["item_english", "amount", "unit", "confidence", "note"]),
                                 hide_index=True, width="stretch", key="shelf_edit")
        st.caption("Check the list before saving. Items the photo missed are left as they were, not set to zero.")
        if st.button("Save these counts", type="primary"):
            st.session_state.shelf_saved = kitchen.add_count([{"item": r.item_english, "amount": r.amount, "unit": r.unit}
                                      for r in edited2.itertuples() if r.item_english],
                                     owner=shelf_owner, person=person)
            st.session_state.pop("shelf")
            st.rerun()
    show_saved("shelf_saved")

# ---------------- accuracy ----------------
with tab_eval:
    df, summary, (stopped, dups), events, (cal_table, cal_scores) = evaluation(SEED, date.today())
    st.subheader("Estimated stock vs the true stock, simulated flat, 8 weeks")
    st.dataframe(summary, hide_index=True, width="stretch")
    st.caption(f"Shared items bought 'just in case' while there was still enough: {dups}. "
               f"The agent would have said 'no need, there's still some' for {stopped} of them.")
    stocks = sorted({(i, o) for i, o in zip(df["item"], df["owner"])})
    labels = [f"{i} ({o})" for i, o in stocks]
    pick = st.selectbox("Show one stock", labels, index=labels.index("onion (Shreya)") if "onion (Shreya)" in labels else 0)
    item, owner = stocks[labels.index(pick)]
    d = df[(df["item"] == item) & (df["owner"] == owner)]
    truth = d[d["method"] == d["method"].iloc[0]][["day", "truth"]].rename(columns={"truth": "amount"})
    truth["series"] = "True stock"
    est = d[d["method"] != "Receipts only"][["day", "estimate", "method"]].rename(
        columns={"estimate": "amount", "method": "series"})
    plot = pd.concat([truth, est])
    chart = alt.Chart(plot).mark_line(interpolate="step-after").encode(
        x=alt.X("day:T", title=None), y=alt.Y("amount:Q", title="amount"),
        color=alt.Color("series:N", scale=alt.Scale(
            domain=["True stock", KALMAN, LAST_PHOTO, NO_HABITS],
            range=["#222222", "#2f6fdb", "#e08a2e", "#b0b0b0"])),
    )
    photos = events[(events["item"] == item) & (events["owner"] == owner) & (events["kind"] == "count")]
    photos = photos[photos["day"] >= d["day"].min()]
    rule = alt.Chart(pd.DataFrame({"day": photos["day"]})).mark_rule(strokeDash=[2, 3], color="#999").encode(x="day:T")
    st.altair_chart(chart + rule, width="stretch")
    st.caption("Dotted lines = shelf photo days. Between photos the agent subtracts usual use; without habits "
               "the estimate stays flat until the next photo.")

    st.subheader("Are its probabilities honest?")
    st.write("When the agent says there's a 70% chance something is low, is it really low about 70% of the time? "
             "Points on the dashed line mean yes.")
    cal = cal_table[cal_table["method"] == KALMAN]
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#999").encode(
        x=alt.X("x:Q", title="the agent said (chance it's low)", axis=alt.Axis(format="%")),
        y=alt.Y("y:Q", title="how often it really was low", axis=alt.Axis(format="%")))
    pts = alt.Chart(cal).mark_circle(color="#2f6fdb").encode(
        x="predicted:Q", y="actually_low:Q", size=alt.Size("days:Q", legend=None),
        tooltip=["bin", "predicted", "actually_low", "days"])
    st.altair_chart(diag + pts, width="stretch")
    st.dataframe(cal_scores, hide_index=True, width="stretch")
    st.caption("Brier score = average of (probability - what happened)^2; lower is better. The probabilities were "
               "recalibrated on separate training flats (scripts/fit_calibration.py), not on this one.")
