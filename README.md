# Shelf Awareness

A pantry assistant for a shared kitchen. It uses grocery receipts and shelf photos to help answer questions like “Do we have milk?” or “Do we have everything for chicken curry?” without everyone having to log what they use.

## Why I built it

I live with two flatmates, and we’re not always sure what’s in the kitchen. We’ve bought milk when someone else had already bought it, forgotten food at the back of the fridge, and assumed we still had ingredients that someone had finished.

One evening, I’d already defrosted chicken and started preparing a curry before realising there were no onions. It was a small annoyance, but exactly the kind of thing I wanted to avoid.

I wanted a way to check what we had before going shopping or starting dinner. It also had to work without all three of us keeping an inventory up to date, which is why I built it around receipts and photos rather than logging every ingredient we use.

## What it does

- **Chat agent with tools.** An LLM decides which kitchen actions to call: check stock, check a recipe
  before cooking, find something quick when you're tired, log unusual use, or work out the chance of
  running out. Every number it says comes from a tool result, and the app shows each tool call.
- **Receipt reading that checks itself.** A photo of a receipt is turned into items, amounts and a
  date; you pick the buyer. The line prices must add up to the receipt total. If they don't, the model is told the
  difference and reads the receipt again.
- **Shelf photo counts.** A photo of one shelf becomes a count of what is visible. Items the photo
  misses are not set to zero.
- **No logging needed.** Usual use per item is learned from the history of photos and receipts.

## The stochastic model

Between two photos, the stock is uncertain for two reasons. People use things at random, and photos
miscount.

- **Use is a random process.** Counted items (onions, eggs) follow a Poisson process,
  N(t) ~ Poisson(λt). Weighed items (milk, rice) are approximately normal with variance σ²t.
- **Learning the parameters.** Between photos d days apart:
  - used = count before + bought − count after
  - λ = total used / total days
  - E[(used − λd)²] = σ²d + 2τ², where τ² is the photo's counting error, estimated by the method of moments
- **A Kalman filter tracks the stock.** Each day it predicts mean −= λ and var += σ². Each photo
  updates the estimate with K = var / (var + τ²). A noisy photo pulls the estimate towards what it
  saw instead of overwriting it.
- **Probabilities.** The model gives P(stock is low today) and P(run out within h days). For counted
  items, the run-out chance combines the filter's spread with Poisson use:
  Σₖ P(X = k) · P(N(h) ≥ k).
- **Calibration.** The raw probabilities were too pessimistic: "90% sure it's low" was right far less
  often than 90% of the time, because real use is lumpier than the model assumes. The fix was a
  variance-inflation factor and a histogram-binning recalibration. Both are fitted on 20 training flats
  and checked on 10 different test flats (`scripts/fit_calibration.py`).

## Results (simulated flats)

These results use a simulator (`pantry/simulate.py`) of three flatmates over 8 weeks. It has random
daily use, weekly shops, shelf photos that miss and miscount, shared milk bought "just in case", and a
flatmate quietly using someone else's onions. The simulator knows the true stock on every day, so the
estimates can be scored. The figures are averaged over 10 test flats:

| Method | Median error (% of usual stock) | Mean error | Low-stock alerts caught | Alerts that were right |
| --- | --- | --- | --- | --- |
| **Kalman filter (the agent)** | **16%** | **23%** | 65% | **78%** |
| Last photo + receipts + habits | 17% | 23% | 76% | 73% |
| Last photo + receipts, no habits | 24% | 39% | 50% | 88% |
| Receipts only (nobody logs) | 255% | 304% | 1% | 100% (it almost never alerts) |

- **Probabilities beat yes/no alerts.** The Brier score is 0.078 for the probabilities and 0.111 for a
  yes/no alert from the same estimate (lower is better).
- **Calibration on unseen test flats.** After recalibration, each probability band is within a few
  points of how often the stock really was low.
- **Double-buying.** Of 99 "just in case" buys of shared milk and bread, the agent would have answered
  "no need, there's still some" for 88.

To reproduce every number in this section: `python scripts/evaluate_test_flats.py`.

These numbers come from a simulation, not a real flat. The next step is running it on my own kitchen.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your API key in .env
python scripts/make_sample_receipt.py
streamlit run app.py
```

The kitchen view and the accuracy tab work without an API key. Chat and photo reading need one. Any
OpenAI-compatible API works, including Gemini (Google AI Studio key), OpenAI, or Ollama running
locally for free. See `.env.example`.

Tests: `python -m pytest`

## Code map

| File | What it does |
| --- | --- |
| `pantry/units.py` | Dutch/English names and units, e.g. "UIEN 1KG" becomes 1 kg of onion |
| `pantry/db.py` | SQLite event log: purchases, uses, counts |
| `pantry/estimator.py` | Learning λ, σ², τ², the Kalman filter, and kitchen status |
| `pantry/stochastic.py` | Poisson and normal probabilities, the run-out chance, calibration |
| `pantry/kitchen.py` | The actions the agent can take |
| `pantry/agent.py` | Tool-calling loop with a trace of every step |
| `pantry/llm.py` | Receipt and shelf-photo reading, with the receipt total check |
| `pantry/simulate.py` | The simulated flat with ground truth |
| `pantry/evaluate.py` | Error, alerts, calibration and Brier scores |
| `scripts/evaluate_test_flats.py` | Reproduces the results table on the 10 test flats |
| `scripts/fit_calibration.py` | Fits the calibration on 20 separate training flats |
| `app.py` | Streamlit app |
