# Shelf Awareness

A pantry assistant for a shared kitchen. It uses grocery receipts and shelf photos to help answer questions like “Do we have milk?” or “Do we have everything for chicken curry?” without everyone having to log what they use.

## Why I built it

I live with two flatmates, and we’re not always sure what’s in the kitchen. We’ve bought milk when someone else had already bought it, forgotten food at the back of the fridge, and assumed we still had ingredients that someone had finished.

One evening, I’d already defrosted chicken and started preparing a curry before realising there were no onions. It was a small annoyance, but exactly the kind of thing I wanted to avoid.

I wanted a way to check what we had before going shopping or starting dinner. It also had to work without all three of us keeping an inventory up to date, which is why I built it around receipts and photos rather than logging every ingredient we use.


## How it works, in plain English

The app never knows exactly what is in the kitchen, so it treats each stock as a guess with error
bars. Receipts add to the guess. The usual rate at which each flatmate uses things, learned from past
photos, takes away from it each day, and the error bars widen. A shelf photo narrows them again,
without blindly trusting the photo, because photos miss and miscount things. From the guess and its
error bars the app works out the chance that something is running low, or will run out by Saturday.

A chat agent sits on top. It answers questions like "do we have everything for chicken curry?" by
calling the app's kitchen functions, and it only quotes numbers those functions return.

## Results

**Why a simulation.** To score an estimate you need the true stock on every day, and no real kitchen
records that. So the model is tested on a simulator (`pantry/simulate.py`) of three flatmates over 8
weeks. It has random daily use, weekly shops, shared milk bought "just in case", a flatmate quietly
using someone else's onions, and shelf photos that miss items (12% of the time) and miscount them. By
default the fridge is photographed every 4 days and the cupboard once a week. All numbers below are
averaged over 10 test flats that were never used for fitting.

| Method | Median error (% of usual stock) | Mean error | Low-stock days caught | Alerts that were right | Brier score of P(low) |
| --- | --- | --- | --- | --- | --- |
| Kalman filter (this project) | 16% | 23% | 65% | 78% | 0.078 |
| Last photo + receipts + usual use | 17% | 23% | 76% | 73% | 0.086 |
| Last photo + receipts | 24% | 39% | 50% | 88% | – |
| Receipts only | 255% | 304% | 1% | 100% | – |

What this shows:

- **On point accuracy, the Kalman filter and the simpler method are tied.** Both are about 16-17% off
  on a typical day. Learning each flatmate's usual use is what matters: without it the error rises
  to 24%. "Receipts only" is what a log-everything app knows when nobody logs anything, which is the
  failure this project starts from.
- **The filter's real advantage is honest probabilities.** After recalibration, when it says "40%
  chance this is low", the stock is low about 40% of the time, on flats it has never seen (below).
  Its Brier score is lower (0.078 against 0.086), and its probabilities score better than a plain
  yes/no alert from the same estimate (0.078 against 0.111).
- **The trade-off.** It raises fewer false alarms (78% of its alerts are right, against 73%) but
  catches fewer low-stock days (65% against 76%), because it only alerts when "low" is more likely
  than not. The threshold could be lowered if missing a low stock costs more than a false alarm.

![Calibration on unseen test flats](docs/calibration.png)

**It still needs photos, and the filter matters more when there are fewer.** "No logging" really
means "a photo now and then instead". Fewer photos make every method worse, but the filter degrades
more slowly, because it carries its uncertainty forward instead of trusting the last photo:

| Fridge photo every | Cupboard photo every | Median error (filter) | Brier (filter) | Brier (last photo + usual use) |
| --- | --- | --- | --- | --- |
| 2 days | 4 days | 12% | 0.073 | 0.075 |
| 4 days | 7 days | 16% | 0.078 | 0.086 |
| 7 days | 14 days | 20% | 0.101 | 0.128 |
| 14 days | 28 days | 34% | 0.130 | 0.174 |

![Brier score against photo frequency](docs/photo_frequency.png)

**Fewer double buys.** Of 99 "just in case" buys of shared milk and bread over the 8 weeks, the agent
would have answered "no need, there's still some" to 88 (64 of the 70 after the first two weeks, once
it has learned usage rates). For example, on day 25 of one test flat Shreya buys bread "just in case".
The evening before, the agent estimated 2 loaves (likely 1 to 4); there really were 2.

![Estimated and true onion stock in one test flat](docs/onion_trace.png)

To reproduce these numbers and figures: `python scripts/evaluate_test_flats.py`,
`python scripts/photo_frequency.py` and `python scripts/make_figures.py`.

## The model

Between two photos, the stock is uncertain for two reasons: people use things at random, and photos
miscount.

- **Use is a random process.** Counted items (onions, eggs) follow a Poisson process,
  N(t) ~ Poisson(λt). Weighed items (milk, rice) are approximately normal with variance σ²t.
- **Learning the parameters.** Between photos d days apart:
  - used = count before + bought − count after
  - λ = total used / total days
  - E[(used − λd)²] = σ²d + 2τ², where τ² is a photo's counting error, estimated by the method of
    moments. It appears twice because each interval has a photo at both ends.
- **A Kalman filter tracks the stock.** Each day it predicts mean −= λ and var += σ². Each photo
  updates the estimate with gain K = var / (var + τ²), so a noisy photo pulls the estimate towards
  what it saw instead of overwriting it.
- **Probabilities.** The model gives P(stock is low today) and P(run out within h days). For counted
  items, the run-out chance combines the filter's spread with Poisson use:
  Σₖ P(X = k) · P(N(h) ≥ k).
- **Calibration.** The raw probabilities were too confident, because real use is lumpier than the
  model assumes (you cook pasta or you don't). The fix was a variance-inflation factor and a
  histogram-binning recalibration, both fitted on 20 training flats and checked on the 10 separate
  test flats (`scripts/fit_calibration.py`).

## The agent

- **Chat with tools.** An LLM decides which kitchen functions to call: check stock, check a recipe
  before cooking (what you have, what belongs to a flatmate so you should ask first, what is missing),
  suggest something quick when you're tired, log unusual use (the owner gets a heads-up), or work out
  the chance of running out. The app shows every tool call it made.
- **Dutch receipts.** Supermarket lines such as "UIEN 1KG", "HALFVOLLE MELK 1L" or "EIEREN 10 ST" become
  1 kg of onion, 1 litre of milk and 10 eggs, with units converted where needed (an onion is about 150 g).
- **Receipt reading that checks itself.** The line prices must add up to the receipt total. If they
  don't, the model is told the difference and reads the receipt again.
- **Shelf photos.** A photo of one shelf becomes a count of what is visible. Items a photo misses are
  not set to zero.
- **Any OpenAI-compatible model.** Gemini, OpenAI, or Ollama running locally. It currently uses
  `gemini-3.5-flash-lite`, which read both test receipts correctly and answered in about 2 seconds.

## Limitations and next steps

- All accuracy figures are on simulated flats, by design, because real kitchens have no ground truth.
  Running it in my own flat will test the parts a simulation can't: how well real receipts and shelf
  photos are read, and whether the answers are useful day to day.
- It knows 17 common foods; anything else on a receipt is skipped.
- It runs locally, with no accounts, so it is not yet shared by the whole flat.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your API key in .env
streamlit run app.py
```

The kitchen view and the accuracy tab work without an API key; chat and photo reading need one. Any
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
| `pantry/kitchen.py` | The kitchen functions the agent can call |
| `pantry/agent.py` | Tool-calling loop with a trace of every step |
| `pantry/llm.py` | Receipt and shelf-photo reading, with the receipt total check |
| `pantry/simulate.py` | The simulated flat with ground truth |
| `pantry/evaluate.py` | Error, alerts, calibration and Brier scores |
| `scripts/evaluate_test_flats.py` | Reproduces the results table on the 10 test flats |
| `scripts/photo_frequency.py` | Accuracy with more or fewer shelf photos |
| `scripts/make_figures.py` | The figures in this README |
| `scripts/fit_calibration.py` | Fits the calibration on 20 separate training flats |
| `app.py` | Streamlit app |

## License

MIT, see [LICENSE](LICENSE).
