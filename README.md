**Personal portfolio project using simulated data for a fictional brand. No real company, customers or business impact are involved.**

# Fen & Marlowe: product-page A/B test

Highlights: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jackhungf/ab-test-jewellery-simulated/blob/main/ab_test_highlights.ipynb) · [Open the full analysis in Colab](https://colab.research.google.com/github/jackhungf/ab-test-jewellery-simulated/blob/main/ab_test_analysis.ipynb)

**[Start here: test highlights](ab_test_highlights.ipynb)** for the question, evidence and decision. The [full analysis](ab_test_analysis.ipynb) shows the detailed calculations and sensitivity checks.

Would delivery dates, free 30-day returns and gift-box information below the Add to bag button encourage more visitors to add an item? Missing assignments made the raw logs look like a win. After correction, the result was inconclusive.

## Design

- **Unit and population:** Randomise cookie-based visitors 50/50 at their first product page view. Count outcomes from that session through the end of the test.
- **Primary metric:** Percentage of exposed visitors who add to bag at least once.
- **Guardrails:** Purchase conversion, revenue per exposed visitor (including zeros) and 30-day refunds per order. Block only on statistically significant harm.
- **Plan:** Four fixed weeks, two-sided α = 0.05, 80% power and a 10% relative minimum detectable effect (MDE). The eight-week baseline implied 9,829 visitors per arm.

## Data

[Littledata](https://www.littledata.io/benchmarks/jewelry) informed the simulated funnel and device mix: 5.9% median session add-to-cart rate and 67% mobile traffic for Shopify jewellery and accessories stores. I chose about 60,000 sessions per four weeks using [StoreInspect’s estimated traffic tiers](https://storeinspect.com/blog/how-much-do-shopify-stores-make).

I built in two defects: delayed Safari tracking missed 517 treatment assignments in week one, mostly quick exits, and confirmation reloads duplicated 14 order rows worth $2,140.70. Before comparing outcomes, I checked sample ratio mismatch (SRM), unmatched IDs, duplicates and daily coverage. I excluded visitors first exposed on Safari in days 0–6 from both arms and kept the earliest record per order ID.

## Result

The raw split failed the SRM check (p = 0.00002). After exclusion, 11,191 control and 11,092 treatment visitors remained (SRM p = 0.51). I used two-sided proportion z-tests for rates and Welch’s t-test for revenue, cross-checked with a seeded visitor bootstrap.

| Metric | Control | Treatment | Change (95% CI) | p |
|---|---:|---:|---:|---:|
| Add to bag, raw log | 14.03% | 15.32% | +9.2% (+2.8% to +16.0%) | 0.004 |
| **Add to bag, corrected** | **14.14%** | **14.72%** | **+4.1% (−2.3% to +11.0%)** | **0.213** |
| Purchase conversion | 2.85% | 2.58% | −9.5% (−22.7% to +5.9%) | 0.211 |
| Revenue per visitor | $4.74 | $4.10 | −$0.65 (−$1.46 to +$0.17) | 0.121 |
| 30-day refund rate | 10.6% | 9.4% | −1.18 pp (−5.97 to +3.60 pp) | 0.63 |

The corrected primary interval includes both zero and the 10% MDE. Excluding all of week one gave +1.8% (p = 0.61); restoring unmatched visitors as treatment gave +5.5% (p = 0.085). No guardrail showed significant harm.

## Recommendation

**Do not launch or rerun.** The required significant lift was absent, and purchase conversion and revenue per visitor were lower under every handling option. A lift of about 11% remains plausible. I accept the risk of a false negative rather than commit the only testing slot for at least four more weeks.

## Limits

One simulated draw with an untuned seed cannot validate the idea in a real store. Detection was not blind, but I chose the handling rule before seeing arm-level results.

Only retained product-page visitors count, and cookies can split one shopper across devices. Adding to bag is a proxy. The guardrails lack power to rule out meaningful harm, and refunds require 30 days of follow-up after the last order.

## What the simulator's answer key shows

Neither notebook reads the answer key. I set relative changes of +9% for adding to bag and −3% for starting checkout after adding, with no direct change to order value or refund probability. Across all exposed visitors the true lifts were **8.7% for add to bag and 4.0% for purchase conversion**.

The corrected analysis missed a real effect below the 10% MDE. At about 11,100 visitors per arm, power for an 8.7% lift was about 74%: roughly one test in four would miss it. The raw +9.2% came close by chance. Its interval and p-value still relied on a biased sample.

## How to run

**On Colab:** Use the highlights badge or the full analysis link above, then choose **Runtime > Run all**. The first code cell fetches the project files. No installation is needed.

**Locally:** Run these commands in Bash with Python 3.14.8. They clone the repository, install the pinned dependencies, regenerate the CSVs, answer key and both notebooks, then run 131 tests.

```sh
git clone https://github.com/jackhungf/ab-test-jewellery-simulated.git
cd ab-test-jewellery-simulated
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/simulate.py --days 28
python src/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace ab_test_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace ab_test_highlights.ipynb
python -m pytest -q tests/
```

## Repository layout

- [Decision memo](decision_memo.md): recommendation, trade-offs and accepted risk.
- [Highlights](ab_test_highlights.ipynb) and [full analysis](ab_test_analysis.ipynb): two views of the same test.
- [Data dictionary](data_dictionary.md): grain and joins for the six CSVs in `data/`.
- `src/`: simulator, statistics, shared notebook functions (`nb_helpers.py`) and builder for both notebooks. `tests/`: automated checks. `notes/`: assumptions and methods.
- `private/truth.json`: simulator answer key, generated locally.
