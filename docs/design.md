# Design

Decisions for the pay and contract type models, with the evidence behind them. Written 2026-12-17, updated as experiments land.

## Scope

werkright starts with IT jobs in Germany, Austria and Switzerland, then the whole EU, later other continents. Only about a quarter of our ads state pay, and the share differs hugely by country (around half in the UK and the Netherlands, 12 percent in Germany, under 2 percent in Switzerland). The model has to give sensible ranges where little pay is stated, and get better on its own as more ads come in.

## One model, geography inside it

There is one model for all markets, not one per country or region.

- Countries with little stated pay cannot carry a model of their own. In one shared model they learn from the others what a job is worth relative to its local level.
- Expanding to a new country is a data change, not a new project. Its ads join the next training run and it gets its own levels in the hierarchy.
- The hierarchy is continent, country, NUTS 1, NUTS 2, NUTS 3, with occupation and company as further groups. A small group borrows from its parent (partial pooling), an unseen one falls back to it.
- Splits we would make are by quantity, not place: yearly salary for employees and day or hour rate for freelancers are different targets with separate models.

Evidence. Tree boosting with grouped random effects (GPBoost, Sigrist, JMLR 2022) ranked best against plain LightGBM, CatBoost and neural nets with embeddings on high cardinality groups, with the gain growing as groups get smaller (arXiv 2307.02071). A published salary system used the same idea of cohorts borrowing from their parent cohort (arXiv 1703.09845).

## Levels come from official statistics, the model learns premiums

The target is log pay minus the log of an official anchor for the country and the occupation group (Eurostat SES in the EU, ILOSTAT elsewhere, BLS OEWS in the US), scaled by a regional wage index (Eurostat regional compensation by NUTS 2). The model learns what a specific job pays relative to that level, which transfers across countries far better than absolute amounts. Pay is kept nominal in local currency and indexed to a reference quarter. Purchasing power parities are a feature and a display option, people negotiate nominal pay.

## Text understanding: a pretrained encoder, fine-tuned

A model has to turn a title and a description into numbers it can compute with. That needs language understanding, which a few ten thousand ads cannot teach.

- Training from scratch loses. Our own test: a small encoder with random weights trained on our titles was 3 to 3.5 points behind every pretrained base (experiments/2026-12-17-base-comparison.md). Research agrees, even 13 billion legal tokens from scratch lost to continuing a pretrained model.
- After fine-tuning, pretrained bases converge (JobBERT v3, XLM-R and multilingual-e5 within half a point). The base is chosen for EU language coverage, licence and CPU speed, which points to mmBERT base or multilingual-e5.
- The description matters more than the base. Adding it improved the median error by 1.5 points.
- Continued pretraining on our own ads before fine-tuning is the next step. It helps most where labels are scarce, a German job ad model lifted contract type F1 from 76.7 to 84.8 with 1,589 labels, while a task with 50,000 labels barely moved.

## Contract type

Three levels, safest first: the stated field mapped by rules, the source when a board only carries one kind of job, and a classifier head on the same encoder for the rest. Below a confidence threshold the answer stays unknown. Its probabilities feed the pay model, because the contract type decides which pay model applies.

## Evaluation and release

Every model is measured the same way, always per country.

- Whole companies held out, every encoder fitted inside the training part.
- Leave one country out, to see how a new market would do.
- Time forward, train up to one month and test the next.

Ranges are conformal per country where a country has about 200 calibration ads, otherwise borrowed from its region. A new version ships only if no country gets worse beyond a tolerance. New ads with stated pay are a free rolling test set.

## Serving and storage

Training runs on rented GPUs. Encoders are exported to ONNX and run from Rust on the CPU, trees and group effects are lookups. Weights, calibration tables and anchors are versioned together in a private Hugging Face repository, and every estimate stores the version that produced it.
