# Baselines, 2026-12-17

**Question.** How well can pay be estimated from the title and a few fields, before any training of a text model?

**Data.** Open ads with stated yearly pay in EUR, permanent jobs only, 15,000 to 250,000 EUR, duplicates by title, company and pay removed. 12,710 ads (Germany 9.8k, Netherlands 3.4k, Austria 0.7k). 20 percent of companies held out for testing (2,464 ads). Code `werkright_model.baselines`.

| Estimator | Median error | Within 15 % | MAE |
|---|---|---|---|
| Global median | 28.5 % | 27.6 % | 19,746 EUR |
| Median per country | 26.7 % | 30.0 % | 19,501 EUR |
| Title TF-IDF + ridge | 16.8 % | 45.3 % | 14,529 EUR |
| LightGBM on country, source, workplace, seniority words | 17.7 % | 43.3 % | 13,276 EUR |
| Frozen multilingual mpnet + LightGBM | 16.1 % | 47.7 % | 12,502 EUR |
| Frozen JobBERT v3, median of 25 nearest titles | 16.0 % | 47.7 % | 14,125 EUR |
| **Frozen JobBERT v3 + LightGBM** | **14.5 %** | **52.1 %** | **11,821 EUR** |

**Findings.**
- The title carries most of the signal. Country alone barely helps.
- JobBERT v3 used frozen beats its own generic base (multilingual mpnet) by about two points, its job title training matters when the encoder is not fine-tuned.
- Data quality. The lowest percent of stated permanent pay was under 170 EUR a year, monthly or hourly figures stored as yearly. The pay parser needs fixing before any production model.
