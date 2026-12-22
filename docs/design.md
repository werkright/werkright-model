# Design

What the released models are and why, with the evidence. Every experiment behind it is in [experiments/](experiments/).

## Scope

IT jobs in Germany, Austria and Switzerland plus the UK as the reference second market, all professions collected.
Only about a quarter of the ads state pay, and the share differs hugely by country (around half in the UK, 12 percent
in Germany, under 2 percent in Switzerland), so the model has to give sensible ranges where little pay is stated.

## One model, geography inside it

One model for all markets, not one per country. Countries with little stated pay cannot carry a model of their own, in
a shared one they learn from the others, and a new country is a data change rather than a new project. It splits by
no quantity either, a freelance day rate is learned as a year next to the salaries.

Country, NUTS 1 and 2, ISCO 1 to 3, contract, seniority, working time, workplace and the kind of source are categorical
features. Random effects per group (GPBoost) were tried and dropped, the trees fell apart on unseen companies and the
fitted group variances were near zero once the title vector and the codes were in (experiments/2026-12-18-gpboost.md).

## Levels from official statistics

Official wage levels are features, the hourly wage of the job's NUTS 2 region (else NUTS 1, else country), of its
country and of its occupation group, from Eurostat's regional accounts and SES and, for the UK, ONS ASHE. They carry the
level for countries and regions with few ads (experiments/2026-12-18-anchors.md, 2026-12-20-uk-ashe-anchors.md). Pay is
compared in EUR at the release's fixed rates, the website converts for display at ECB rates.

## Text

The title goes through JobBERT v3, frozen and exported to int8 ONNX, the exact graph the API runs, and is matched to the
nearest ESCO occupation for its ISCO code (in the market's language, experiments/2026-12-18-occupation-language.md).

Yearly pay comes from small neural nets over the words of title and description next to the codes, the wage levels and
the title vector. A net sums a row of 128 numbers per n-gram, the n-grams' hashes are the keys, then one layer of 128.
Text around every number and currency sign is cut out in training and in the API, so neither reads the pay from the ad.
The output is a probability for each of 256 pay buckets 1.5 percent apart. Three nets place them around the median pay of
the ad's country, three use the same buckets everywhere, and the six distributions are averaged. The estimate is the
middle of the densest neighbouring buckets, the range comes from the same distribution, so it is narrow where the ad is
clear. This replaced LightGBM on a PCA of the title vector, the pay of the nearest titles and a net with one output,
median error 10.9 to 10.0 percent on employers never seen and 8.2 to 6.5 on known ones
(experiments/2026-12-22-pay-buckets.md, before it 2026-12-21-word-net.md and 2026-12-21-knn-title-pay.md).

Freelance projects go through the same net, a day rate as the year of 200 days the job rules make of it, with ranges
stretched on their own. That replaced a LightGBM model for day rates, 15.1 to 13.7 percent, 19.8 to 14.9 in Germany
(experiments/2026-12-22-one-net.md).

Training leaves out pay a source states wrong (a monthly figure of 15,000 or more, ranges more than three times apart)
and ads that name only an upper end.

- Pretrained bases beat training from scratch by 3 to 3.5 points and converge after fine-tuning
  (experiments/2026-12-17-base-comparison.md).
- On titles alone fine-tuning adds nothing. The description adds 1.5 points median error
  (experiments/2026-12-17-finetune.md). The word net gets that gain without running an encoder over the text.

## Heads in the release

Next to the pay and day rate models a release carries small heads the API's estimate pass applies. Contract, working
time, level and workplace from hashed n-grams of title and text (fields), IT or not from the title vector (it), and pay
read from the ad text where the job rules find none (pay text). Each abstains below a threshold set at the error of the
rule it replaces.

## Evaluation and release

Whole companies are held out by a hash of the company, so two releases are measured on the same employers, always per
country. The ranges are stretched per country until they hold 80 percent of a calibration slice (split conformal),
borrowed from all countries where a country has too few ads. A release is published only if its ranges cover 75 to 85 percent and no country gets
worse beyond a tolerance against the live release. New ads with stated pay are a free rolling test set (`release.monitor`
and the API's `model_quality`).

## Serving

Training runs on the owner's GPU. The release (encoder graph, nets, heads) is
versioned in a private Hugging Face repository, the API's estimate worker loads it by tag, checks it reproduces the
release's own `vectors.json` and stores the version with every estimate.
