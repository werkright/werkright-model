# Finer official wage levels, 2026-12-22

**Question.** Today the pay model reads the official pay of a job's ISCO major group in its country. Germany, the UK and Switzerland publish far finer tables. Does the official pay of the exact occupation, or of the occupation in its region, lower the error?

**Answer.** No. Neither feature moves the calibration or test error by more than the spread between seeds. Nothing was added to `sources/anchors.py`, the features or the release.

**Sources.** The wage tables may all be used commercially with the source named. The two files that map German occupations to ISCO may not without permission, so the German part could not have shipped as it was built here. The terms were read in the files and on the publishers' pages on 2026-12-22.

| Country | Table | Terms |
|---|---|---|
| Germany | Destatis 62361, mean gross monthly pay without special payments, full time, KldB 2010 at 5 digits, April 2025 | "Vervielfältigung und Verbreitung, auch auszugsweise, mit Quellenangabe gestattet" |
| Germany | Bundesagentur für Arbeit, pay workbook of 31.12.2025, table 8.4, median by district and 2 digit KldB. | "Daten und Tabellen dürfen uneingeschränkt verwendet werden", own calculations have to be marked as such |
| Germany | Bundesagentur für Arbeit, crosswalk KldB 2010 (2020) to ISCO-08 of 2021-08-06 | **Commercial use needs the agency's permission** ("Die Nutzung der Inhalte für gewerbliche Zwecke [...] bedarf der Genehmigung") |
| Germany | Bundesagentur für Arbeit, employees by 4 digit KldB and requirement level, 31.12.2025, used as weights | **The same, commercial use needs permission** |
| Germany | Eurostat LAU to NUTS 2024 table, district key to NUTS 3 | The file states no terms, Eurostat's general terms were not checked |
| UK | ONS ASHE 2026 provisional, tables 14.7a (4 digit SOC) and 15.7a (3 digit SOC by region), mean annual pay, full time. SOC 2020 coding index | Open Government Licence v3.0 |
| Switzerland | BFS px-x-0304010000_205, median monthly pay by major region and 2 digit occupation, 2024 | Free for commercial use with the source named since 2026-07-15 (www.bfs.admin.ch/de/kommerzielle-nutzung) |

**Features.** Both are log EUR and were added next to `wage_occupation`.

- **a, occupation.** The level of the job's ISCO unit group, else its 3 digit group, its 2 digit group, else today's `wage_occupation`. Switzerland stops at 2 digits. 99.7 percent of the German and 99.6 percent of the UK ads found a 4 digit level.
- **b, occupation and region.** Feature a, and as a second number feature a times the pay of the occupation in the job's region over its pay in the country. Germany by district (else state) and 2 digit ISCO, the UK by ITL 1 region and 3 digit ISCO, Switzerland by major region. Without a cell the ratio is that of `wage_region` over `wage_country`.
- **One concept.** Every table enters only as a ratio to the mean over all occupations of the same table, multiplied by the country's all occupations level in `anchors.json`. A constant difference in year, hours, bonus or mean against median therefore cancels. What stays is that bonuses, and the gap between mean and median, weigh more in some occupations than in others.
- **Mapping.** A KldB code with several ISCO codes is shared out by the rank the crosswalk gives them (1, 1/2, 1/3) and weighted by employees. A SOC unit group is shared out by the coding index titles, as the UK anchors do, and weighted by jobs. A regional ratio needs cells for half of the group's weight.

**Setup.** The export of 2026-12-20 and the pipeline of release 202612220315. 79,685 training ads (wrong labels left out), 13,402 calibration and 22,025 test ads, whole companies held out. Trees, word net (a mean of 3 nets, 5 epochs) and their plain mean. 10 seeds for every variant, the seed changes the trees and the nets. Median error in percent. The changes are points against the model without the feature, negative is better. The intervals resample companies 400 times. "Thin" are ISCO 3 groups with fewer than 100 training ads (31 of 124 groups, or never seen in training).

**Calibration companies.**

| Slice | Ads | Trees | Net | Blend | Blend seed spread | Trees, a / b | Net, a / b | Blend, a / b | Blend b, 95 % interval |
|---|---|---|---|---|---|---|---|---|---|
| All | 13,402 | 12.97 | 11.84 | 11.87 | 0.06 | +0.00 / +0.01 | +0.02 / -0.00 | -0.01 / -0.02 | -0.06 to +0.05 |
| DE | 3,643 | 11.99 | 11.10 | 11.07 | 0.06 | -0.01 / -0.02 | +0.11 / -0.01 | -0.01 / +0.01 | -0.13 to +0.10 |
| GB | 7,226 | 12.84 | 11.82 | 11.71 | 0.06 | -0.02 / +0.01 | +0.02 / +0.01 | +0.04 / +0.03 | -0.04 to +0.08 |
| AT | 1,261 | 13.44 | 11.82 | 11.94 | 0.12 | -0.02 / +0.07 | -0.09 / -0.09 | -0.02 / -0.01 | -0.12 to +0.17 |
| CH | 72 | 16.05 | 17.57 | 14.64 | 0.73 | +0.24 / -0.09 | -0.01 / -0.11 | +0.17 / -0.08 | -0.68 to +0.65 |
| IT | 1,918 | 12.69 | 11.35 | 11.37 | 0.13 | -0.02 / +0.06 | +0.08 / +0.02 | +0.09 / +0.12 | -0.04 to +0.18 |
| IT in DE | 1,240 | 11.43 | 10.63 | 10.60 | 0.15 | +0.08 / +0.09 | +0.06 / -0.02 | -0.02 / +0.05 | -0.03 to +0.21 |
| Thin | 304 | 14.65 | 13.41 | 12.61 | 0.41 | -0.18 / -0.24 | +0.23 / +0.03 | +0.09 / +0.14 | -0.26 to +0.59 |

**Test companies.**

| Slice | Ads | Trees | Net | Blend | Blend seed spread | Trees, a / b | Net, a / b | Blend, a / b | Blend b, 95 % interval |
|---|---|---|---|---|---|---|---|---|---|
| All | 22,025 | 12.31 | 11.78 | 11.53 | 0.04 | -0.02 / -0.00 | +0.02 / +0.01 | +0.03 / +0.01 | -0.04 to +0.04 |
| DE | 6,723 | 11.93 | 11.61 | 11.29 | 0.07 | -0.02 / +0.03 | +0.06 / +0.05 | +0.03 / +0.04 | -0.05 to +0.10 |
| GB | 10,669 | 11.59 | 11.25 | 10.94 | 0.07 | -0.04 / -0.03 | -0.01 / -0.03 | +0.02 / -0.02 | -0.07 to +0.03 |
| AT | 2,062 | 11.70 | 10.68 | 10.83 | 0.14 | -0.00 / -0.02 | +0.07 / -0.03 | -0.01 / -0.08 | -0.16 to +0.09 |
| CH | 225 | 19.33 | 20.13 | 18.85 | 0.49 | -0.09 / -0.50 | +0.24 / +0.35 | +0.17 / -0.25 | -0.84 to +0.49 |
| IT | 3,574 | 12.43 | 11.64 | 11.57 | 0.08 | +0.02 / +0.07 | +0.04 / +0.09 | +0.02 / +0.05 | -0.04 to +0.14 |
| IT in DE | 2,439 | 11.37 | 10.92 | 10.79 | 0.10 | +0.06 / +0.11 | +0.11 / +0.14 | -0.01 / +0.01 | -0.04 to +0.15 |
| Thin | 414 | 10.14 | 9.94 | 9.94 | 0.26 | +0.21 / +0.24 | -0.15 / -0.07 | -0.07 / -0.15 | -0.31 to +0.32 |

**Switzerland.** All 1,006 Swiss ads of 295 employers in five folds by employer. Each fold trains on the training ads plus the other Swiss ads. 5 seeds.

| Slice | Ads | Trees | Net | Blend | Blend seed spread | Trees, a / b | Net, a / b | Blend, a / b | Blend b, 95 % interval |
|---|---|---|---|---|---|---|---|---|---|
| All | 1,006 | 14.49 | 15.53 | 13.93 | 0.26 | +0.21 / -0.22 | -0.09 / -0.21 | -0.07 / -0.27 | -0.54 to +0.16 |
| IT | 296 | 9.34 | 11.73 | 9.29 | 0.22 | -0.37 / -0.24 | -0.24 / -0.36 | +0.11 / +0.15 | -0.62 to +0.33 |
| Thin | 30 | 20.70 | 14.84 | 15.28 | 1.77 | -0.45 / +0.13 | +0.91 / +1.85 | +1.36 / +0.70 | -1.88 to +2.33 |

**Findings.**

- On the calibration companies the blend changes by -0.01 (a) and -0.02 (b) with a seed spread of 0.06. On the test companies it changes by +0.03 and +0.01.
- The levels themselves are informative. With one constant removed per country and no model, the median error is 24.9 percent for a against 27.1 for `wage_occupation` in Germany, 23.5 against 24.3 in the UK and 17.3 against 18.4 in Switzerland. By rank it is less clear, in Germany a orders the ads worse than `wage_occupation` (Spearman 0.36 against 0.41), in the UK better (0.45 against 0.40). The likely reason for no gain is that the title vector, the nearest titles' pay and the ad's words already carry the exact job and its pay.
- Thin occupations do not gain. The trees improve on the calibration companies and get worse on the test companies, by about 0.2 points each time, on 304 and 414 ads.
- Switzerland with regions is the only hint, -0.27 points in the blend. That is one seed spread, the interval includes zero and Swiss IT jobs get 0.15 worse. It is one of many comparisons, so it is not enough to keep a feature.
- The Swiss error by cross validation is 13.9 percent, against 18.9 on the 225 Swiss test ads. The test ads look like a hard draw, and the folds also train on more Swiss ads than the release evaluation does.

**Side finding.** 2,872 German ads have "Ausbildung" or "Azubi" in the title but no apprenticeship contract, 2,678 of them are marked permanent. 2,700 of them state under 18,500 EUR a year. That is 9 percent of the German ads with stated pay. The job rules in this export are older than the fix of 2026-12-21, which lets the title set the contract, so a fresh export should be rid of most of them. The German numbers here and of release 202612220315 include them.

**Next.** Leave the finer tables out. Test Switzerland by region again once there are several thousand Swiss ads with pay. Check the apprenticeship labels in the next export before it trains a release.
