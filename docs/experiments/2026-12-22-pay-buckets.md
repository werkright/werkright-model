# Pay buckets instead of one number, 2026-12-22

**Question.** The word net predicts log pay as one number with L1 loss and is averaged with the LightGBM trees. Does a net that gives a probability for each of many pay buckets do better, as in the winning Mercari price model of 2018?

**Answer.** Yes, by about a point on employers never seen and 1.7 points on known ones. The net alone beats the blend of trees and net, so the trees and the nearest titles' pay leave the release.

**Setup.** Paid ads of 2026-12-22, open and closed, copies of other ads and ads that only name an upper end left out. 121,390 employee ads in euros, pounds and francs. Same rows, codes and title vector as the word net before. Median error in percent, whole employers held out unless it says known employers. The shape was chosen on the export of 2026-12-20 by the calibration employers.

**Fresh ads, the same test ads for every row.**

| Model | Unknown employers | DE | GB | AT | CH | IT | Known employers | Over 25 % off |
|---|---|---|---|---|---|---|---|---|
| Trees and word net, the recipe of release 202612220315 | 10.87 | 10.87 | 10.42 | 10.52 | 14.93 | 11.37 | 8.20 | 19.3 |
| Bucket nets, median of the distribution | 10.19 | 10.12 | 9.62 | 10.47 | 13.10 | 11.50 | 6.57 | 18.5 |
| **Bucket nets, middle of the densest buckets** | **9.98** | 10.05 | 9.25 | 10.29 | 11.53 | 11.58 | **6.54** | 18.7 |
| The same, trained only on ads of the export before | 10.03 | 9.97 | 9.52 | 10.31 | 11.57 | 11.13 | | 19.0 |
| The same, 256 instead of 128 numbers per n-gram | 9.90 | 10.20 | 9.09 | 10.26 | 11.73 | 11.51 | | 18.9 |

Unknown employers are 22,111 test ads, known ones a separate split by employer and title. Employers resampled, the gain on unknown employers is 0.56 to 1.31 points. IT jobs of unknown employers are a tie (0.5 points better to 0.9 worse).

**As released (202612220640).** 10.03 percent on unknown employers (DE 10.2, GB 9.3, AT 10.6, NL 9.4, CH 11.5), 18.5 percent of the ads over 25 percent off, the ranges cover 78.8 percent and span a factor of 1.51 (1.25 to 2.31). It was trained after a repair of the export, job rules 17 and 18 had read stated hourly rates of 40 EUR and more as day rates, which also took a sixth of the freelance projects out of the day rate model (its error 17.8 percent with the fault, 15.2 without, mean of six splits).

**How the shape was found (export of 2026-12-20, 22,025 test ads).**

| Net alone | All | DE | GB | AT | CH |
|---|---|---|---|---|---|
| One number, L1 | 11.53 | 11.36 | 11.01 | 10.14 | 20.00 |
| One number relative to the country's median | 11.68 | 11.67 | 11.04 | 11.34 | 12.87 |
| 32 buckets, relative | 12.22 | 10.84 | 12.31 | 12.67 | 13.00 |
| 64 buckets, relative | 11.08 | 9.82 | 11.10 | 10.89 | 13.41 |
| 128 buckets, relative | 10.69 | 9.66 | 10.39 | 11.33 | 14.03 |
| 256 buckets, relative | 10.69 | 9.92 | 10.25 | 10.93 | 14.63 |
| 256 buckets, the same for every country | 10.60 | 9.81 | 10.29 | 10.20 | 26.67 |
| Both, distributions averaged, densest buckets | 10.32 | 9.60 | 9.85 | 10.48 | 15.89 |

**Findings.**

- Buckets need to be fine (3 percent and less). Coarse ones are worse than one number.
- Buckets around the country's median pay rescue Switzerland, whose thousand ads cannot teach a shifted distribution.
- The densest neighbouring buckets are a better answer than the median (0.2 points), at a slightly higher mean error.
- The spread of the distribution says how sure the estimate is. The surest quarter of the ads has 5.8 percent error, the least sure tenth 20.7. So every ad gets its own range now.
- High estimates lost their bias. On ads estimated at 80,000 EUR and more the median error had a sign of -8.2 percent, now -0.5. Pay really above 90,000 is still read 22 percent too low (before 26).
- The larger export adds only 0.05 points, closed ads are mostly like the open ones.

**No gain** (export of 2026-12-20, net alone, one number). The full text instead of 3,000 characters, small numbers kept in the text, both ends of a range as targets, presence instead of counts of words, and 150,000 ads without pay labelled by the blend (11.93 and 11.76 against 11.53).

**Next.** Pay grade tables, a second model of another kind next to the net (RealMLP), IT jobs of unknown employers.
