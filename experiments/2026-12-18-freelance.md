# Freelance day rates, 2026-12-18

**Question.** Can the employee model's features predict a freelance project's day rate well enough to show it next to projects without a stated rate?

**Setup.** Export of 2026-12-18 (open jobs). Freelance ads with a EUR rate stated per hour or per day, day rate is `pay_yearly / 200` (werkright-core turns a freelance rate into a year of 200 billable days of 8 hours), kept between 120 and 2,500 EUR. Ads stated per month or per year were left out: at a median of 220 and 340 EUR a day they are employee salaries in ads marked freelance. An ad without a company is its own group, so the split holds out whole companies and the nameless project boards do not become one giant company. LightGBM with L1 loss on the log day rate, the title through the int8 encoder production runs (PCA 64), occupation, country and NUTS, seniority, workplace, source kind. Code `werkright_model.freelance`.

1,510 ads from 1,066 companies (1,397 hourly, 113 daily). 770 have no country, most of them from one Dutch project board.

| Model | Median error | Within 15 % | 80 % band |
|---|---|---|---|
| Median of all training ads | 12.7 % | 55.6 % | |
| Median of the ISCO 2 digit group | 14.6 % | 51.6 % | |
| LightGBM | 12.5 % | 59.1 % | covers 81.8 %, width x1.83 |

**Findings.**
- The model is no better than one number. IT freelance rates in DACH and the Netherlands sit in a narrow band (median about 700 EUR a day), and what moves a rate (client, duration, remote, the stack in the description) is not in the features.
- A first try that kept monthly and yearly figures and grouped all nameless ads together looked terrible (206 % for the median) only because of those two mistakes.
- Not shipped. A freelance estimate now would be the same range on every project, presented as if it knew the project.

**Next.** More rated projects from the freelance sources, countries for the project boards that lack them, and the description as input (the employee model gained 1.5 points from it), then this experiment again.

## Second run the same evening, with UK day rates

**What changed.** Reed's UK contracts (day rates stored as freelance, hourly agency contracts as fixed term), Pinpoint and the other UK sources were collecting, and the model takes GBP rates at the release's fixed ECB rate (anchors.json fx). Export of the evening, 500,986 jobs.

3,896 rated projects from 1,624 companies: GB 2,270, no country 797, DE 413, FR 88, NL 85, AT 77. Stated per hour 2,027, per day 1,869.

| Model | Median error | Within 15 % | 80 % band |
|---|---|---|---|
| Median of all training ads | 23.1 % | 34.8 % | |
| Median of the ISCO 2 digit group | 17.9 % | 43.5 % | |
| LightGBM | **13.8 %** | **53.1 %** | covers 84.3 %, width x2.09 |
| GB (468 test projects) | 14.5 % | 51.1 % | |
| DE (63) | 15.9 % | 49.2 % | |

**Findings.**
- With the UK the rates spread far wider (the median alone misses by 23 %), and the model now earns its place: 9 points better than one number, 4 better than the occupation group, as good as the employee model.
- German freelance boards mostly hide rates (freelancermap shows a budget on none of 10,013 projects, the other boards rarely), so DACH stays thin. Freelancer profile rates are not usable (freelancermap's terms forbid commercial reuse, GULP's public profiles show no rate). Published market studies (freelancermap Freelancer-Kompass, GULP rate figures) could anchor DACH like Eurostat anchors salaries.
- Shipped as the day rate model inside the pay model release (freelance.json), estimates per day in the local currency, outside the euro area only for countries measured at 25 % or better.
