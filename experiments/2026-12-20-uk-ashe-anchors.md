# UK wage anchors from ASHE, 2026-12-20

**Question.** Can the UK get official wage anchors in the same structure and units as the Eurostat ones (an hourly level per country and region, an annual level per ISCO major group), now that Eurostat no longer covers it after Brexit?

**Sources.** All from the Office for National Statistics under the Open Government Licence v3.0. The attribution line is "Source: Office for National Statistics licensed under the Open Government Licence v3.0".

| What | Where |
|---|---|
| ASHE workplace analysis, mean gross hourly pay of all employee jobs, country, regions and local authorities | NOMIS API, dataset NM_99_1, `https://www.nomisweb.co.uk/api/v01/dataset/NM_99_1.data.csv?geography=TYPE480&date=2023&sex=7&item=1,4&pay=5&measures=20100` (geography `2092957697` for the UK, `TYPE424` for local authorities) |
| ASHE Table 14.7a, annual gross pay of full time employee jobs by SOC 2020 unit group, 2022 revised | https://www.ons.gov.uk/employmentandlabourmarket/peopleinwork/earningsandworkinghours/datasets/occupation4digitsoc2010ashetable14 |
| SOC 2020 coding index (version 14), each job title with its SOC 2020 and ISCO-08 code | https://www.ons.gov.uk/methodology/classificationsandstandards/standardoccupationalclassificationsoc/soc2020/soc2020volume2codingrulesandconventions |
| Local Authority District (April 2025) to LAU1 to ITL3 to ITL2 to ITL1 (January 2025) lookup | ONS Open Geography Portal, item `6b9e75300d464335a4164b3da52f5ba1` |
| Wages and salaries D.11 (ROYJ), LFS total actual weekly hours (YBUS), employees (MGRN), people in employment (MGRZ) | ONS time series API, `https://www.ons.gov.uk/<topic>/timeseries/<cdid>/data` |

**Setup.** `werkright_model.anchors` now adds the UK to `data/anchors.json` next to the Eurostat entries, in EUR at the file's own `fx` GBP rate.

- Region levels use ASHE 2023, the year most Eurostat regions have (256 of 394 regions, Germany, the Netherlands and Austria among them). The UK and its 12 ITL 1 regions come straight from NOMIS. The ITL 2 regions are the jobs weighted mean of their local authorities, joined through the January 2025 ITL lookup because job codes use the 2025 ITL version (TLC3, TLH4, TLM0 and so on). NOMIS still lists Barnsley and Sheffield under their older district codes, the lookup's LAU1 column catches them.
- ASHE measures something narrower than the Eurostat level. It counts paid hours including paid holiday and leaves out bonuses paid outside the April pay period. The national accounts put UK wages and salaries per employee hour at 23.24 GBP in 2023 (D.11 of 1,101 billion GBP over 47.4 billion employee hours) against an ASHE mean of 20.25 GBP, a factor of 1.148. All UK levels are scaled by that one factor, so the UK level has the same concept as the EU ones and ASHE only supplies the regional structure. Employee hours are total hours of all workers times the employee share of people in work, which assumes employees work the same average hours as the self employed (they work fewer, so the level is slightly low).
- Occupation levels use ASHE 2022, the year of the Structure of Earnings Survey the EU countries come from. The ONS publishes no SOC 2020 to ISCO-08 mapping at unit group level and says none is simple, but its coding index carries an ISCO-08 code for every job title. Each SOC unit group's jobs are shared out to ISCO major groups by the share of its titles coded to each, and a major group's level is the jobs weighted mean annual pay of its shares. 250 of the 412 unit groups spread over more than one major group. 264 unit groups have both a job count and a mean that ONS did not suppress, they hold 93.8 % of full time jobs.
- Dependency `python-calamine` reads both the older xls and the newer xlsx tables.

**Numbers.** Hourly levels in EUR at 1.195486 EUR per GBP.

| Country or region | Level |
|---|---|
| Germany (DE) | 33.45 |
| Netherlands (NL) | 32.76 |
| Ireland (IE) | 32.33 |
| France (FR) | 28.95 |
| United Kingdom (GB) | 27.78 |
| London (TLI) | 36.66 |
| Inner London West (TLI3) | 41.70 |
| Berlin (DE30) | 35.60 |
| Oberbayern (DE21) | 39.93 |
| South East (TLJ) | 28.25 |
| Scotland (TLM) | 27.82 |
| North East (TLC) | 24.16 |
| Cornwall and Isles of Scilly (TLK3) | 22.79 |
| Mecklenburg-Vorpommern (DE80) | 27.26 |

Mean annual pay of full time employees per ISCO major group, EUR.

| ISCO major group | GB | DE | FR | EU |
|---|---|---|---|---|
| All | 47,874 | 51,042 | 40,679 | 39,058 |
| 1 Managers | 71,910 | 118,311 | 75,695 | 74,626 |
| 2 Professionals | 54,038 | 73,798 | 52,408 | 51,477 |
| 3 Technicians | 42,446 | 55,742 | 39,272 | 43,974 |
| 4 Clerical support | 32,117 | 45,568 | 29,339 | 35,388 |
| 5 Service and sales | 30,869 | 35,383 | 29,217 | 28,155 |
| 7 Craft and trades | 38,033 | 44,245 | 30,292 | 31,598 |
| 9 Elementary | 29,388 | 30,331 | 25,126 | 24,121 |

**Findings.**

- The UK now has a country level, 12 ITL 1 levels, 45 ITL 2 levels and 10 occupation levels plus the total. 99.4 % of the 162,599 UK ads in the 2026-12-18 export that carry an ITL code find their ITL 2 level. The rest are in Northern Ireland (TLN0, 996 ads), whose local authorities NOMIS does not hold, and fall back to the ITL 1 level TLN, which covers the same area.
- Without the national accounts scaling the UK would sit at 24.21 EUR, 28 % below Germany, against 17 % with it. The occupation table, which is closer to a like for like survey, puts UK full time pay 6 % below Germany. The scaling moves the UK toward that and keeps one concept across all countries.
- The regional spread is large and plausible. Inner London West is 50 % above the UK level, Cornwall 18 % below. Local authorities rolled up to ITL 1 land within 1 % of the direct ITL 1 numbers, so the ITL 2 levels built the same way can be trusted.
- UK managers earn far less than German ones (72,000 against 118,000 EUR). SOC major group 1 holds many shop, hospitality and care managers that ISCO puts in group 1 as well, and SES leaves out enterprises under 10 employees and public administration while ASHE covers both. The feature uses the level per country, so this mostly tells the model that a UK manager title says less about pay than a German one.
- Regenerating the file fetched today's ECB rate, so `fx` moved from 1.192634 to 1.195486 EUR per GBP and from 1.075038 to 1.076079 per CHF. The Eurostat levels and occupations are unchanged.

**Next.** Train with the new anchors and compare the UK held out and newest 30 days errors with release 202612190300 (the UK estimate stays off until its held out error drops below 25 %). Not done here.
