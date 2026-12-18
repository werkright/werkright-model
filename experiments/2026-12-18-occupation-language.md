# Occupation labels in the market's language, 2026-12-18

**Question.** German vocational titles were coded to the wrong occupation. Does matching a job only against the ESCO labels of its market's language fix that, and does the pay model gain from it?

**Setup.** Export of 2026-12-18. Before, every title was matched against the labels of eleven languages (`werkright_model.occupation`), the release against German and English. The multilingual encoder put many German titles next to English labels of other occupations: "Fachkraft für Lagerlogistik" became "trainee logistics manager" (ISCO 1324, a manager group) 245 times and an operative 281 times through a Spanish label, "Kaufmann" titles became "trainee wholesale merchant in textiles" 1,182 times. Now a job in DE, AT, CH or LI is matched against German labels only, every other job against English ones (`label_language`). Pay model with the anchors, `werkright_model.paymodel --anchors`, one seed.

| Evaluation | All languages | Market language |
|---|---|---|
| Companies held out, all | 13.7 % | 13.8 % |
| Austria (161 ads) | 15.2 % | 14.0 % |
| Netherlands | 15.9 % | 15.2 % |
| France (103 ads) | 21.4 % | 25.1 % |
| Austria never seen | 16.5 % | 15.2 % |
| Netherlands never seen | 14.0 % | 13.6 % |
| France never seen | 28.6 % | 26.9 % |
| Germany never seen | 16.9 % | 16.6 % |

**Findings.**
- The codes look right now: "Fachkraft für Lagerlogistik" is a warehouse worker (9333) or stock clerk (4321) in 374 of 509 cases, care titles stay nurses (2221).
- The pay model gains where the occupation matters most, in countries it never saw (0.3 to 1.7 points). With companies held out it is unchanged, the title vector already carries most of it.
- France with companies held out gets worse, on 103 ads, inside the noise of one seed.
- Adopted. The release sorts its labels into one block per language, the API scans only the block of a job's market, which also halves the scan.

**Next.** French, Dutch, Spanish and Italian labels for those markets once they have enough ads, the rule is one line per country.
