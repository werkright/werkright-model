# Job fields read from the ad, 2026-12-19

**Question.** Can learned heads replace the word lists of the job rules (contract, working time, level, workplace,
IT) and assign the 16 job fields, and at what error?

**Setup.** 5,000 ads drawn from the export by market (DE 1,750, GB 1,000, AT 500, CH 500, NL 375, others 875),
title and the first 2,500 characters of the description, labelled by agents against one written guide: contract,
working time, level, workplace, IT, years of experience and pay in the text, then the job field (16 ids, the
owner's list with boundary examples). The labels stay outside the repo. Features: hashed word and character
n-grams of title and description (2^18 buckets, defined in `werkright_model.fields` and reproduced in the API) plus
the production title vector. One logistic regression per field, 5 fold. Each head says unknown below a confidence
chosen on the held out folds so that at most 10 percent of the values it sets are wrong.

| Field | Rules: stated values found | Rules: wrong when set | Head: found | Head: wrong when set |
|---|---|---|---|---|
| Contract | 72.5 % | 46.5 % | 67.2 % | 9.9 % |
| Working time | 70.2 % | 6.9 % | 61.6 % | 9.9 % |
| Level | 16.5 % | 14.4 % | 64.7 % | 14.8 % (own limit, see below) |
| Workplace | 0 % (never read from text) | | 77.3 % | 9.9 % |
| IT | 92.4 % | 7.6 % | 96.4 % | 3.6 % |
| Job field (16) | | | 78.8 % | 9.7 % |

Without abstaining: contract 82.8 % accuracy (rules 60.8 %), level 74.1 % (rules 66.2 % reading no level as mid),
workplace 81.8 %, IT 96.4 %.

**Findings.**
- The rules set contracts they cannot know: an ad that only states a working time became permanent (485 of the
  2,000 first ads), and agency work became fixed term (68), so they are wrong in almost half of the cases they set.
- A small embedding of the whole text (multilingual-e5-small) adds under one point over n-grams plus the title
  vector on 5,000 labels, at 48 to 96 ms per ad on a CPU. Not used.
- Working time stays with the rules, which are more precise than the head at a similar share found.
- Shipped as fields.json and fields.bin in the release, applied by the API's estimate pass. The job field head
  abstains on 21 percent of stated fields, those keep the title and occupation rule.

**Next.** Experience years and pay in the text are numbers, a span tagger could raise the rules' recall (74 and 68
percent found at 92 and 94 percent right).

**Level at the rule's own error.** At 10 percent wrong the level head abstained on plain titles like "Senior HR
Manager". The title rule it replaces was wrong 14.4 percent of the time, so level gets that limit (15 percent):
it then finds 64.7 percent of stated levels against the rule's 16.5. The rule as a fallback behind the head added
5 points found for 1.6 more wrong, so it is not kept. Release 202612192100.
