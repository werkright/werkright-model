# Contract type from the ad text, 2026-12-18

**Question.** After the job rules and the source priors, 1 percent of open jobs (4,530 of 446,462 on production) still have no contract type. Can a classifier on the ad's text fill them?

**Setup.** Export of 2026-12-18. The unknown ones are almost all job board ads (StepStone, Indeed, Arbeitnow, Wellfound) that state no type. Labels are the 17,782 job board ads whose contract the rules read from the stated type, the title or the description: permanent 59 %, freelance 17 %, internship 9 %, fixed term 7 %, working student 4 %, apprenticeship 3 %. TF-IDF of title and description (words and word pairs), logistic regression, whole companies held out. Code `werkright_model.contract`.

| | Covers | Accuracy |
|---|---|---|
| Always permanent | 100 % | 58.7 % |
| Classifier | 100 % | 86.2 % |
| Classifier, confidence 0.8 | 72 % | 95.1 % |
| Classifier, confidence 0.9 | 58 % | 96.4 % |
| Classifier, confidence 0.95 | 41 % | 97.9 % |

**Findings.**
- On ads like the labelled ones the text says a lot: 96 percent right on the 58 percent it is sure of.
- The ads that are actually unknown are different. The classifier is sure (0.9) of only 742 of the 4,101 in the export (568 permanent, 174 freelance), 0.17 percent of open jobs. They state no type because their text says little about it.
- Not shipped. A learned model inside the job rules (werkright-core, versioned with every rule change) for 0.17 percent of jobs costs more than it gives. The unknown ones stay unknown and are shown without a contract chip.

**Next.** Worth another look if a source with many untyped ads appears, or if the contract type becomes a field of the text encoder's fine-tuning (one model for pay and type, as in the research plan).
