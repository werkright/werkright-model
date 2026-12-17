# Pretrained bases against training from scratch, 2026-12-17

**Question.** Does a job specific pretrained base matter, and could a fresh model trained only on our ads do as well?

**Setup.** As in the fine-tuning experiment, title input only, one seed per run, so differences under about one point are noise. The fresh model is a 4 layer encoder (hidden size 256) with the XLM-R tokenizer and random weights, learning rate 3e-4.

| Base, fine-tuned | Median error | Within 15 % | MAE |
|---|---|---|---|
| JobBERT v3 (job titles, 4 languages) | 14.4 % | 51.9 % | 12,378 EUR |
| XLM-R base (general, 100 languages) | 14.3 % | 51.5 % | 12,954 EUR |
| multilingual-e5-base (general embeddings) | 13.9 % | 53.1 % | 12,332 EUR |
| Fresh model, no pretraining | 17.4 % | 43.7 % | 14,322 EUR |
| Title TF-IDF + ridge, for reference | 16.8 % | 45.3 % | 14,529 EUR |

**Findings.**
- The fresh model is 3 to 3.5 points behind every pretrained base and even behind TF-IDF. Ten thousand titles cannot teach a language.
- After fine-tuning the pretrained bases land within half a point. JobBERT's lead only exists frozen.
- The base is chosen for EU language coverage, licence and CPU speed. Next candidates mmBERT base and multilingual-e5 with the description.
