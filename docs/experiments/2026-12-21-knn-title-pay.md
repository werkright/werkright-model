# Pay of the nearest training titles as features, 2026-12-21

**Question.** The error analysis of 2026-12-21 found the pay of the nearest training titles (kNN) worth about 2 points of median error, because PCA 64 of the title vector loses the exact job. Does it hold in the release pipeline, with the int8 encoder the API runs and vectors small enough to ship?

**Data.** Export of the dev copy wr_search of 2026-12-20 (production's open jobs), 117,955 employee ads with stated yearly pay after `paymodel.load`. Companies held out by the company hash, 22,025 test ads.

**Setup.** `heads/knn.py`, used by `release/train.py`.

- Reference set is every training ad of the release. Its title vector from the int8 encoder (1024 numbers, unit length) goes through a PCA to 256 fitted on the training vectors, is normalized again and stored as float16 with its log pay (float32) and country (uint8 index).
- A job's vector goes the same way, cosine against every reference row, the 20 most similar (ties to the lower row). Features knn20 and knn5 (median log pay of the nearest 20 and 5, the lower middle value for an even count), knn_w (softmax of 20 times the cosine as weights over the 20), knn_top (best cosine) and knn_country (median of the nearest 20 of the job's own country, NaN below 20 reference ads of it). They follow the wage anchors in the feature order.
- Training rows get them out of fold, GroupKFold(5) by company, each fold against the other four. Calibration and test ads are looked up against the whole training part.
- Training also leaves out labels the job rules before version 17 read wrong (an employee hourly rate of 40 EUR or more, a monthly figure of 15,000 or more, a range more than 3 times apart), 3,467 ads. Test and calibration keep every ad.
- The freelance day rate model is unchanged and keeps its own numerics (`freelance.json` `numerics`).

**PCA size.** In the analysis setup (sentence-transformers vectors, calibration joined to training, 3 seeds, kNN2 with clean labels) the full 1024 numbers give 12.07, PCA 256 with float16 storage 12.09, PCA 128 12.11. The baseline there is 14.06. PCA 256 keeps the whole gain.

**Numbers.** Median error with companies held out, in percent. Baseline is the current `release/train.py` on the same export, live is release 202612201807 as its meta recorded it on the export of 2026-12-20.

| Release | All | GB | DE | AT | NL | CH | IT jobs | IT in DE | Within 15 % |
|---|---|---|---|---|---|---|---|---|---|
| Live 202612201807 (its own export) | 14.36 | 13.40 | 14.77 | 13.32 | 14.92 | 18.86 | | | 51.7 |
| Baseline, same export | 14.48 | 13.60 | 14.69 | 13.33 | 14.89 | 20.95 | 13.43 | 12.27 | 51.3 |
| kNN title pay and clean labels | **12.34** | **11.56** | **12.16** | **11.69** | **12.07** | 20.69 | **12.72** | **11.68** | **57.1** |

The 80 percent band covers 80.5 percent of held out ads (width x2.03, baseline x2.14). Test ads are 3,574 IT jobs, CH has 226 test ads. The freelance model moves from 15.4 to 15.2 (it only shares the title PCA).

**Release files.** 101,086 reference rows.

| File | Bytes |
|---|---|
| knn_vectors.f16 | 51,756,032 |
| knn_y.f32 | 404,344 |
| knn_country.u8 | 101,086 |
| knn_projection.f32 | 1,048,576 |
| knn_mean.f32 | 4,096 |

The publish gate against the live release passes. Every case in `vectors.json` carries its `country` and its five `knn` values. Recomputed from the release files with plain numpy they match within 3e-6, and the API's `check-model` reproduces all 50 within 1e-3.

**Conclusion.** The nearest titles plus clean labels take 2.1 points off the held out median error (14.48 to 12.34), as the analysis predicted, and improve every country with at least 500 test ads. The release adds 53 MB. Next steps from the analysis are the hashed n-gram ridge over title and description and the company effect.
