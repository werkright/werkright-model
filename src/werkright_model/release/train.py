"""Trains the released pay model and writes everything the API needs to run it, to artifacts/pay/.

uv run --no-sync python -m werkright_model.release.train [--encoder-dir artifacts/encoder]

Everything goes through the exported int8 encoder (artifacts/encoder/model.int8.onnx) the API runs, so the
occupation codes and title vectors the model learns from are the ones production computes:
  labels.f16.npy, labels.json  ESCO labels (German and English) as unit vectors, with ESCO uri and ISCO code
  pca.json                     mean and components that reduce a title vector to DIMS numbers
  model.json                   the LightGBM booster as JSON (trees with numeric and categorical splits)
  levels.json                  the value list of every categorical feature, a value's index is its code
  calibration.json             half width of the 80 percent range in log pay per country, `*` for the rest, around the
                               trees alone (the ranges around the blend with the word net are in net.json)
  vectors.json                 inputs with the expected log pay, the Rust implementation must reproduce them
  freelance.json               the day rate model for freelance projects: booster, levels, ranges, test cases
  meta.json                    version, features, wage anchors (data/anchors.json), data size, evaluation numbers
  knn_*                        the training titles the API looks up for the nearest titles' pay (heads.knn), meta `knn`
  net.json, net_*, net.f32     the word net (heads.word_net) averaged with the trees, meta `net`. An API that does not
                               know it, or a release without it, estimates with the trees alone
"""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from werkright_model.data import SEED, company_split
from werkright_model.encoder import onnx_encode
from werkright_model.heads import knn, word_net
from werkright_model.heads.freelance import CATEGORIES as FREELANCE_CATEGORIES
from werkright_model.heads.freelance import PARAMS as FREELANCE_PARAMS
from werkright_model.heads.freelance import ROUNDS as FREELANCE_ROUNDS
from werkright_model.heads.freelance import load as load_freelance
from werkright_model.heads.occupation import label_language
from werkright_model.heads.paymodel import (
    CATEGORIES,
    DIMS,
    anchor_features,
    calibrate,
    load,
    report,
    wrong_label,
)

LABEL_LANGUAGES = ["de", "en"]
PARAMS = dict(objective="regression_l1", learning_rate=0.05, num_leaves=63, min_data_in_leaf=20, feature_fraction=0.6, verbose=-1, seed=SEED)
ROUNDS = 900
# A country's held out error is recorded from this many test ads on. release.py gates countries from 500 ads, the
# API shows estimates outside the euro area only for countries recorded here with a small enough error.
GATE_MIN_ADS = 30
# Weight of the word net's log pay in the estimate. A weight fitted on the calibration companies was no better on
# companies held out (docs/experiments/2026-12-21-word-net.md).
BLEND = 0.5


NUMERICS = ["experience_years", "similarity", "wage_region", "wage_country", "wage_occupation"]


def features(part: pd.DataFrame, reduced: np.ndarray, levels: dict[str, list[str]], anchors: dict, categories: list[str] = CATEGORIES, near: pd.DataFrame | None = None) -> pd.DataFrame:
    """The feature frame in the exact column order the API builds, title numbers, then NUMERICS, then the nearest
    titles' pay (employees only), then codes."""
    x = pd.DataFrame(reduced, index=part.index, columns=[f"e{i}" for i in range(DIMS)])
    x["experience_years"] = part.experience_years.astype(float)
    x["similarity"] = part.similarity.astype(float)
    x = x.join(anchor_features(part, anchors))
    if near is not None:
        x = x.join(near)
    for c in categories:
        x[c] = pd.Categorical(part[c], categories=levels[c])
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--encoder-dir", type=Path, default=Path("artifacts/encoder"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/pay"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    anchors = json.loads((args.data / "anchors.json").read_text())
    onnx = args.encoder_dir / "model.int8.onnx"

    esco = pd.read_parquet(args.data / "esco.parquet")
    # One block per language, in LABEL_LANGUAGES order, so the API scans only the block of a job's market language.
    esco = esco[esco.lang.isin(LABEL_LANGUAGES)].drop_duplicates(["lang", "uri", "label"])
    esco = esco.sort_values("lang", key=lambda l: l.map(LABEL_LANGUAGES.index), kind="stable").reset_index(drop=True)
    labels = onnx_encode(onnx, esco.label.tolist()).astype(np.float16)
    np.save(args.out / "labels.f16.npy", labels)
    (args.out / "labels.json").write_text(json.dumps({"uri": esco.uri.tolist(), "isco": esco.isco.tolist(), "lang": esco.lang.tolist()}))
    print(len(esco), "ESCO labels encoded")

    def code(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Title vectors through the production encoder and the occupation as the API codes it: each job against the
        labels of its market's language only (werkright_model.heads.occupation, label_language)."""
        df = df.drop(columns=["isco", "similarity"]).reset_index(drop=True)
        titles = df.clean.drop_duplicates()
        vectors = onnx_encode(onnx, titles.tolist())
        emb = vectors[df.clean.map(dict(zip(titles, range(len(titles))))).to_numpy(dtype=int)]
        best = np.zeros(len(df), dtype=int)
        df["similarity"] = 0.0
        for lang, rows in df.groupby(df.country.map(label_language)).indices.items():
            block = np.flatnonzero(esco.lang.to_numpy() == lang)
            # Single precision like the API, numpy multiplies half precision matrices without BLAS and took two hours.
            targets = labels[block].astype(np.float32).T
            for i in range(0, len(rows), 2048):
                part = rows[i : i + 2048]
                sims = emb[part] @ targets
                pick = sims.argmax(1)
                best[part] = block[pick]
                df.loc[df.index[part], "similarity"] = sims[np.arange(len(part)), pick].astype(float)
        isco = esco.isco.to_numpy()[best]
        df["isco1"], df["isco2"], df["isco3"] = [pd.Series(isco, index=df.index).str[:n] for n in (1, 2, 3)]
        return df, emb

    df, emb = code(load(args.data))

    # Evaluation on held out companies, then the release model on everything but the calibration slice. Wrong labels
    # stay out of training and out of the nearest titles, test and calibration keep every ad.
    fit, cal, test = company_split(df)
    print(f"{wrong_label(fit).sum() + wrong_label(test).sum()} training ads with a wrong label left out")
    fit = fit[~wrong_label(fit)]
    pca = PCA(DIMS, random_state=SEED).fit(emb[fit.index])
    levels = {c: sorted(df[c].unique()) for c in CATEGORIES}
    reduce = lambda part: pca.transform(emb[part.index])
    ref = knn.Reference(emb[fit.index], fit)
    near = lambda part: knn.frame(ref.features(emb[part.index], part.country), part.index)
    fit_near = knn.frame(ref.out_of_fold(emb[fit.index], fit), fit.index)
    booster = lgb.train(PARAMS, lgb.Dataset(features(fit, reduce(fit), levels, anchors, near=fit_near), fit.y), ROUNDS)
    trees = lambda part: booster.predict(features(part, reduce(part), levels, anchors, near=near(part)))

    read = word_net.inputs(df, emb, levels, anchor_features(df, anchors), word_net.grams(df.clean, df.description))
    sizes = [len(v) for v in levels.values()]
    of = lambda part: read[part.index.to_numpy()]
    epochs = word_net.pick_epochs(of(fit), fit.y.to_numpy(), sizes, of(cal), cal.y.to_numpy())
    net = word_net.Net(of(fit), fit.y.to_numpy(), sizes, epochs)
    blended = lambda part: (1 - BLEND) * trees(part) + BLEND * net.predict(of(part))

    widths = calibrate(cal, blended(cal))
    tree_pred, net_pred, pred = trees(test), net.predict(of(test)), blended(test)
    report("held out companies, trees", test, tree_pred)
    report("held out companies, word net", test, net_pred)
    report("held out companies", test, pred, widths)
    real = test.pay_yearly.to_numpy()
    err = np.abs(np.exp(pred) - real) / real
    inside = np.abs(test.y.to_numpy() - pred) <= test.country.map(lambda c: widths.get(c, widths["*"])).to_numpy()

    release = pd.concat([fit, test[~wrong_label(test)]])
    pca = PCA(DIMS, random_state=SEED).fit(emb[release.index])
    reduce = lambda part: pca.transform(emb[part.index])
    ref = knn.Reference(emb[release.index], release)
    release_near = knn.frame(ref.out_of_fold(emb[release.index], release), release.index)
    booster = lgb.train(PARAMS, lgb.Dataset(features(release, reduce(release), levels, anchors, near=release_near), release.y), ROUNDS)
    net = word_net.Net(of(release), release.y.to_numpy(), sizes, epochs)

    (args.out / "pca.json").write_text(json.dumps({"mean": pca.mean_.tolist(), "components": pca.components_.tolist()}))
    (args.out / "model.json").write_text(json.dumps(booster.dump_model()))
    (args.out / "levels.json").write_text(json.dumps(levels))
    (args.out / "calibration.json").write_text(json.dumps(calibrate(cal, trees(cal))))
    sample = cal.sample(50, random_state=SEED)
    sample_near = near(sample)
    sample_x = features(sample, reduce(sample), levels, anchors, near=sample_near)
    number = lambda v: None if pd.isna(v) else (float(v) if not isinstance(v, str) else v)
    cases = [
        {
            "title": t,
            "description": text,
            "country": country,
            "embedding": emb[i].tolist(),
            "features": [number(v) for v in sample_x.loc[i].tolist()],
            "codes": [int(sample_x[c].cat.codes.loc[i]) for c in CATEGORIES],
            "knn": [number(v) for v in sample_near.loc[i].tolist()],
            "log_pay": float(p),
            "net_log_pay": float(n),
        }
        for i, t, text, country, p, n in zip(sample.index, sample.clean, sample.description.fillna(""), sample.country, booster.predict(sample_x), net.predict(of(sample)))
    ]
    (args.out / "vectors.json").write_text(json.dumps({"columns": list(sample_x.columns), "cases": cases}))
    # The day rate model for freelance projects, on the same title vectors and PCA, in freelance.json.
    fdf, femb = code(load_freelance(args.data))
    fcats = FREELANCE_CATEGORIES
    flevels = {c: sorted(fdf[c].unique()) for c in fcats}
    freduce = lambda part: pca.transform(femb[part.index])
    ffit, fcal, ftest = company_split(fdf)
    frame = lambda part: features(part, freduce(part), flevels, anchors, fcats)
    fbooster = lgb.train(FREELANCE_PARAMS, lgb.Dataset(frame(ffit), ffit.y), FREELANCE_ROUNDS)
    fwidths = calibrate(fcal, fbooster.predict(frame(fcal)))
    fpred = fbooster.predict(frame(ftest))
    ferr = np.abs(np.exp(fpred) - ftest.day_rate.to_numpy()) / ftest.day_rate.to_numpy()
    finside = np.abs(ftest.y.to_numpy() - fpred) <= ftest.country.map(lambda c: fwidths.get(c, fwidths["*"])).to_numpy()
    print(f"freelance held out companies n {len(ftest)}  median error {np.median(ferr) * 100:.1f}%  band covers {finside.mean() * 100:.1f}%")
    frelease = pd.concat([ffit, ftest])
    fbooster = lgb.train(FREELANCE_PARAMS, lgb.Dataset(frame(frelease), frelease.y), FREELANCE_ROUNDS)
    fwidths = calibrate(fcal, fbooster.predict(frame(fcal)))
    fsample = fcal.sample(min(50, len(fcal)), random_state=SEED)
    fsample_x = frame(fsample)
    fcases = [
        {"features": [None if pd.isna(v) else float(v) for v in fsample_x.loc[i].drop(fcats).tolist()], "codes": [int(fsample_x[c].cat.codes.loc[i]) for c in fcats], "log_pay": float(p)}
        for i, p in zip(fsample.index, fbooster.predict(fsample_x))
    ]
    freelance = {
        "target": "log day rate, EUR (GBP and CHF at anchors fx), freelance projects stated per hour or day",
        "numerics": NUMERICS,
        "categories": fcats,
        "levels": flevels,
        "calibration": fwidths,
        "model": fbooster.dump_model(),
        "cases": fcases,
        "projects": len(fdf),
        "held_out_companies": {
            "median_error": float(np.median(ferr)),
            "band_coverage": float(finside.mean()),
            "countries": {c: {"ads": len(i), "median_error": float(np.median(ferr[i]))} for c, i in ftest.groupby("country").indices.items() if len(i) >= GATE_MIN_ADS},
        },
    }
    (args.out / "freelance.json").write_text(json.dumps(freelance))

    meta = {
        "version": time.strftime("%Y%m%d%H%M"),
        "encoder": json.loads((args.encoder_dir / "encoder.json").read_text()),
        "label_languages": LABEL_LANGUAGES,
        "dims": DIMS,
        "split": "company hash",
        "numerics": NUMERICS + knn.NAMES,
        "categories": CATEGORIES,
        "knn": ref.write(args.out),
        "net": net.write(args.out, CATEGORIES, BLEND, calibrate(cal, blended(cal))) | {"epochs": epochs},
        "anchors": {"levels": anchors["levels"], "occupations": anchors["occupations"], "fx": anchors.get("fx", {})},
        "target": "log yearly gross pay, EUR (CHF and GBP at anchors fx), employees",
        "ads": len(df),
        # The API's daily quality check counts jobs first seen after this as unseen by the release.
        "freelance": {k: freelance[k] for k in ("target", "categories", "projects", "held_out_companies")},
        "data_until": pd.to_datetime(df.first_seen, utc=True, format="mixed").max().isoformat(),
        "countries": df.country.value_counts().head(10).to_dict(),
        "held_out_companies": {
            "median_error": float(np.median(err)),
            "parts": {name: float(np.median(np.abs(np.exp(p) - real) / real)) for name, p in (("trees", tree_pred), ("net", net_pred))},
            "within_15": float(np.mean(err < 0.15)),
            "band_coverage": float(inside.mean()),
            "countries": {c: {"ads": len(i), "median_error": float(np.median(err[i]))} for c, i in test.groupby("country").indices.items() if len(i) >= GATE_MIN_ADS},
        },
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("written", args.out, meta["version"])


if __name__ == "__main__":
    main()
