"""Trains the released pay model and writes everything the API needs to run it, to artifacts/pay/.

uv run --no-sync python -m werkright_model.train [--encoder-dir artifacts/encoder]

Everything goes through the exported int8 encoder (artifacts/encoder/model.int8.onnx) the API runs, so the
occupation codes and title vectors the model learns from are the ones production computes:
  labels.f16.npy, labels.json  ESCO labels (German and English) as unit vectors, with ESCO uri and ISCO code
  pca.json                     mean and components that reduce a title vector to DIMS numbers
  model.json                   the LightGBM booster as JSON (trees with numeric and categorical splits)
  levels.json                  the value list of every categorical feature, a value's index is its code
  calibration.json             half width of the 80 percent range in log pay per country, `*` for the rest
  vectors.json                 inputs with the expected log pay, the Rust implementation must reproduce them
  meta.json                    version, features, wage anchors (data/anchors.json), data size, evaluation numbers
"""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit

from werkright_model.data import SEED
from werkright_model.occupation import label_language
from werkright_model.paymodel import CATEGORIES, DIMS, anchor_features, calibrate, load, onnx_encode, report

LABEL_LANGUAGES = ["de", "en"]
PARAMS = dict(objective="regression_l1", learning_rate=0.05, num_leaves=63, min_data_in_leaf=20, feature_fraction=0.6, verbose=-1, seed=SEED)
ROUNDS = 900
# A country's held out error is recorded from this many test ads on. release.py gates countries from 500 ads, the
# API shows estimates outside the euro area only for countries recorded here with a small enough error.
GATE_MIN_ADS = 30


NUMERICS = ["experience_years", "similarity", "wage_region", "wage_country", "wage_occupation"]


def features(part: pd.DataFrame, reduced: np.ndarray, levels: dict[str, list[str]], anchors: dict) -> pd.DataFrame:
    """The feature frame in the exact column order the API builds: title numbers, then NUMERICS, then codes."""
    x = pd.DataFrame(reduced, index=part.index, columns=[f"e{i}" for i in range(DIMS)])
    x["experience_years"] = part.experience_years.astype(float)
    x["similarity"] = part.similarity.astype(float)
    x = x.join(anchor_features(part, anchors))
    for c in CATEGORIES:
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

    df = load(args.data).drop(columns=["isco", "similarity"])
    titles = df.clean.drop_duplicates()
    vectors = onnx_encode(onnx, titles.tolist())
    row = df.clean.map(dict(zip(titles, range(len(titles))))).to_numpy(dtype=int)
    emb = vectors[row]
    # Each job against the labels of its market's language only (werkright_model.occupation, label_language).
    best = np.zeros(len(df), dtype=int)
    df["similarity"] = 0.0
    for lang, rows in df.groupby(df.country.map(label_language)).indices.items():
        block = np.flatnonzero(esco.lang.to_numpy() == lang)
        sims = emb[rows].astype(np.float16) @ labels[block].T
        pick = sims.argmax(1)
        best[rows] = block[pick]
        df.loc[df.index[rows], "similarity"] = sims[np.arange(len(rows)), pick].astype(float)
    isco = esco.isco.to_numpy()[best]
    df["isco1"], df["isco2"], df["isco3"] = [pd.Series(isco, index=df.index).str[:n] for n in (1, 2, 3)]

    # Evaluation on held out companies, then the release model on everything but the calibration slice.
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(split.split(df, groups=df.company_key))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    fi, ca = next(inner.split(df.iloc[tr], groups=df.company_key.iloc[tr]))
    fit, cal, test = df.iloc[tr].iloc[fi], df.iloc[tr].iloc[ca], df.iloc[te]
    pca = PCA(DIMS, random_state=SEED).fit(emb[fit.index])
    levels = {c: sorted(df[c].unique()) for c in CATEGORIES}
    reduce = lambda part: pca.transform(emb[part.index])
    booster = lgb.train(PARAMS, lgb.Dataset(features(fit, reduce(fit), levels, anchors), fit.y), ROUNDS)
    widths = calibrate(cal, booster.predict(features(cal, reduce(cal), levels, anchors)))
    pred = booster.predict(features(test, reduce(test), levels, anchors))
    report("held out companies", test, pred, widths)
    real = test.pay_yearly.to_numpy()
    err = np.abs(np.exp(pred) - real) / real
    inside = np.abs(test.y.to_numpy() - pred) <= test.country.map(lambda c: widths.get(c, widths["*"])).to_numpy()

    release = pd.concat([fit, test])
    pca = PCA(DIMS, random_state=SEED).fit(emb[release.index])
    reduce = lambda part: pca.transform(emb[part.index])
    booster = lgb.train(PARAMS, lgb.Dataset(features(release, reduce(release), levels, anchors), release.y), ROUNDS)
    widths = calibrate(cal, booster.predict(features(cal, reduce(cal), levels, anchors)))

    (args.out / "pca.json").write_text(json.dumps({"mean": pca.mean_.tolist(), "components": pca.components_.tolist()}))
    (args.out / "model.json").write_text(json.dumps(booster.dump_model()))
    (args.out / "levels.json").write_text(json.dumps(levels))
    (args.out / "calibration.json").write_text(json.dumps(widths))
    sample = cal.sample(50, random_state=SEED)
    sample_x = features(sample, reduce(sample), levels, anchors)
    cases = [
        {"title": t, "embedding": emb[i].tolist(), "features": [None if pd.isna(v) else (float(v) if not isinstance(v, str) else v) for v in sample_x.loc[i].tolist()], "codes": [int(sample_x[c].cat.codes.loc[i]) for c in CATEGORIES], "log_pay": float(p)}
        for i, t, p in zip(sample.index, sample.clean, booster.predict(sample_x))
    ]
    (args.out / "vectors.json").write_text(json.dumps({"columns": list(sample_x.columns), "cases": cases}))
    meta = {
        "version": time.strftime("%Y%m%d%H%M"),
        "encoder": json.loads((args.encoder_dir / "encoder.json").read_text()),
        "label_languages": LABEL_LANGUAGES,
        "dims": DIMS,
        "numerics": NUMERICS,
        "categories": CATEGORIES,
        "anchors": {"levels": anchors["levels"], "occupations": anchors["occupations"], "fx": anchors.get("fx", {})},
        "target": "log yearly gross pay, EUR (CHF and GBP at anchors fx), employees",
        "ads": len(df),
        # The API's daily quality check counts jobs first seen after this as unseen by the release.
        "data_until": pd.to_datetime(df.first_seen, utc=True, format="mixed").max().isoformat(),
        "countries": df.country.value_counts().head(10).to_dict(),
        "held_out_companies": {
            "median_error": float(np.median(err)),
            "within_15": float(np.mean(err < 0.15)),
            "band_coverage": float(inside.mean()),
            "countries": {c: {"ads": len(i), "median_error": float(np.median(err[i]))} for c, i in test.groupby("country").indices.items() if len(i) >= GATE_MIN_ADS},
        },
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("written", args.out, meta["version"])


if __name__ == "__main__":
    main()
