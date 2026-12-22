"""Trains the released pay model and writes everything the API needs to run it, to artifacts/pay/.

uv run --no-sync python -m werkright_model.release.train [--encoder-dir artifacts/encoder]

Everything goes through the exported int8 encoder (artifacts/encoder/model.int8.onnx) the API runs, so the
occupation codes and title vectors the model learns from are the ones production computes:
  labels.f16.npy, labels.json  ESCO labels (German and English) as unit vectors, with ESCO uri and ISCO code
  pca.json                     mean and components that reduce a title vector to DIMS numbers
  net.json, net_*, net.f32     the pay model for employees (heads.word_net), its category values and its ranges
  vectors.json                 inputs with the expected estimates, the Rust implementation must reproduce them
  freelance.json               the day rate model for freelance projects: LightGBM booster, levels, ranges, test cases
  meta.json                    version, wage anchors (data/anchors.json), data size, evaluation numbers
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
from werkright_model.heads import word_net
from werkright_model.heads.freelance import CATEGORIES as FREELANCE_CATEGORIES
from werkright_model.heads.freelance import PARAMS as FREELANCE_PARAMS
from werkright_model.heads.freelance import ROUNDS as FREELANCE_ROUNDS
from werkright_model.heads.freelance import load as load_freelance
from werkright_model.heads.occupation import label_language
from werkright_model.heads.paymodel import DIMS, anchor_features, calibrate, load, wrong_label

LABEL_LANGUAGES = ["de", "en"]
# A country's held out error is recorded from this many test ads on. release.py gates countries from 500 ads, the
# API shows estimates outside the euro area only for countries recorded here with a small enough error.
GATE_MIN_ADS = 30
NUMERICS = ["experience_years", "similarity", "wage_region", "wage_country", "wage_occupation"]


def features(part: pd.DataFrame, reduced: np.ndarray, levels: dict[str, list[str]], anchors: dict) -> pd.DataFrame:
    """The day rate model's features in the exact column order the API builds, title numbers, NUMERICS, codes."""
    x = pd.DataFrame(reduced, index=part.index, columns=[f"e{i}" for i in range(DIMS)])
    x["experience_years"] = part.experience_years.astype(float)
    x["similarity"] = part.similarity.astype(float)
    x = x.join(anchor_features(part, anchors))
    for c in levels:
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
        df = df.reset_index(drop=True)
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
    # stay out of training, test and calibration keep every ad.
    fit, cal, test = company_split(df)
    print(f"{wrong_label(fit).sum() + wrong_label(test).sum()} training ads with a wrong label left out")
    fit = fit[~wrong_label(fit)]
    levels = {c: sorted(df[c].unique()) for c in word_net.CATEGORIES}
    read = word_net.inputs(df, emb, levels, anchor_features(df, anchors), word_net.grams(df.clean, df.description))
    of = lambda part: read[part.index.to_numpy()]
    train = lambda part: word_net.Net(of(part), part.y.to_numpy(), part.country, levels)
    net = train(fit)
    ranges = word_net.Ranges(cal, net.predict(of(cal), cal.country))
    held = net.predict(of(test), test.country)
    low, high = ranges.of(held, test.country)
    real = test.pay_yearly.to_numpy()
    guess = np.exp(word_net.middle(held))
    err = np.abs(guess - real) / real
    # Share of the ads stating a range whose own range holds the estimate. The error counts from the middle of the range.
    half = ((test.pay_max - test.pay_min) / (test.pay_max + test.pay_min)).to_numpy()
    in_stated = float(np.mean(err[half > 0] <= half[half > 0]))
    inside = (test.y.to_numpy() >= low) & (test.y.to_numpy() <= high)
    width = np.exp(high - low)
    print(f"held out companies n {len(test)}  median error {np.median(err) * 100:.2f}%  over 25% off {np.mean(err > 0.25) * 100:.1f}%  inside a stated range {in_stated * 100:.1f}%  range covers {inside.mean() * 100:.1f}%, width x{np.median(width):.2f} ({np.quantile(width, 0.1):.2f} to {np.quantile(width, 0.9):.2f})", flush=True)

    release = pd.concat([fit, test[~wrong_label(test)]])
    net = train(release)
    ranges = word_net.Ranges(cal, net.predict(of(cal), cal.country))
    sample = cal.sample(50, random_state=SEED)
    odds = net.predict(of(sample), sample.country)
    sample_low, sample_high = ranges.of(odds, sample.country)
    wages = anchor_features(sample, anchors)
    number = lambda v: None if pd.isna(v) else float(v)
    cases = [
        {
            "title": t,
            "description": sample.description.fillna("").loc[i],
            "country": sample.country.loc[i],
            "embedding": emb[i].tolist(),
            "wages": [number(v) for v in wages.loc[i, word_net.DENSE]],
            "experience_years": number(sample.experience_years.loc[i]),
            "values": [sample[c].loc[i] for c in levels],
            "log_pay": [float(v) for v in pay],
        }
        for i, t, *pay in zip(sample.index, sample.clean, sample_low, word_net.middle(odds), sample_high)
    ]
    (args.out / "vectors.json").write_text(json.dumps({"cases": cases}))
    pca = PCA(DIMS, random_state=SEED).fit(emb[release.index])
    (args.out / "pca.json").write_text(json.dumps({"mean": pca.mean_.tolist(), "components": pca.components_.tolist()}))
    # The day rate model for freelance projects, on the same title vectors and PCA, in freelance.json.
    fdf, femb = code(load_freelance(args.data))
    fcats = FREELANCE_CATEGORIES
    flevels = {c: sorted(fdf[c].unique()) for c in fcats}
    freduce = lambda part: pca.transform(femb[part.index])
    ffit, fcal, ftest = company_split(fdf)
    frame = lambda part: features(part, freduce(part), flevels, anchors)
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
        "net": net.write(args.out, ranges),
        "anchors": {"levels": anchors["levels"], "occupations": anchors["occupations"], "fx": anchors.get("fx", {})},
        "target": "log yearly gross pay, EUR (CHF and GBP at anchors fx), employees",
        "ads": len(df),
        # The API's daily quality check counts jobs first seen after this as unseen by the release.
        "freelance": {k: freelance[k] for k in ("target", "categories", "projects", "held_out_companies")},
        "data_until": pd.to_datetime(df.first_seen, utc=True, format="mixed").max().isoformat(),
        "countries": df.country.value_counts().head(10).to_dict(),
        "held_out_companies": {
            "median_error": float(np.median(err)),
            "within_15": float(np.mean(err < 0.15)),
            "over_25": float(np.mean(err > 0.25)),
            "in_stated_range": in_stated,
            "band_coverage": float(inside.mean()),
            "countries": {c: {"ads": len(i), "median_error": float(np.median(err[i]))} for c, i in test.groupby("country").indices.items() if len(i) >= GATE_MIN_ADS},
        },
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("written", args.out, meta["version"])


if __name__ == "__main__":
    main()
