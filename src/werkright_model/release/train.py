"""Trains the released pay model and writes everything the API needs to run it, to artifacts/pay/.

uv run --no-sync python -m werkright_model.release.train [--encoder-dir artifacts/encoder]

Everything goes through the exported int8 encoder (artifacts/encoder/model.int8.onnx) the API runs, so the
occupation codes and title vectors the model learns from are the ones production computes:
  labels.f16.npy, labels.json  ESCO labels (German and English) as unit vectors, with ESCO uri and ISCO code
  net.json, net_*, net.f32     the pay model (heads.word_net), its category values and its ranges
  vectors.json                 inputs with the expected estimates, the Rust implementation must reproduce them
  meta.json                    version, wage anchors (data/anchors.json), data size, evaluation numbers
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from werkright_model.data import SEED, company_split
from werkright_model.encoder import onnx_encode
from werkright_model.heads import freelance, word_net
from werkright_model.heads.occupation import label_language
from werkright_model.heads.paymodel import CATEGORIES, anchor_features, load, wrong_label

LABEL_LANGUAGES = ["de", "en"]
# A country's held out error is recorded from this many test ads on. release.py gates countries from 500 ads, the
# API shows estimates outside the euro area only for countries recorded here with a small enough error.
GATE_MIN_ADS = 30


def held_out(ads: pd.DataFrame, pay: np.ndarray, low: np.ndarray, high: np.ndarray) -> dict:
    """The numbers of a release on ads of companies it did not learn from, per country from GATE_MIN_ADS ads on."""
    y = ads.y.to_numpy()
    err = np.abs(np.exp(pay - y) - 1)
    # Share of the ads stating a range whose own range holds the estimate. The error counts from the middle of the range.
    half = ((ads.pay_max - ads.pay_min) / (ads.pay_max + ads.pay_min)).to_numpy()
    return {
        "median_error": float(np.median(err)),
        "within_15": float(np.mean(err < 0.15)),
        "over_25": float(np.mean(err > 0.25)),
        "in_stated_range": float(np.mean(err[half > 0] <= half[half > 0])),
        "band_coverage": float(np.mean((y >= low) & (y <= high))),
        "countries": {c: {"ads": len(i), "median_error": float(np.median(err[i]))} for c, i in ads.groupby("country").indices.items() if len(i) >= GATE_MIN_ADS},
    }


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

    df, emb = code(pd.concat([load(args.data), freelance.load(args.data)], ignore_index=True))
    project = df.contract == "freelance"

    # Evaluation on held out companies, then the release model on everything but the calibration slice. Wrong labels
    # stay out of training, test and calibration keep every ad.
    fit, cal, test = company_split(df)
    print(f"{len(df)} ads, {project.sum()} of them projects, {wrong_label(fit).sum() + wrong_label(test).sum()} training ads with a wrong label left out")
    fit = fit[~wrong_label(fit)]
    levels = {c: sorted(df[c].unique()) for c in CATEGORIES}
    read = word_net.inputs(df, emb, levels, anchor_features(df, anchors), word_net.grams(df.clean, df.description))
    of = lambda part: read[part.index.to_numpy()]

    def train(part: pd.DataFrame) -> word_net.Net:
        ads = part.loc[np.concatenate([part.index[~project[part.index]], np.tile(part.index[project[part.index]], freelance.COPIES)])]
        return word_net.Net(of(ads), ads.y.to_numpy(), ads.country.reset_index(drop=True), levels)

    net = train(fit)
    ranges = word_net.Ranges(cal, net.predict(of(cal), cal.country))
    measured = {}
    for name, ads in (("employees", test[~project[test.index]]), ("projects", test[project[test.index]])):
        odds = net.predict(of(ads), ads.country)
        measured[name] = held_out(ads, word_net.middle(odds), *ranges.of(odds, ads))
        print(f"held out companies, {name} n {len(ads)}", {k: round(v * 100, 2) for k, v in measured[name].items() if k != "countries"}, {c: round(v["median_error"] * 100, 1) for c, v in measured[name]["countries"].items()}, flush=True)

    release = pd.concat([fit, test[~wrong_label(test)]])
    net = train(release)
    ranges = word_net.Ranges(cal, net.predict(of(cal), cal.country))
    sample = pd.concat([part.sample(25, random_state=SEED) for part in (cal[~project[cal.index]], cal[project[cal.index]])])
    odds = net.predict(of(sample), sample.country)
    sample_low, sample_high = ranges.of(odds, sample)
    wages = anchor_features(sample, anchors)
    number = lambda v: None if pd.isna(v) else float(v)
    cases = [
        {
            "title": t,
            "description": sample.description.fillna("").loc[i],
            "country": sample.country.loc[i],
            "project": bool(project[i]),
            "embedding": emb[i].tolist(),
            "wages": [number(v) for v in wages.loc[i, word_net.DENSE]],
            "experience_years": number(sample.experience_years.loc[i]),
            "values": [sample[c].loc[i] for c in levels],
            "log_pay": [float(v) for v in pay],
        }
        for i, t, *pay in zip(sample.index, sample.clean, sample_low, word_net.middle(odds), sample_high)
    ]
    (args.out / "vectors.json").write_text(json.dumps({"cases": cases}))

    meta = {
        "version": time.strftime("%Y%m%d%H%M"),
        "encoder": json.loads((args.encoder_dir / "encoder.json").read_text()),
        "label_languages": LABEL_LANGUAGES,
        "split": "company hash",
        "net": net.write(args.out, ranges),
        "anchors": {"levels": anchors["levels"], "occupations": anchors["occupations"], "fx": anchors.get("fx", {})},
        "target": f"log yearly gross pay, EUR (CHF and GBP at anchors fx), a freelance day rate counts for {freelance.FREELANCE_DAYS:.0f} days",
        "ads": len(df),
        # The API's daily quality check counts jobs first seen after this as unseen by the release.
        "data_until": pd.to_datetime(df.first_seen, utc=True, format="mixed").max().isoformat(),
        "countries": df.country.value_counts().head(10).to_dict(),
        "held_out_companies": measured["employees"],
        "freelance": {"projects": int(project.sum()), "held_out_companies": measured["projects"]},
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("written", args.out, meta["version"])


if __name__ == "__main__":
    main()
