"""Freelancers' asking day rates per country and occupation, an anchor for the day rate model, from data/profile-rates.ndjson.

uv run --no-sync python -m werkright_model.sources.asking [--min 15]

The rows (job title, country, stated hourly rate, currency, experience bracket, nothing that names a person) come from
public freelancer profiles collected by the private werkright-sites tools. Each title is coded to an ISCO group the
way the API codes jobs (production encoder, labels in the market's language), the hourly rate becomes a day rate of
8 hours in EUR at the release's fixed rate, and only medians of at least --min profiles are kept, in
data/asking.json: per country and ISCO 2, per country and ISCO 1, per country. The rows file is deleted afterwards.
An asking rate is what freelancers ask, not what projects pay, the model learns the offset from projects with a rate.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from werkright_model.encoder import onnx_encode
from werkright_model.heads.occupation import clean, label_language

HOURS = 8
RATE_MIN, RATE_MAX = 20, 400


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--encoder-dir", type=Path, default=Path("artifacts/encoder"))
    ap.add_argument("--min", type=int, default=15)
    ap.add_argument("--keep-rows", action="store_true", help="keep the rows file, for checking")
    args = ap.parse_args()
    rows_file = args.data / "profile-rates.ndjson"
    rows = pd.read_json(rows_file, lines=True)
    fx = {"EUR": 1.0, **json.loads((args.data / "anchors.json").read_text()).get("fx", {})}
    rows = rows[rows.currency.isin(fx) & rows.rate.between(RATE_MIN, RATE_MAX) & rows.country.notna()].copy()
    rows["day"] = rows.rate * rows.currency.map(fx) * HOURS
    rows["clean"] = rows.title.map(clean)

    esco = pd.read_parquet(args.data / "esco.parquet")
    onnx = args.encoder_dir / "model.int8.onnx"
    titles = rows.clean.drop_duplicates()
    vectors = onnx_encode(onnx, titles.tolist())
    emb = vectors[rows.clean.map(dict(zip(titles, range(len(titles))))).to_numpy(dtype=int)]
    isco = np.empty(len(rows), dtype=object)
    for lang, idx in rows.reset_index(drop=True).groupby(rows.country.map(label_language).to_numpy()).indices.items():
        labels = esco[esco.lang == lang].drop_duplicates(["uri", "label"]).reset_index(drop=True)
        label_vectors = onnx_encode(onnx, labels.label.tolist()).astype(np.float16)
        isco[idx] = labels.isco.to_numpy()[(emb[idx].astype(np.float16) @ label_vectors.T).argmax(1)]
    rows["isco"] = isco
    rows["isco1"], rows["isco2"] = rows.isco.str[:1], rows.isco.str[:2]

    def medians(keys: list[str]) -> dict[str, float]:
        g = rows.groupby(keys).day.agg(["median", "size"])
        return {"|".join(map(str, k if isinstance(k, tuple) else (k,))): round(float(m), 1) for k, (m, n) in g.iterrows() if n >= args.min}

    out = {
        "unit": "EUR asking day rate (8 hours), median of freelancer profiles",
        "profiles": len(rows),
        "country_isco2": medians(["country", "isco2"]),
        "country_isco1": medians(["country", "isco1"]),
        "country": medians(["country"]),
    }
    (args.data / "asking.json").write_text(json.dumps(out, indent=1))
    print(len(rows), "profiles,", {k: len(v) for k, v in out.items() if isinstance(v, dict)}, "medians, country", out["country"])
    if not args.keep_rows:
        rows_file.unlink()


if __name__ == "__main__":
    main()
