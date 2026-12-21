"""The day rate model for freelance projects, evaluated on held out companies.

uv run --no-sync python -m werkright_model.heads.freelance [--onnx artifacts/encoder/model.int8.onnx]

The crawler stores a freelancer's stated rate as `pay_yearly`, the rate over FREELANCE_DAYS billable days of
FREELANCE_DAY_HOURS hours (werkright-core pay.rs), so the day rate is `pay_yearly / FREELANCE_DAYS` whatever period
the ad stated. Target is the log day rate in EUR, GBP rates converted at the release's fixed rate. Features are the ones of the employee model, minus the contract
kind (always freelance) and working time (rarely stated for projects).

Two baselines show what the model adds: the median day rate of all training ads, and the median of the ad's ISCO
two digit group.
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from werkright_model.data import SEED, company_split
from werkright_model.encoder import embed
from werkright_model.heads.occupation import clean
from werkright_model.heads.paymodel import COVERAGE, DIMS

FREELANCE_DAYS = 200.0
DAY_MIN, DAY_MAX = 120, 2_500
CATEGORIES = ["country", "nuts1", "nuts2", "isco1", "isco2", "isco3", "seniority", "workplace", "source_kind"]
PARAMS = dict(objective="regression_l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.6, verbose=-1, seed=SEED)
ROUNDS = 600


def load(data: Path) -> pd.DataFrame:
    jobs = pd.read_parquet(data / "jobs.parquet")
    occ = pd.read_parquet(data / "occupations.parquet", columns=["id", "isco", "similarity"])
    df = jobs.merge(occ, on="id", how="left")
    freelance = df.freelance.astype(str).str.lower().isin(["t", "true"])
    # Monthly and yearly figures in ads marked freelance are mostly employee salaries (about 220 EUR a day), a
    # project rate is stated per hour or per day.
    # GBP rates count in euros at the release's fixed ECB rate (anchors.json fx), like the employee model.
    rates = {"EUR": 1.0, **json.loads((data / "anchors.json").read_text()).get("fx", {})}
    df = df[freelance & df.pay_currency.isin(rates) & df.pay_period.isin(["hour", "day"])].copy()
    df["pay_yearly"] = df.pay_yearly * df.pay_currency.map(rates)
    df["day_rate"] = df.pay_yearly / FREELANCE_DAYS
    df = df[df.day_rate.between(DAY_MIN, DAY_MAX)]
    df = df.drop_duplicates(["title", "company", "day_rate"])
    df["y"] = np.log(df.day_rate)
    df["clean"] = df.title.map(clean)
    # Project boards often hide the client, such an ad is its own group instead of one giant nameless company.
    company = df.company.fillna("").str.lower().str.strip()
    df["company_key"] = company.where(company != "", "ad:" + df.id.astype(str))
    nuts = df.nuts3.fillna("")
    df["nuts1"], df["nuts2"] = nuts.str[:3], nuts.str[:4]
    isco = df.isco.fillna("")
    df["isco1"], df["isco2"], df["isco3"] = isco.str[:1], isco.str[:2], isco.str[:3]
    for c in CATEGORIES:
        df[c] = df[c].fillna("").astype(str)
    return df.reset_index(drop=True)


def asking_rate(part: pd.DataFrame, asking: dict) -> np.ndarray:
    """Log median asking day rate of freelancers in the project's country and ISCO 2 group, else ISCO 1, else country."""
    a2, a1, ac = asking["country_isco2"], asking["country_isco1"], asking["country"]
    values = [a2.get(f"{c}|{g2}") or a1.get(f"{c}|{g1}") or ac.get(c) or np.nan for c, g2, g1 in zip(part.country, part.isco2, part.isco1)]
    return np.log(np.asarray(values, dtype=float))


def frame(part: pd.DataFrame, reduced: np.ndarray, levels: dict[str, list[str]], asking: dict | None = None) -> pd.DataFrame:
    x = pd.DataFrame(reduced, index=part.index, columns=[f"e{i}" for i in range(DIMS)])
    x["experience_years"] = part.experience_years.astype(float)
    x["similarity"] = part.similarity.astype(float)
    if asking:
        x["asking_rate"] = asking_rate(part, asking)
    for c in CATEGORIES:
        x[c] = pd.Categorical(part[c], categories=levels[c])
    return x


def errors(test: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    real = test.day_rate.to_numpy()
    return np.abs(np.exp(pred) - real) / real


def line(name: str, err: np.ndarray, extra: str = "") -> None:
    print(f"{name:28s} median error {np.median(err) * 100:5.1f}%  within 15% {np.mean(err < 0.15) * 100:5.1f}%{extra}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--encoder", default="TechWolf/JobBERT-v3")
    ap.add_argument("--onnx", type=Path, help="embed with this exported encoder instead, as production does")
    ap.add_argument("--asking", action="store_true", help="add the asking rate level of data/asking.json")
    args = ap.parse_args()
    asking = json.loads((args.data / "asking.json").read_text()) if args.asking else None

    df = load(args.data)
    print(len(df), "freelance ads with a EUR day rate,", df.company_key.nunique(), "companies")
    print(df.country.value_counts().head(6).to_dict())
    print("stated periods", df.pay_period.value_counts().to_dict())
    emb = embed(df, args.encoder, args.onnx)

    fit, cal, test = company_split(df)
    print(f"fit {len(fit)}, calibration {len(cal)}, test {len(test)} (companies held out)")

    line("median of all", errors(test, np.full(len(test), fit.y.median())))
    by_group = fit.groupby("isco2").y.median()
    line("median of ISCO 2 group", errors(test, test.isco2.map(by_group).fillna(fit.y.median()).to_numpy()))

    pca = PCA(DIMS, random_state=SEED).fit(emb[fit.index])
    levels = {c: sorted(df[c].unique()) for c in CATEGORIES}
    reduce = lambda part: pca.transform(emb[part.index])
    booster = lgb.train(PARAMS, lgb.Dataset(frame(fit, reduce(fit), levels, asking), fit.y), ROUNDS)
    width = float(np.quantile(np.abs(cal.y.to_numpy() - booster.predict(frame(cal, reduce(cal), levels, asking))), min(1.0, COVERAGE * (1 + 1 / len(cal)))))
    pred = booster.predict(frame(test, reduce(test), levels, asking))
    inside = np.abs(test.y.to_numpy() - pred) <= width
    line("LightGBM", errors(test, pred), f"  80% band covers {inside.mean() * 100:5.1f}%, width x{np.exp(2 * width):.2f}")
    for country, idx in test.groupby("country").indices.items():
        if len(idx) >= 30:
            line(f"  {country or 'no country'} (n {len(idx)})", errors(test.iloc[idx], pred[idx]))


if __name__ == "__main__":
    main()
