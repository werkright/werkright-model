"""What the pay model learns from employee ads, the ones with stated pay, their labels and the official wage
levels, and how ranges are calibrated. The model itself is heads.word_net, release.train trains, measures and ships it.

Target is log yearly pay in EUR, stated CHF and GBP pay converted at the release's fixed ECB rate (anchors.json fx)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from werkright_model.heads.occupation import clean

YEARLY_MIN, YEARLY_MAX = 8_000, 400_000
EMPLOYEE = {"permanent", "fixed_term", "temp_agency", "internship", "working_student", "apprenticeship"}
CATEGORIES = ["country", "nuts1", "nuts2", "isco1", "isco2", "isco3", "contract", "seniority", "working_time", "workplace", "source_kind"]
# Freelance projects are markets of their own, `DE/freelance`, over all countries `*/freelance`.
PROJECT = "/freelance"
ANY = {False: "*", True: "*" + PROJECT}
COVERAGE = 0.8
MIN_CALIBRATION = 200


def load(data: Path) -> pd.DataFrame:
    """The employee ads with stated pay. An ad that only names an upper end ("up to") does not state its pay."""
    df = pd.read_parquet(data / "jobs.parquet")
    df = df[df.pay_yearly.notna() & ~(df.pay_min.isna() & df.pay_max.notna())]
    freelance = df.freelance.astype(str).str.lower().isin(["t", "true"])
    # Pay outside the euro area counts in euros at the release's fixed reference rate, the API converts back.
    rates = {"EUR": 1.0, **json.loads((data / "anchors.json").read_text()).get("fx", {})}
    df["fx"] = df.pay_currency.map(rates)
    df["pay_yearly"] = df.pay_yearly * df.fx
    df = df[df.pay_currency.isin(rates) & df.pay_yearly.between(YEARLY_MIN, YEARLY_MAX) & ~freelance]
    df = df[df.contract.isin(EMPLOYEE) | df.contract.isna()].copy()
    df = df.drop_duplicates(["title", "company", "pay_yearly"])
    df["y"] = np.log(df.pay_yearly)
    df["clean"] = df.title.map(clean)
    df["company_key"] = df.company.fillna("").str.lower().str.strip()
    nuts = df.nuts3.fillna("")
    df["nuts1"], df["nuts2"] = nuts.str[:3], nuts.str[:4]
    for c in set(CATEGORIES) & set(df):
        df[c] = df[c].fillna("").astype(str)
    return df.reset_index(drop=True)


def wrong_label(df: pd.DataFrame) -> pd.Series:
    """Pay a source states wrong, kept out of training. These are a monthly figure of 15,000 or more and a range whose
    ends are more than three times apart."""
    stated = df.pay_min.fillna(df.pay_max) * df.fx
    return (((df.pay_period == "month") & (stated >= 15_000)) | (df.pay_max > 3 * df.pay_min)).fillna(False).astype(bool)


def anchor_features(part: pd.DataFrame, anchors: dict) -> pd.DataFrame:
    """Official wage levels as log features: the hourly gross wage of the job's NUTS 2 region (else NUTS 1, else
    country) and of its country, and the mean annual earnings of its ISCO major group in its country (else the
    country's mean, else the EU's group)."""
    levels, jobs = anchors["levels"], anchors["occupations"]
    country = part.country.map(lambda c: levels.get(c, np.nan))
    region = [levels.get(n2) or levels.get(n1) or levels.get(c) or np.nan for n2, n1, c in zip(part.nuts2, part.nuts1, part.country)]
    occupation = [jobs.get(c, {}).get(g or "*") or jobs.get(c, {}).get("*") or jobs["EU"].get(g or "*") or np.nan for c, g in zip(part.country, part.isco1)]
    return pd.DataFrame(
        {
            "wage_region": np.log(np.asarray(region, dtype=float)),
            "wage_country": np.log(country.to_numpy(dtype=float)),
            "wage_occupation": np.log(np.asarray(occupation, dtype=float)),
        },
        index=part.index,
    )


def market(df: pd.DataFrame) -> pd.Series:
    return df.country + np.where(df.contract == "freelance", PROJECT, "")


def per_market(cal: pd.DataFrame, miss: np.ndarray) -> dict[str, float]:
    """The miss that COVERAGE of the ads stay under, split conformal, per market and over all countries (`ANY`)."""
    level = lambda r: float(np.quantile(r, min(1.0, COVERAGE * (1 + 1 / len(r)))))
    project = (cal.contract == "freelance").to_numpy()
    at = {ANY[False]: level(miss[~project]), ANY[True]: level(miss[project])}
    for name, idx in market(cal).reset_index(drop=True).groupby(market(cal).to_numpy()).indices.items():
        if len(idx) >= MIN_CALIBRATION:
            at[name] = level(miss[idx])
    return at
