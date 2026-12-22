"""What the pay model learns from freelance projects, the ones that state a rate per hour or day.

The crawler stores a freelancer's stated rate as `pay_yearly`, the rate over FREELANCE_DAYS billable days of 8 hours
(werkright-core pay.rs), so the day rate is `pay_yearly / FREELANCE_DAYS` whatever period the ad stated.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from werkright_model.heads.occupation import clean

FREELANCE_DAYS = 200.0
DAY_MIN, DAY_MAX = 120, 2_500
# A project counts this often in training, there are twenty times more employee ads.
COPIES = 3


def load(data: Path) -> pd.DataFrame:
    """Monthly and yearly figures in ads marked freelance are mostly employee salaries (about 220 EUR a day), they stay
    out, as does an amount from the text whose period was only guessed ("150 EUR for every contact")."""
    df = pd.read_parquet(data / "jobs.parquet")
    freelance = df.freelance.astype(str).str.lower().isin(["t", "true"])
    # GBP rates count in euros at the release's fixed ECB rate (anchors.json fx), like the employees' pay.
    rates = {"EUR": 1.0, **json.loads((data / "anchors.json").read_text()).get("fx", {})}
    guessed = df.pay_from.isin(["description", "model"]) & (df.pay_inferred == "period")
    df = df[freelance & df.pay_currency.isin(rates) & df.pay_period.isin(["hour", "day"]) & ~guessed].copy()
    df["pay_yearly"] = df.pay_yearly * df.pay_currency.map(rates)
    df["day_rate"] = df.pay_yearly / FREELANCE_DAYS
    df = df[df.day_rate.between(DAY_MIN, DAY_MAX)]
    df["clean"] = df.title.map(clean)
    df = df.drop_duplicates(["clean", "company", "day_rate"])
    df["y"] = np.log(df.pay_yearly)
    df["contract"] = "freelance"
    # Project boards often hide the client, such an ad is its own group instead of one giant nameless company.
    company = df.company.fillna("").str.lower().str.strip()
    df["company_key"] = company.where(company != "", "ad:" + df.id.astype(str))
    nuts = df.nuts3.fillna("")
    df["nuts1"], df["nuts2"] = nuts.str[:3], nuts.str[:4]
    for c in ("country", "seniority", "working_time", "workplace", "source_kind"):
        df[c] = df[c].fillna("").astype(str)
    return df.reset_index(drop=True)
