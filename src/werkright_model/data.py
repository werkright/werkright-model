"""Loads the exported ads with stated pay and splits them so that no company is on both sides."""

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Plausible yearly pay for a permanent job. Below it the parser stored a monthly or hourly figure as yearly.
YEARLY_MIN, YEARLY_MAX = 15_000, 250_000
GENDER_MARKERS = r"\((m|w|d|f|x|gn|all genders)[^)]*\)|m/w/d|w/m/d|\*in\b|:in\b"
SEED = 7
TEST_SHARE, CALIBRATION_SHARE = 0.2, 0.12


@dataclass
class Split:
    train: pd.DataFrame
    test: pd.DataFrame


def load(data_dir: Path, with_text: bool = False) -> pd.DataFrame:
    """Permanent EUR ads with a plausible stated yearly pay, one row per title, company and pay."""
    csv.field_size_limit(10**9)
    df = pd.read_csv(data_dir / "ads.csv", keep_default_na=False)
    df = df[(df.freelance == "f") & df.pay_yearly.between(YEARLY_MIN, YEARLY_MAX)].copy()
    df = df.drop_duplicates(["title", "company", "pay_yearly"])
    df["clean"] = df.title.str.replace(GENDER_MARKERS, " ", regex=True, flags=re.I)
    df["y"] = np.log(df.pay_yearly)
    if with_text:
        extra = pd.read_csv(data_dir / "text.csv", keep_default_na=False, engine="python").set_index("id")
        df["location"] = df.id.map(extra.location).fillna("")
        # Many descriptions state the pay, every number goes so a model cannot read it off.
        df["description"] = df.id.map(extra.description).fillna("").str.replace(r"\d[\d.,]*", "#", regex=True)
    return df


def by_company(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED) -> Split:
    """Holds out whole companies, so the score says how well the model does for an employer it never saw."""
    split = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    a, b = next(split.split(df, groups=df.company.str.lower()))
    return Split(df.iloc[a].copy(), df.iloc[b].copy())


def company_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit, calibration and test parts by a hash of company_key, so every export holds out the same employers and
    two releases are measured on the same companies (a shuffled split drew new ones whenever the data changed)."""
    slot = df.company_key.map(lambda k: int.from_bytes(hashlib.blake2b(k.encode(), digest_size=8).digest(), "big") / 2**64)
    test = slot < TEST_SHARE
    cal = ~test & (slot < TEST_SHARE + CALIBRATION_SHARE)
    return df[~test & ~cal], df[cal], df[test]
