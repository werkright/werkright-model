"""Splits the exported jobs so that no company is on both sides."""

import hashlib

import pandas as pd

GENDER_MARKERS = r"\((m|w|d|f|x|gn|all genders)[^)]*\)|m/w/d|w/m/d|\*in\b|:in\b"
SEED = 7
TEST_SHARE, CALIBRATION_SHARE = 0.2, 0.12


def company_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit, calibration and test parts by a hash of company_key, so every export holds out the same employers and
    two releases are measured on the same companies (a shuffled split drew new ones whenever the data changed)."""
    slot = df.company_key.map(lambda k: int.from_bytes(hashlib.blake2b(k.encode(), digest_size=8).digest(), "big") / 2**64)
    test = slot < TEST_SHARE
    cal = ~test & (slot < TEST_SHARE + CALIBRATION_SHARE)
    return df[~test & ~cal], df[cal], df[test]
