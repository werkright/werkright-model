"""The two numbers every experiment reports, overall and per country."""

import numpy as np
import pandas as pd

COUNTRIES = ("DE", "NL", "AT")


def errors(real: np.ndarray, pred_log: np.ndarray) -> np.ndarray:
    return np.abs(np.exp(pred_log) - real) / real


def report(name: str, test: pd.DataFrame, pred_log: np.ndarray, per_country: bool = False) -> float:
    """Prints median percent error, share within 15 percent and MAE, returns the median error."""
    real = test.pay_yearly.to_numpy()
    err = errors(real, pred_log)
    mae = np.mean(np.abs(np.exp(pred_log) - real))
    print(f"{name:46s} median error {np.median(err) * 100:5.1f}%   within 15% {np.mean(err < 0.15) * 100:5.1f}%   MAE {mae:7.0f} EUR", flush=True)
    if per_country:
        for country in COUNTRIES:
            m = (test.country == country).to_numpy()
            if m.any():
                e = err[m]
                print(f"  {country}: n {m.sum():5d}  median error {np.median(e) * 100:5.1f}%  within 15% {np.mean(e < 0.15) * 100:5.1f}%")
    return float(np.median(err))
