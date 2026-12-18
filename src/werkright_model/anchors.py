"""Official wage levels per country and NUTS 2 region, from Eurostat's regional accounts, into data/anchors.json.

uv run --no-sync python -m werkright_model.anchors

The level is compensation of employees (nama_10r_2coe, million EUR) over the hours they worked (nama_10r_2emhrw,
thousand hours, employees only), all industries, the latest year a region has both, times its country's share of
gross wages and salaries in compensation (nama_10_a10, D11 over D1). Compensation includes the employer's social
contributions, which differ a lot between countries (France far above Germany), the ads state gross pay. So the
level is the gross pay of an hour of work there, and says how pay in a region compares with the rest even where we
have few ads. Source: Eurostat, CC BY 4.0. Switzerland is not in the regional tables.

Per occupation the levels are the mean gross annual earnings of each ISCO major group per country from the Structure
of Earnings Survey 2022 (earn_ses22_28, enterprises with 10 or more employees, both sexes, all ages, EUR), so the
model knows that a manager in France earns less than one in Germany while a nurse does too, by a different factor.

`fx` holds the ECB euro reference rates (EUR for one unit) of the currencies the model takes outside the euro area,
fixed per release: training turns stated CHF and GBP pay into euros with them, the API turns the estimate back.
"""

import argparse
import json
import re
from pathlib import Path

import requests

API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{}?format=JSON&lang=EN&sinceTimePeriod=2019"
# Eurostat writes Greece as EL. Job countries are ISO codes, job NUTS codes are Eurostat codes and keep EL.
ISO = {"EL": "GR"}


def table(dataset: str, fixed: dict[str, str], query: str = "", extra: str = "") -> dict[tuple, float]:
    """One JSON-stat dataset as {(geo, year): value}, or {(geo, year, extra): value}, for the rows matching `fixed`."""
    d = requests.get(API.format(dataset) + query, timeout=120).json()
    ids, sizes = d["id"], d["size"]
    names = {k: {i: code for code, i in d["dimension"][k]["category"]["index"].items()} for k in ids}
    out = {}
    for key, value in d["value"].items():
        flat, coords = int(key), {}
        for dim, size in zip(reversed(ids), reversed(sizes)):
            coords[dim] = names[dim][flat % size]
            flat //= size
        if all(coords[k] == v for k, v in fixed.items()):
            out[(coords["geo"], coords["time"], coords[extra]) if extra else (coords["geo"], coords["time"])] = value
    return out


def gross_shares() -> dict[str, float]:
    """Gross wages and salaries over compensation of employees per country, latest year."""
    national = table("nama_10_a10", {"unit": "CP_MEUR", "nace_r2": "TOTAL"}, "&unit=CP_MEUR&nace_r2=TOTAL&na_item=D1&na_item=D11", "na_item")
    shares: dict[str, tuple[str, float]] = {}
    for (geo, year, item), value in national.items():
        total = national.get((geo, year, "D1"))
        if item == "D11" and total and (geo not in shares or year > shares[geo][0]):
            shares[geo] = (year, value / total)
    return {geo: share for geo, (_, share) in shares.items()}


def levels() -> dict[str, float]:
    shares = gross_shares()
    pay = table("nama_10r_2coe", {"currency": "MIO_EUR", "nace_r2": "TOTAL"})
    hours = table("nama_10r_2emhrw", {"wstatus": "SAL", "nace_r2": "TOTAL"})
    best: dict[str, tuple[str, float]] = {}
    for (geo, year), value in pay.items():
        worked = hours.get((geo, year))
        share = shares.get(geo[:2])
        if worked and share and len(geo) in (2, 3, 4) and (geo not in best or year > best[geo][0]):
            best[geo] = (year, value * 1e6 / (worked * 1e3) * share)
    return {(ISO.get(geo, geo) if len(geo) == 2 else geo): round(rate, 2) for geo, (_, rate) in sorted(best.items())}


def occupations() -> dict[str, dict[str, float]]:
    """Mean annual earnings per country and ISCO major group (`1` to `9`, `0`, `*` for all), EU27 as `EU`."""
    ses = table("earn_ses22_28", {"sex": "T", "indic_se": "ERN", "age": "TOTAL", "sizeclas": "GE10", "unit": "EUR"}, "", "isco08")
    out: dict[str, dict[str, float]] = {}
    for (geo, _, group), value in ses.items():
        code = "*" if group == "TOTAL" else group[2:] if len(group) == 3 else None
        if code is None or len(geo) not in (2, 9):
            continue
        name = "EU" if geo == "EU27_2020" else ISO.get(geo, geo)
        if len(geo) == 9 and name != "EU":
            continue
        out.setdefault(name, {})[code] = round(value)
    return dict(sorted(out.items()))


FX_CURRENCIES = ["CHF", "GBP"]


def fx() -> dict[str, float]:
    """EUR for one unit of each currency in FX_CURRENCIES, from the ECB's daily reference rates."""
    xml = requests.get("https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml", timeout=60).text
    rates = dict(re.findall(r"currency='([A-Z]{3})' rate='([0-9.]+)'", xml))
    return {c: round(1 / float(rates[c]), 6) for c in FX_CURRENCIES}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()
    rates = levels()
    jobs = occupations()
    path = args.out / "anchors.json"
    path.write_text(
        json.dumps(
            {
                "unit": "EUR gross wages and salaries per employee hour",
                "source": "Eurostat nama_10r_2coe, nama_10r_2emhrw, nama_10_a10, earn_ses22_28 (CC BY 4.0)",
                "levels": rates,
                "occupations": jobs,
                "fx": fx(),
            },
            indent=1,
        )
    )
    print(path, len(rates), "regions and countries,", len(jobs), "countries by occupation")


if __name__ == "__main__":
    main()
