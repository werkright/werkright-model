"""Official wage levels per country and NUTS 2 region, from Eurostat's regional accounts, into data/anchors.json.

uv run --no-sync python -m werkright_model.sources.anchors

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
fixed per release: training turns stated CHF, GBP and USD pay into euros with them, the API turns the estimate back.

The UK left Eurostat's tables with Brexit, so its levels come from the ONS Annual Survey of Hours and Earnings
(ASHE, Open Government Licence v3.0) in GBP, turned into euros at the same `fx` rate. Region levels are the mean
gross hourly pay of all employee jobs by place of work (NOMIS NM_99_1) in the year most Eurostat regions have, for
the country and each ITL 1 region directly and for each ITL 2 region as the jobs weighted mean of its local
authorities. ASHE counts paid hours and leaves out bonuses paid outside April, so it sits well below the national
accounts level the EU countries get. All UK levels are therefore scaled by one factor that makes the country level the
UK's wages and salaries (D.11, ONS ROYJ) over employee hours (LFS total actual weekly hours YBUS times 52 times the
employee share MGRN over MGRZ, which assumes employees work the average hours of all workers). Occupation levels are
the mean gross annual pay of full time employee jobs per SOC 2020 unit group (ASHE Table 14.7a) in the Structure of
Earnings Survey's year, shared out to ISCO major groups in proportion to how the ONS coding index codes each unit
group's job titles to ISCO-08, because the ONS publishes no unit group mapping for SOC 2020.
"""

import argparse
import csv
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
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


ASHE_LEVEL_YEAR = "2023"
ASHE_OCCUPATION_YEAR = "2022"
NOMIS = (
    "https://www.nomisweb.co.uk/api/v01/dataset/NM_99_1.data.csv?geography={}&date={}"
    "&sex=7&item=1,4&pay=5&measures=20100&select=geography_code,item_name,obs_value"
)
ONS = "https://www.ons.gov.uk/file?uri="
ONS_SERIES = "https://www.ons.gov.uk/{}/timeseries/{}/data"
NATIONAL_ACCOUNTS = "economy/grossdomesticproductgdp"
LABOUR_FORCE = "employmentandlabourmarket/peopleinwork/employmentandemployeetypes"
ASHE_TABLE14 = ONS + "/employmentandlabourmarket/peopleinwork/earningsandworkinghours/datasets/occupation4digitsoc2010ashetable14/{0}revised/ashetable14{0}revised.zip"
SOC_INDEX = ONS + "/methodology/classificationsandstandards/standardoccupationalclassificationsoc/soc2020/soc2020volume2codingrulesandconventions/soc2020volume2thecodingindexexcel20260827v4.xlsx"
# Local Authority District (April 2025) to LAU1 to ITL3 to ITL2 to ITL1 (January 2025), the ITL version job codes use.
ITL_LOOKUP = "https://open-geography-portalx-ons.hub.arcgis.com/api/download/v1/items/6b9e75300d464335a4164b3da52f5ba1/csv?layers=0"
# NOMIS keys regions by GSS code, ITL 1 has its own letters.
ITL1 = {
    "E12000001": "TLC", "E12000002": "TLD", "E12000003": "TLE", "E12000004": "TLF", "E12000005": "TLG", "E12000006": "TLH",
    "E12000007": "TLI", "E12000008": "TLJ", "E12000009": "TLK", "W92000004": "TLL", "S92000003": "TLM", "N92000002": "TLN",
}


def nomis(geography: str) -> dict[str, tuple[float, float]]:
    """ASHE mean gross hourly pay of all employee jobs by place of work as {gss code: (jobs, GBP)}, suppressed cells left out."""
    rows = csv.DictReader(io.StringIO(requests.get(NOMIS.format(geography, ASHE_LEVEL_YEAR), timeout=120).text))
    cells: dict[str, dict[str, float]] = defaultdict(dict)
    for r in rows:
        if r["OBS_VALUE"]:
            cells[r["GEOGRAPHY_CODE"]][r["ITEM_NAME"]] = float(r["OBS_VALUE"])
    return {code: (c["Number of jobs"], c["Mean"]) for code, c in cells.items() if "Number of jobs" in c and "Mean" in c}


def ons_series(topic: str, cdid: str) -> float:
    """The ASHE_LEVEL_YEAR value of an ONS time series."""
    years = requests.get(ONS_SERIES.format(topic, cdid), timeout=60).json()["years"]
    return float(next(y["value"] for y in years if y["year"] == ASHE_LEVEL_YEAR))


def uk_national() -> float:
    """GBP wages and salaries per employee hour in the UK, the concept of the Eurostat levels."""
    hours = ons_series(LABOUR_FORCE, "ybus") * 1e6 * 52 * ons_series(LABOUR_FORCE, "mgrn") / ons_series(LABOUR_FORCE, "mgrz")
    return ons_series(NATIONAL_ACCOUNTS, "royj") * 1e6 / hours


def uk_levels(gbp: float) -> dict[str, float]:
    """Hourly levels in EUR for the UK as `GB`, its ITL 1 regions and its ITL 2 regions."""
    out = {"GB": nomis("2092957697")["K02000001"][1]}
    out |= {ITL1[code]: mean for code, (_, mean) in nomis("TYPE480").items() if code in ITL1}
    itl2: dict[str, set[str]] = defaultdict(set)
    for r in csv.DictReader(io.StringIO(requests.get(ITL_LOOKUP, timeout=120).content.decode("utf-8-sig"))):
        # NOMIS still has Barnsley and Sheffield under their LAU1 codes, which the 2025 districts renumbered.
        itl2[r["LAD25CD"]].add(r["ITL225CD"])
        itl2[r["LAU125CD"]].add(r["ITL225CD"])
    pay: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for code, (jobs, mean) in nomis("TYPE424").items():
        for region in itl2.get(code, ()):
            pay[region][0] += jobs / len(itl2[code])
            pay[region][1] += jobs / len(itl2[code]) * mean
    out |= {region: total / jobs for region, (jobs, total) in pay.items()}
    scale = uk_national() / out["GB"]
    return {geo: round(mean * scale * gbp, 2) for geo, mean in sorted(out.items())}


def soc_isco() -> dict[str, dict[str, float]]:
    """Share of each ISCO major group among the coding index titles of each SOC 2020 unit group."""
    index = pd.read_excel(io.BytesIO(requests.get(SOC_INDEX, timeout=120).content), sheet_name="SOC2020 coding index", engine="calamine", usecols=["SOC_2020", "ISCO-08 code based on SOC2020"], dtype=str)
    # Vague titles that need more detail to code carry }}}} instead of a code.
    index = index[index.SOC_2020.str.fullmatch(r"\d{4}", na=False) & index["ISCO-08 code based on SOC2020"].str.fullmatch(r"\d{4}", na=False)]
    counts = index.groupby(["SOC_2020", index["ISCO-08 code based on SOC2020"].str[0]]).size()
    return {soc: (group / group.sum()).droplevel(0).to_dict() for soc, group in counts.groupby(level=0)}


def uk_occupations(gbp: float) -> dict[str, float]:
    """Mean annual pay of full time employee jobs in EUR per ISCO major group (`1` to `9`, `0`, `*` for all)."""
    z = zipfile.ZipFile(io.BytesIO(requests.get(ASHE_TABLE14.format(ASHE_OCCUPATION_YEAR), timeout=120).content))
    name = next(n for n in z.namelist() if "14.7a" in n)
    t = pd.read_excel(io.BytesIO(z.read(name)), sheet_name="Full-Time", header=None, engine="calamine", skiprows=5, usecols=[0, 1, 2, 5])
    t.columns = ["title", "code", "jobs", "mean"]
    t["code"] = t.code.astype(str).str.strip("' ").str.replace(r"\.0$", "", regex=True)
    t[["jobs", "mean"]] = t[["jobs", "mean"]].apply(pd.to_numeric, errors="coerce")
    out = {"*": t.loc[t.title.astype(str).str.strip() == "All employees", "mean"].iloc[0]}
    shares = soc_isco()
    jobs: dict[str, float] = defaultdict(float)
    pay: dict[str, float] = defaultdict(float)
    for code, n, mean in t.loc[t.code.str.len() == 4, ["code", "jobs", "mean"]].dropna().itertuples(index=False):
        for group, share in shares.get(code, {}).items():
            jobs[group] += n * share
            pay[group] += n * share * mean
    out |= {group: pay[group] / jobs[group] for group in jobs}
    return {group: round(mean * gbp) for group, mean in sorted(out.items())}


FX_CURRENCIES = ["CHF", "GBP", "USD"]


def fx() -> dict[str, float]:
    """EUR for one unit of each currency in FX_CURRENCIES, from the ECB's daily reference rates."""
    xml = requests.get("https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml", timeout=60).text
    rates = dict(re.findall(r"currency='([A-Z]{3})' rate='([0-9.]+)'", xml))
    return {c: round(1 / float(rates[c]), 6) for c in FX_CURRENCIES}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()
    rates = fx()
    regions = levels() | uk_levels(rates["GBP"])
    jobs = occupations() | {"GB": uk_occupations(rates["GBP"])}
    path = args.out / "anchors.json"
    path.write_text(
        json.dumps(
            {
                "unit": "EUR gross wages and salaries per employee hour",
                "source": "Eurostat nama_10r_2coe, nama_10r_2emhrw, nama_10_a10, earn_ses22_28 (CC BY 4.0), "
                f"ONS ASHE {ASHE_LEVEL_YEAR} NM_99_1 and {ASHE_OCCUPATION_YEAR} Table 14.7a, SOC 2020 coding index (Open Government Licence v3.0)",
                "levels": regions,
                "occupations": dict(sorted(jobs.items())),
                "fx": rates,
            },
            indent=1,
        )
    )
    print(path, len(regions), "regions and countries,", len(jobs), "countries by occupation")


if __name__ == "__main__":
    main()
