"""Downloads ESCO's occupations with their ISCO-08 unit group and every label in every language into
data/esco.parquet, from the official ESCO API.

uv run python -m werkright_model.sources.esco
ESCO is published by the European Commission under CC BY 4.0 (Commission Decision 2011/833/EU), attribution
"ESCO, European Commission" wherever its labels are shown.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

API = "https://ec.europa.eu/esco/api"
VERSION = "v1.2.1"


def uris(session: requests.Session) -> list[str]:
    # `offset` counts pages, not entries.
    out, offset = [], 0
    while True:
        r = session.get(f"{API}/search", params={"type": "occupation", "language": "en", "limit": 100, "offset": offset, "selectedVersion": VERSION}, timeout=60)
        r.raise_for_status()
        page = r.json()["_embedded"]["results"]
        if not page:
            return out
        out += [p["uri"] for p in page]
        offset += 1


def occupation(session: requests.Session, uri: str) -> dict:
    for attempt in range(5):
        try:
            r = session.get(f"{API}/resource/occupation", params={"uri": uri, "selectedVersion": VERSION}, timeout=60)
            r.raise_for_status()
            d = r.json()
            labels = {lang: [text] for lang, text in (d.get("preferredLabel") or {}).items()}
            for lang, alts in (d.get("alternativeLabel") or {}).items():
                labels.setdefault(lang, []).extend(alts)
            code = d.get("code") or ""
            return {"uri": uri, "code": code, "isco": code.split(".")[0], "labels": labels}
        except requests.RequestException:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"ESCO API failed for {uri}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()
    session = requests.Session()
    all_uris = uris(session)
    print(len(all_uris), "occupations in ESCO", VERSION)
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda u: occupation(session, u), all_uris))
    long = [{"uri": r["uri"], "code": r["code"], "isco": r["isco"], "lang": lang, "label": label} for r in rows for lang, labels in r["labels"].items() for label in labels]
    df = pd.DataFrame(long).drop_duplicates()
    path = args.out / "esco.parquet"
    df.to_parquet(path, index=False)
    print(path, df.uri.nunique(), "occupations", len(df), "labels", df.lang.nunique(), "languages")


if __name__ == "__main__":
    main()
