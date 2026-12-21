"""How a live release does on jobs that state their pay, per country, from the estimates the API stored.

DATABASE_URL=postgres://... uv run --no-sync python -m werkright_model.release.monitor [--model 202612180443] [--since 2026-12-18T04:43]

The API estimates every open employee job, also the ones that state pay, so their stated yearly pay checks the
estimate. Jobs first seen after the release was trained were never in its training data, those are the honest
numbers. Older ones are shown too, they mostly measure how well the model fits what it learned from.
"""

import argparse
import os
from datetime import datetime

import numpy as np
import pandas as pd
import psycopg

QUERY = """
select coalesce(j.countries[1], '') as country, j.first_seen, j.pay_yearly,
       (m.pay_estimate->>'low')::float8 as low, (m.pay_estimate->>'mid')::float8 as mid, (m.pay_estimate->>'high')::float8 as high
from job j join job_model m on m.job_id = j.id
where j.closed_at is null and j.pay_yearly is not null
  and m.version = %s and m.pay_estimate->>'period' = 'year' and j.pay_currency = j.estimate_currency
"""
MIN_ADS = 30


def summary(part: pd.DataFrame) -> str:
    err = np.abs(part["mid"] - part.pay_yearly) / part.pay_yearly
    inside = part.pay_yearly.between(part["low"], part["high"])
    return f"n {len(part):6d}  median error {np.median(err) * 100:5.1f}%  within 15% {np.mean(err < 0.15) * 100:5.1f}%  80% range covers {inside.mean() * 100:5.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="202612180443")
    ap.add_argument("--since", help="first seen from this local time on counts as unseen, default the release version")
    args = ap.parse_args()
    since = datetime.strptime(args.since or args.model, "%Y-%m-%dT%H:%M" if args.since else "%Y%m%d%H%M").astimezone()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
        cur.execute(QUERY, (args.model,))
        df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    if df.empty:
        raise SystemExit(f"no stored estimates of release {args.model} on jobs with stated pay in the same currency")
    unseen = df.first_seen >= since
    for name, part in [(f"first seen since {since:%Y-%m-%d %H:%M}", df[unseen]), ("seen before, mostly trained on", df[~unseen])]:
        print(f"{name}\n  all          {summary(part)}" if len(part) else f"{name}\n  none yet")
        for country, rows in part.groupby("country"):
            if len(rows) >= MIN_ADS:
                print(f"  {country or '--':12s} {summary(rows)}")


if __name__ == "__main__":
    main()
