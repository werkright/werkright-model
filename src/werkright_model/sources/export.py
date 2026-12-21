"""Exports every open job with the fields the models train on into data/jobs.parquet.

DATABASE_URL=postgres://... uv run python -m werkright_model.sources.export
The production database is reached through an SSH tunnel, the export never leaves the machine it runs on.
"""

import argparse
import io
import os
from pathlib import Path

import pandas as pd
import psycopg

JOBS = """
copy (
  select j.id, j.source_id, s.kind as source_kind, j.title, j.company, coalesce(j.countries[1], '') as country,
         coalesce(r.data->>'contract' = 'freelance', false) as freelance, r.data->>'contract' as contract, r.data->>'contract_from' as contract_from,
         r.data->>'working_time' as working_time, r.data->>'seniority' as seniority,
         (r.data->>'experience_years')::float8 as experience_years, r.data->'nuts'->>0 as nuts3,
         r.data->>'workplace' as workplace, r.data->>'employment_type' as employment_type,
         (r.data->'pay'->>'yearly')::float8 as pay_yearly, r.data->'pay'->>'currency' as pay_currency, r.data->'pay'->>'period' as pay_period,
         r.data->'pay'->>'inferred' as pay_inferred, r.data->'pay'->>'from' as pay_from,
         (r.data->'pay'->>'min')::float8 as pay_min, (r.data->'pay'->>'max')::float8 as pay_max,
         j.posted_at, j.first_seen, coalesce(r.data->'locations'->>0, '') as location,
         left(r.data->>'description', 3000) as description
  from job j join job_record r on r.job_id = j.id left join source s on s.id = j.source_id
  where j.closed_at is null
) to stdout with csv header
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
        with cur.copy(JOBS) as copy:
            for chunk in copy:
                buf.write(chunk)
    buf.seek(0)
    df = pd.read_csv(buf, keep_default_na=False, na_values=[""], low_memory=False)
    path = args.out / "jobs.parquet"
    df.to_parquet(path, index=False)
    print(path, len(df), "jobs", path.stat().st_size // (1 << 20), "MB")


if __name__ == "__main__":
    main()
