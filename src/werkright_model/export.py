"""Exports every open job with the fields the models train on into data/jobs.parquet.

DATABASE_URL=postgres://... uv run python -m werkright_model.export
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
         j.freelance, j.data->>'contract' as contract, j.data->>'contract_from' as contract_from,
         j.data->>'working_time' as working_time, j.data->>'seniority' as seniority,
         (j.data->>'experience_years')::float8 as experience_years, j.data->'nuts'->>0 as nuts3,
         j.data->>'workplace' as workplace, j.data->>'employment_type' as employment_type,
         j.pay_yearly, j.pay_currency, j.data->'pay'->>'period' as pay_period, j.data->'pay'->>'inferred' as pay_inferred, j.data->'pay'->>'from' as pay_from,
         j.posted_at, j.first_seen, coalesce(j.data->'locations'->>0, '') as location,
         left(j.data->>'description', 3000) as description
  from job_raw j left join source s on s.id = j.source_id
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
