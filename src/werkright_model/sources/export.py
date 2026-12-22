"""Exports the ads with stated pay, open and closed, with the fields the models train on into data/jobs.parquet.

DATABASE_URL=postgres://... uv run python -m werkright_model.sources.export
The production database is reached through an SSH tunnel, the export never leaves the machine it runs on. It reads
SLICE job ids at a time with a pause, the records of all jobs at once would keep the disk busy for the website. Copies
of another ad (`dup_of`) are left out. A freelance project's rate is often only in its text, there the rate the live
release read counts too.
"""

import argparse
import io
import os
import time
from pathlib import Path

import pandas as pd
import psycopg

SLICE, PAUSE = 10_000, 3
JOBS = """
copy (
  select j.id, j.source_id, s.kind as source_kind, j.title, j.company, coalesce(j.countries[1], '') as country,
         coalesce(j.contract = 'freelance', false) as freelance, r.data->>'contract' as contract, r.data->>'contract_from' as contract_from,
         r.data->>'working_time' as working_time, r.data->>'seniority' as seniority,
         (r.data->>'experience_years')::float8 as experience_years, r.data->'nuts'->>0 as nuts3,
         r.data->>'workplace' as workplace, r.data->>'employment_type' as employment_type,
         (p.pay->>'yearly')::float8 as pay_yearly, p.pay->>'currency' as pay_currency, p.pay->>'period' as pay_period,
         p.pay->>'inferred' as pay_inferred, p.pay->>'from' as pay_from,
         (p.pay->>'min')::float8 as pay_min, (p.pay->>'max')::float8 as pay_max,
         j.posted_at, j.first_seen, j.closed_at, coalesce(r.data->'locations'->>0, '') as location,
         left(r.data->>'description', 3000) as description
  from job j join job_record r on r.job_id = j.id left join source s on s.id = j.source_id left join job_model m on m.job_id = j.id
  cross join lateral (select case when j.contract = 'freelance' then coalesce(nullif(r.data->'pay', 'null'), m.pay) else r.data->'pay' end as pay) p
  where j.id >= %s and j.id < %s and j.pay_yearly is not null and j.dup_of is null
) to stdout with csv header
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    parts = []
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn, conn.cursor() as cur:
        last = cur.execute("select max(id) from job").fetchone()[0]
        for first in range(0, last + 1, SLICE):
            buf = io.BytesIO()
            with cur.copy(JOBS, (first, first + SLICE)) as copy:
                for chunk in copy:
                    buf.write(chunk)
            buf.seek(0)
            parts.append(pd.read_csv(buf, keep_default_na=False, na_values=[""], low_memory=False))
            time.sleep(PAUSE)
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    path = args.out / "jobs.parquet"
    df.to_parquet(path, index=False)
    print(path, len(df), "jobs", path.stat().st_size // (1 << 20), "MB")


if __name__ == "__main__":
    main()
