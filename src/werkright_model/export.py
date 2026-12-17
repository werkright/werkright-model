"""Exports open ads with stated pay from the werkright database into data/.

DATABASE_URL=postgres://... uv run python -m werkright_model.export
The production database is reached through an SSH tunnel, the export never leaves the machine it runs on.
"""

import argparse
import os
from pathlib import Path

import psycopg

ADS = """
copy (select id, source_id, title, company, coalesce(countries[1], '') country, freelance,
             data->>'workplace' workplace, data->>'employment_type' employment, pay_yearly
      from job_raw
      where closed_at is null and pay_yearly is not null and pay_currency = 'EUR')
to stdout with csv header
"""

TEXT = """
copy (select id, left(data->>'description', 2000) description, coalesce(data->'locations'->>0, '') location
      from job_raw
      where closed_at is null and pay_yearly is not null and pay_currency = 'EUR' and not freelance)
to stdout with csv header
"""


def dump(conn: psycopg.Connection, query: str, path: Path) -> None:
    with conn.cursor() as cur, path.open("wb") as f:
        with cur.copy(query) as copy:
            for chunk in copy:
                f.write(chunk)
    print(path, path.stat().st_size // 1024, "KB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        dump(conn, ADS, args.out / "ads.csv")
        dump(conn, TEXT, args.out / "text.csv")


if __name__ == "__main__":
    main()
