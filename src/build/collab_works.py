"""Author lists of papers by linked NIH PIs (public OpenAlex snapshot): articles and preprints since 2008 with
at most 20 authors.

    uv run python -I src/build/collab_works.py
"""

import sys
from pathlib import Path

import duckdb

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN, OPENALEX, OUT, TMP  # noqa: E402

P = f"{OPENALEX}/data/parquet/works/*/*.parquet"
con = duckdb.connect()
con.execute(
    f"SET threads TO 32; SET memory_limit='200GB'; SET temp_directory='{TMP}'; SET "
    "preserve_insertion_order=false"
)
con.execute(
    "CREATE TABLE ids AS SELECT DISTINCT 'https://openalex.org/' || oa_id AS aid FROM "
    f"read_csv('{IN}/pi_oa.csv', all_varchar=true)"
)
print("author ids", con.execute("SELECT count(*) FROM ids").fetchone()[0], flush=True)
con.execute(f"""
CREATE TABLE hits AS
SELECT DISTINCT w.id
FROM (SELECT id, unnest(authorships).author.id AS aid FROM read_parquet('{P}')
      WHERE publication_year >= 2008 AND type IN ('article', 'preprint') AND authors_count BETWEEN 2 AND 20) w
WHERE w.aid IN (SELECT aid FROM ids)
""")
print("works found", con.execute("SELECT count(*) FROM hits").fetchone()[0], flush=True)
con.execute(f"""
COPY (
  SELECT replace(id, 'https://openalex.org/', '') AS work_id, publication_date, authors_count,
         list_transform(authorships, lambda x: replace(x.author.id, 'https://openalex.org/', '')) AS author_ids
  FROM read_parquet('{P}')
  WHERE publication_year >= 2008 AND type IN ('article', 'preprint') AND authors_count BETWEEN 2 AND 20 AND
    id IN (SELECT id FROM hits)
) TO '{OUT}/pi_works_authors.parquet' (FORMAT parquet)
""")
print(
    con.execute(
        "SELECT count(*), min(publication_date), max(publication_date) FROM "
        f"read_parquet('{OUT}/pi_works_authors.parquet')"
    ).fetchone(),
    flush=True,
)
