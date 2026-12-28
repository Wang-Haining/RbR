"""All works since 2008 by the matched reviewer authors (public OpenAlex data).

    uv run python -I src/build/oa_works_full.py

Reads out/reviewer_match.csv and writes out/reviewer_works.parquet: titles, abstracts, dates and author ids.
"""

import sys
from pathlib import Path

import duckdb

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import OPENALEX, OUT, TMP  # noqa: E402

P = f"{OPENALEX}/data/parquet/works/*/*.parquet"
con = duckdb.connect()
con.execute(
    f"SET threads TO 32; SET memory_limit='200GB'; SET temp_directory='{TMP}'; SET "
    "preserve_insertion_order=false"
)
con.execute(
    "CREATE TABLE ids AS SELECT DISTINCT 'https://openalex.org/' || author_id AS aid FROM "
    f"read_csv('{OUT}/reviewer_match.csv', all_varchar=true)"
)
print("author ids", con.execute("SELECT count(*) FROM ids").fetchone()[0], flush=True)
con.execute(f"""
CREATE TABLE hits AS
SELECT DISTINCT w.id
FROM (SELECT id, unnest(authorships).author.id AS aid FROM read_parquet('{P}') WHERE publication_year >=
  2008) w
WHERE w.aid IN (SELECT aid FROM ids)
""")
print("works found", con.execute("SELECT count(*) FROM hits").fetchone()[0], flush=True)
con.execute(f"""
COPY (
  SELECT replace(id, 'https://openalex.org/', '') AS work_id, publication_date, publication_year, type,
    title, authors_count,
         list_transform(authorships, lambda x: replace(x.author.id, 'https://openalex.org/', '')) AS author_ids,
         primary_topic.display_name AS topic, primary_topic.subfield.display_name AS subfield,
           abstract_inverted_index
  FROM read_parquet('{P}')
  WHERE publication_year >= 2008 AND id IN (SELECT id FROM hits)
) TO '{OUT}/reviewer_works.parquet' (FORMAT parquet)
""")
r = con.execute(
    "SELECT count(*), count(abstract_inverted_index), min(publication_year), max(publication_year) FROM "
    f"read_parquet('{OUT}/reviewer_works.parquet')"
).fetchone()
with open(f"{OUT}/oa_works_summary.txt", "w") as fh:
    fh.write(f"works {r[0]} with abstract {r[1]} years {r[2]}-{r[3]}\n")
