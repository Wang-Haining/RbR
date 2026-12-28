"""Candidate OpenAlex authors for reviewers (same surname, compatible first name), and author rows for linked
PIs.

    uv run python -I src/build/oa_authors_full.py
"""

import sys
from pathlib import Path

import duckdb

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN, OPENALEX, OUT, TMP  # noqa: E402

P = f"{OPENALEX}/data/parquet/authors/*/*.parquet"
con = duckdb.connect()
con.execute(
    f"SET threads TO 24; SET memory_limit='120GB'; SET temp_directory='{TMP}'; SET "
    "preserve_insertion_order=false"
)
con.execute(
    "CREATE TABLE rv AS SELECT person, last_norm, last_word, first_norm, first_initial FROM "
    f"read_csv('{IN}/reviewers.csv', all_varchar=true)"
)
con.execute(f"CREATE TABLE pi AS SELECT DISTINCT oa_id FROM read_csv('{IN}/pi_oa.csv', all_varchar=true)")
con.execute(f"""
CREATE TABLE au AS
SELECT id, display_name, orcid, works_count, cited_by_count, affiliations,
       trim(regexp_replace(regexp_replace(lower(strip_accents(display_name)), '[^a-z'' -]', ' ', 'g'), ' +',
         ' ', 'g')) AS dn
FROM read_parquet('{P}')
WHERE works_count >= 3
  AND (regexp_extract(trim(regexp_replace(lower(strip_accents(display_name)), '[^a-z'' -]', ' ', 'g')),
    '([^ ]+)$', 1) IN (SELECT last_word FROM rv)
       OR replace(id, 'https://openalex.org/', '') IN (SELECT oa_id FROM pi))
""")
con.execute(f"""
COPY (
  SELECT person, author_id, any_value(display_name) AS display_name, any_value(orcid) AS orcid,
    any_value(works_count) AS works_count,
         list(inst_name) AS insts, list(y_min) AS y0s, list(y_max) AS y1s
  FROM (
    SELECT rv.person, replace(au.id, 'https://openalex.org/', '') AS author_id, au.display_name, au.orcid,
      au.works_count,
           a.institution.display_name AS inst_name, list_min(a.years) AS y_min, list_max(a.years) AS y_max
    FROM rv JOIN au ON (au.dn = rv.last_norm OR au.dn LIKE '% ' || rv.last_norm) AND substr(au.dn, 1, 1) =
      rv.first_initial
         AND (split_part(au.dn, ' ', 1) = rv.first_norm OR length(split_part(au.dn, ' ', 1)) = 1)
    LEFT JOIN LATERAL (SELECT unnest(au.affiliations) AS a) t ON true
  ) GROUP BY person, author_id
) TO '{OUT}/reviewer_candidates.parquet' (FORMAT parquet)
""")
con.execute(f"""
COPY (
  SELECT replace(au.id, 'https://openalex.org/', '') AS author_id, au.display_name, au.works_count,
         a.institution.display_name AS inst_name, a.institution.ror AS inst_ror, a.institution.type AS
           inst_type, a.years AS years
  FROM au LEFT JOIN LATERAL (SELECT unnest(au.affiliations) AS a) t ON true
  WHERE replace(au.id, 'https://openalex.org/', '') IN (SELECT oa_id FROM pi)
) TO '{OUT}/pi_authors.parquet' (FORMAT parquet)
""")
r = con.execute(
    "SELECT count(*), count(DISTINCT person), count(DISTINCT author_id) FROM "
    f"read_parquet('{OUT}/reviewer_candidates.parquet')"
).fetchone()
p = con.execute(
    f"SELECT count(*), count(DISTINCT author_id) FROM read_parquet('{OUT}/pi_authors.parquet')"
).fetchone()
with open(f"{OUT}/oa_authors_summary.txt", "w") as fh:
    fh.write(
        f"candidate rows {r[0]} reviewers with candidates {r[1]} candidate authors {r[2]}\npi rows {p[0]} pi "
        f"authors {p[1]}\n"
    )
