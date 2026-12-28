"""Byline institutions, topics and acknowledged NIH awards of the papers of linked NIH PIs (at most 20 authors, 2008 on), from the OpenAlex
snapshot (cluster). Only papers already listed in out/pi_works_authors.parquet are read.

    uv run python -I src/supplementary/seats_and_sections/cluster/c1_bylines.py TASK NTASKS   ->  bylines/auth_TASK.parquet (work, author, ROR), bylines/work_TASK.parquet
"""

# ruff: noqa: E401, E741, I001

import glob, os, sys, time
from pathlib import Path
import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from paths import OPENALEX, OUT, TMP

task, ntask = int(sys.argv[1]), int(sys.argv[2])
files = sorted(glob.glob(f"{OPENALEX}/data/parquet/works/*/*.parquet"))
size = {f: os.path.getsize(f) for f in files}
bins = [[0, []] for _ in range(ntask)]
for f in sorted(files, key=lambda f: -size[f]):
    b = min(bins, key=lambda b: b[0])
    b[0] += size[f]
    b[1].append(f)
mine = bins[task][1]
limit = int(os.environ.get("LIMIT", "0"))
if limit:
    mine = sorted(mine, key=lambda f: -size[f])[:limit]
O = OUT / "supplementary" / "seats_and_sections" / "tables" / "bylines"
O.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
con.execute(
    f"SET threads TO 8; SET memory_limit='70GB'; SET temp_directory='{TMP}/bylines_{task}'; SET preserve_insertion_order=false"
)
con.execute(
    f"CREATE TABLE ids AS SELECT DISTINCT 'https://openalex.org/' || work_id AS id FROM read_parquet('{OUT}/pi_works_authors.parquet')"
)
con.execute("CREATE TABLE A(work_id VARCHAR, author_id VARCHAR, ror VARCHAR)")
con.execute(
    "CREATE TABLE K(work_id VARCHAR, publication_date DATE, topic VARCHAR, subfield VARCHAR, nih VARCHAR[])"
)
print(f"files {len(mine)} of {len(files)}, GB {sum(size[f] for f in mine) / 1e9:.1f}", flush=True)
t0 = time.time()
for k, f in enumerate(mine):
    con.execute(f"""CREATE OR REPLACE TEMP TABLE X AS SELECT w.id, w.publication_date, w.primary_topic.id AS topic, w.primary_topic.subfield.id AS subfield,
        list_transform(w.authorships, x -> {{'a': x.author.id, 'r': list_transform(x.institutions, z -> z.ror)}}) AS au,
        list_filter(list_transform(w.awards, x -> regexp_extract(regexp_replace(upper(x.funder_award_id), '[^A-Z0-9]', '', 'g'), '([A-Z]{{2}}[0-9]{{6}})', 1)), x -> x <> '') AS nih
        FROM read_parquet('{f}') w WHERE w.publication_year >= 2008 AND w.id IN (SELECT id FROM ids)""")
    con.execute("""INSERT INTO A SELECT DISTINCT replace(id,'https://openalex.org/',''), replace(u.a,'https://openalex.org/',''), r FROM
        (SELECT id, u, unnest(CASE WHEN len(u.r) = 0 OR u.r IS NULL THEN [NULL] ELSE u.r END) AS r FROM (SELECT id, unnest(au) AS u FROM X))""")
    con.execute(
        "INSERT INTO K SELECT replace(id,'https://openalex.org/',''), publication_date, replace(topic,'https://openalex.org/',''), replace(subfield,'https://openalex.org/',''), nih FROM X"
    )
    if k % 10 == 0:
        print(k, f"{time.time() - t0:.0f}s", con.execute("SELECT count(*) FROM K").fetchone()[0], flush=True)
con.execute(f"COPY A TO '{O}/auth_{task:02d}.parquet' (FORMAT parquet, COMPRESSION zstd)")
con.execute(f"COPY K TO '{O}/work_{task:02d}.parquet' (FORMAT parquet, COMPRESSION zstd)")
print(
    "works",
    con.execute("SELECT count(*), count(DISTINCT work_id) FROM K").fetchone(),
    "authorship rows",
    con.execute("SELECT count(*), avg((ror IS NOT NULL)::INT) FROM A").fetchone(),
    f"{time.time() - t0:.0f}s",
)
