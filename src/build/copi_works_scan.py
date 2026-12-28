"""OpenAlex works that name a co-PI, by two routes, with the affiliations printed on that authorship.

  grant     the work acknowledges the application's own grant (institute code + serial) and has an author with
            the co-PI's surname and first initial;
  coauthor  the work has the contact PI's linked OpenAlex author and another author with the co-PI's surname
            and first initial.

    uv run python -I src/build/copi_works_scan.py TASK NTASKS [known]  ->  out/copi_works[_known]/part_TASK.parquet

The OpenAlex works files are split into NTASKS shards; one call scans shard TASK (0-based).
"""

import glob
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN, OPENALEX, OUT, TMP  # noqa: E402

task, ntask = int(sys.argv[1]), int(sys.argv[2])
files = sorted(glob.glob(f"{OPENALEX}/data/parquet/works/*/*.parquet"))[task::ntask]
con = duckdb.connect()
con.execute(f"SET threads TO 8; SET memory_limit='60GB'; SET temp_directory='{TMP}'")
KNOWN = sys.argv[3:] == ["known"]
T = pd.read_parquet(IN / ("copi_targets_known.parquet" if KNOWN else "copi_targets.parquet"))
con.register("T", T.drop(columns=["contact_aids"]))
TC = (
    T[["tkey", "project_num", "l1", "l2", "fi", "y_due", "contact_aids"]]
    .explode("contact_aids")
    .dropna(subset=["contact_aids"])
    .rename(columns={"contact_aids": "caid"})
)
con.register("TC", TC)
NAME = (
    "string_split(trim(regexp_replace(regexp_replace(lower(strip_accents(coalesce({x}, ''))), '[^a-z ]', ' "
    "', 'g'), ' +', ' ', 'g')), ' ')"
)
out = []
for i, f in enumerate(files):
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE A AS
    SELECT wid, pd, py, a.author.id AS aid, a.author.display_name AS dn, a.institutions AS insts,
      a.raw_affiliation_strings AS ras,
           {NAME.format(x="a.author.display_name")} AS nm
    FROM (SELECT id AS wid, publication_date AS pd, publication_year AS py, unnest(authorships) AS a
          FROM read_parquet('{f}') WHERE publication_year BETWEEN 2004 AND 2026)""")
    con.execute(
        "CREATE OR REPLACE TEMP TABLE A2 AS SELECT *, nm[len(nm)] AS lw, substr(nm[1], 1, 1) AS fi FROM A "
        "WHERE len(nm) >= 2"
    )
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE AW AS
    SELECT DISTINCT wid, regexp_extract(regexp_replace(upper(aw.funder_award_id), '[^A-Z0-9]', '', 'g'),
      '([A-Z]{{2}}[0-9]{{6}})', 1) AS k
    FROM (SELECT id AS wid, unnest(awards) AS aw FROM read_parquet('{f}') WHERE publication_year BETWEEN 2004
      AND 2026 AND len(awards) > 0)""")
    g = con.execute("""
    SELECT T.tkey, T.project_num, 'grant' AS route, A2.wid, A2.pd, A2.aid, A2.dn, A2.insts, A2.ras
    FROM AW JOIN T ON AW.k = T.award_key JOIN A2 ON A2.wid = AW.wid AND A2.fi = T.fi AND (A2.lw = T.l1 OR
      A2.lw = T.l2)""").df()
    c = con.execute("""
    SELECT TC.tkey, TC.project_num, 'coauthor' AS route, cp.wid, cp.pd, cp.aid, cp.dn, cp.insts, cp.ras
    FROM A2 ca JOIN TC ON ca.aid = TC.caid
    JOIN A2 cp ON cp.wid = ca.wid AND cp.aid <> ca.aid AND cp.fi = TC.fi AND (cp.lw = TC.l1 OR cp.lw = TC.l2)
    WHERE ca.py BETWEEN TC.y_due - 3 AND TC.y_due + 1""").df()
    out += [g, c]
    if i % 20 == 0:
        print(f"{i}/{len(files)} {Path(f).parent.name} grant {len(g)} coauthor {len(c)}", flush=True)
OD = OUT / ("copi_works_known" if KNOWN else "copi_works")
OD.mkdir(exist_ok=True)
R = pd.concat(out, ignore_index=True)
R.to_parquet(OD / f"part_{task:02d}.parquet", index=False)
print("done", len(R))
