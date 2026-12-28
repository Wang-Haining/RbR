"""Papers shared by two institutions, by year, and coauthors in common of a contact PI and an institution (cluster).

inst_pairs_year.parquet  cid1, cid2, yr, n        papers with authors at both institutions
core_pairs_year.parquet  key, cid1, cid2, yr, n   the same among papers that acknowledge a project of the study (to be taken out for that project)
feat_shared2.parquet     project_num, cid, s1, s2 coauthors of the contact PI who also wrote with somebody at the institution on papers without the
                         contact PI, in the five calendar years before T's year (s1) and the five years ending three years earlier (s2); papers that
                         acknowledge the application's own project are left out on both sides
"""

# ruff: noqa: E401, E731, E741, I001

import os, sys, time
from pathlib import Path
import duckdb, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from paths import IN, OUT, TMP

O = OUT / "supplementary" / "seats_and_sections" / "tables"
t0 = time.time()
say = lambda *x: print(f"[{time.time() - t0:.0f}s]", *x, flush=True)
a = pd.read_parquet(O / "apps.parquet", columns=["project_num", "core", "due", "pi_id", "cid"])
a["key"] = a["core"].str.extract(r"([A-Z]{2}[0-9]{6})", expand=False)
a["yt"] = a["due"].dt.year
a = a.drop(columns="due").rename(columns={"cid": "own"})
lk = pd.read_csv(IN / "pi_oa.csv", dtype=str)[["pi_id", "oa_id"]].dropna()
lk["pi_id"] = lk["pi_id"].astype(float).astype("int64")
lk = lk[lk["pi_id"].isin(set(a["pi_id"]))].drop_duplicates()
con = duckdb.connect()
con.execute(
    f"SET threads TO {os.environ.get('SLURM_CPUS_PER_TASK', '16')}; SET memory_limit='170GB'; SET temp_directory='{TMP}/pairs'; SET preserve_insertion_order=false"
)
con.register("a_", a)
con.register("lk_", lk)
q = lambda s: con.execute(s).fetchone()
con.execute("CREATE TABLE APP AS SELECT * FROM a_")
con.execute("CREATE TABLE PIA AS SELECT pi_id, oa_id AS author_id FROM lk_")
con.execute(f"CREATE TABLE R AS SELECT * FROM read_parquet('{O}/ror_cid.parquet')")
con.execute(
    f"CREATE TABLE WK AS SELECT work_id, any_value(year(publication_date)) AS yr, any_value(nih) AS nih FROM read_parquet('{O}/bylines/work_*.parquet') GROUP BY work_id"
)
con.execute(
    f"CREATE TABLE AC AS SELECT DISTINCT x.work_id, x.author_id, R.cid FROM read_parquet('{O}/bylines/auth_*.parquet') x LEFT JOIN R ON x.ror = R.ror"
)
con.execute("CREATE TABLE WC AS SELECT DISTINCT work_id, cid FROM AC WHERE cid IS NOT NULL")
con.execute(
    f"COPY (SELECT u.cid AS cid1, v.cid AS cid2, WK.yr, count(*) AS n FROM WC u JOIN WC v ON u.work_id = v.work_id AND u.cid <> v.cid JOIN WK ON WK.work_id = u.work_id GROUP BY 1, 2, 3) TO '{O}/inst_pairs_year.parquet' (FORMAT parquet)"
)
say("pairs and years", q(f"SELECT count(*), sum(n), max(n) FROM read_parquet('{O}/inst_pairs_year.parquet')"))
con.execute("CREATE TABLE KY AS SELECT DISTINCT key FROM APP WHERE key IS NOT NULL")
con.execute(
    "CREATE TABLE WN AS SELECT work_id, yr, k AS key FROM (SELECT work_id, yr, unnest(nih) AS k FROM WK) JOIN KY ON KY.key = k"
)
con.execute(
    f"COPY (SELECT w.key, u.cid AS cid1, v.cid AS cid2, w.yr, count(DISTINCT w.work_id) AS n FROM WN w JOIN WC u USING (work_id) JOIN WC v ON v.work_id = w.work_id AND u.cid <> v.cid JOIN (SELECT DISTINCT key, own FROM APP) p ON p.key = w.key AND p.own = u.cid GROUP BY 1, 2, 3, 4) TO '{O}/core_pairs_year.parquet' (FORMAT parquet)"
)
say("papers of the projects", q(f"SELECT count(*), sum(n) FROM read_parquet('{O}/core_pairs_year.parquet')"))
con.execute("CREATE TABLE PIW AS SELECT DISTINCT pi_id, work_id FROM AC JOIN PIA USING (author_id)")
con.execute(
    "CREATE TABLE CO AS SELECT DISTINCT p.pi_id, p.work_id, WK.yr, AC.author_id FROM PIW p JOIN AC USING (work_id) JOIN WK USING (work_id) WHERE NOT EXISTS (SELECT 1 FROM PIA WHERE PIA.pi_id = p.pi_id AND PIA.author_id = AC.author_id)"
)
con.execute(
    "CREATE TABLE AW AS SELECT DISTINCT a.author_id, a.work_id, WK.yr FROM AC a JOIN WK USING (work_id)"
)
con.execute("CREATE TABLE PK AS SELECT DISTINCT work_id, key FROM WN")
con.execute("CREATE TABLE OUTS(project_num VARCHAR, cid VARCHAR, s1 BIGINT, s2 BIGINT)")
for yt in range(2013, 2026):
    for first, lo, hi in ((True, yt - 5, yt - 1), (False, yt - 8, yt - 4)):
        con.execute(f"""CREATE OR REPLACE TEMP TABLE Q AS SELECT DISTINCT x.project_num, x.pi_id, x.key, c.author_id FROM APP x JOIN CO c ON c.pi_id = x.pi_id AND c.yr BETWEEN {lo} AND {hi}
              LEFT JOIN PK ON PK.work_id = c.work_id AND PK.key = x.key WHERE x.yt = {yt} AND PK.work_id IS NULL""")
        con.execute(f"""INSERT INTO OUTS SELECT project_num, cid, {"count(*), 0" if first else "0, count(*)"} FROM (SELECT DISTINCT Q.project_num, Q.author_id, b.cid FROM Q JOIN AW ON AW.author_id = Q.author_id AND AW.yr BETWEEN {lo} AND {hi}
              ANTI JOIN PIW ON PIW.pi_id = Q.pi_id AND PIW.work_id = AW.work_id LEFT JOIN PK ON PK.work_id = AW.work_id AND PK.key = Q.key JOIN AC b ON b.work_id = AW.work_id AND b.author_id <> Q.author_id AND b.cid IS NOT NULL WHERE PK.work_id IS NULL) GROUP BY 1, 2""")
    say("coauthors in common", yt, q("SELECT count(*) FROM OUTS")[0])
con.execute(
    f"COPY (SELECT project_num, cid, sum(s1) AS s1, sum(s2) AS s2 FROM OUTS GROUP BY 1, 2) TO '{O}/feat_shared2.parquet' (FORMAT parquet)"
)
say("done", q(f"SELECT count(*), count(DISTINCT project_num) FROM read_parquet('{O}/feat_shared2.parquet')"))
