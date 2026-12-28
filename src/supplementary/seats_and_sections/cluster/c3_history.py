"""Collaboration history of contact PIs and institutions before each due date, from bylines at the time of publication (cluster).

Windows by exact publication date for the contact PI's own papers: W1 = [T-5y, T), W2 = [T-8y, T-3y); for the two-step and the
institution-pair measures whole calendar years: W1 = the five years before T's year, W2 = three years earlier.
Papers: articles and preprints of linked NIH PIs with 2 to 20 authors, 2008 on; papers that acknowledge the application's own project are left out.

ror_cid.parquet       institutions of the study with a ROR id
feat_contact.parquet  project_num, cid: papers, coauthors, last paper in W1 and W2, any paper before T
inst_papers.parquet   cid, y: papers of every institution by calendar year
pi_first.parquet      pi_id, cid: date of every joint paper (one row per paper)
feat_shared.parquet, feat_pair.parquet, inst_topic.parquet and pi_topic.parquet are not read by the scripts of this folder.
"""

# ruff: noqa: E401, E402, E731, E741, I001

import json, os, sys, time
from collections import defaultdict
from pathlib import Path
import duckdb, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from paths import IN, OUT, TMP

O = OUT / "supplementary" / "seats_and_sections" / "tables"
t0 = time.time()
say = lambda *x: print(f"[{time.time() - t0:.0f}s]", *x, flush=True)
CANON = json.loads((IN / "canon.json").read_text())
ROR = {}
for f in sorted(IN.glob("ror_cache*.json")):
    ROR.update(json.loads(f.read_text()))
import re


def ror_of(k):
    v = ROR.get(k, {})
    return v.get("id", "") if v.get("chosen") and v.get("rule") == "ror" else ""


r2c, names = defaultdict(set), defaultdict(list)
for k, c in CANON.items():
    if ror_of(k[2:]):
        r2c[ror_of(k[2:])].add(c)
    names[c].append(k)
R2C = {r: next(iter(c)) for r, c in r2c.items() if len(c) == 1}
rname = {v["id"]: v.get("name", "") for v in ROR.values() if v.get("id")}
squash = lambda s: re.sub(r"[^A-Z0-9 ]", "", s.upper()).replace(" THE ", " ").strip()
for r, cs in r2c.items():
    if len(cs) > 1:
        ex = [c for c in cs if any(squash(k[2:].split(",")[0]) == squash(rname.get(r, "")) for k in names[c])]
        if len(ex) == 1:
            R2C[r] = ex[0]
m = pd.DataFrame({"ror": list(R2C), "cid": list(R2C.values())})
m.to_parquet(O / "ror_cid.parquet", index=False)
a = pd.read_parquet(O / "apps.parquet", columns=["project_num", "core", "due", "pi_id", "cid"])
a["key"] = a["core"].str.extract(r"([A-Z]{2}[0-9]{6})", expand=False)
a["Y"] = a["due"].dt.year
a["due"] = a["due"].dt.date
lk = pd.read_csv(IN / "pi_oa.csv", dtype=str)[["pi_id", "oa_id"]].dropna()
lk["pi_id"] = lk["pi_id"].astype(float).astype("int64")
lk = lk[lk["pi_id"].isin(set(a["pi_id"]))].drop_duplicates()
con = duckdb.connect()
con.execute(
    f"SET threads TO {os.environ.get('SLURM_CPUS_PER_TASK', '16')}; SET memory_limit='170GB'; SET temp_directory='{TMP}/history'; SET preserve_insertion_order=false"
)
con.register("m_", m)
con.register("a_", a)
con.register("lk_", lk)
con.execute("CREATE TABLE R AS SELECT * FROM m_")
con.execute("CREATE TABLE APP AS SELECT * FROM a_")
con.execute("CREATE TABLE PIA AS SELECT pi_id, oa_id AS author_id FROM lk_")
con.execute(
    f"CREATE TABLE WK AS SELECT work_id, any_value(publication_date) AS d, any_value(topic) AS topic, any_value(nih) AS nih FROM read_parquet('{O}/bylines/work_*.parquet') GROUP BY work_id"
)
con.execute(
    f"CREATE TABLE AC AS SELECT DISTINCT x.work_id, x.author_id, R.cid FROM read_parquet('{O}/bylines/auth_*.parquet') x LEFT JOIN R ON x.ror = R.ror"
)
q = lambda s: con.execute(s).fetchone()
say(
    "papers",
    q("SELECT count(*), min(d), max(d) FROM WK"),
    "| authorships",
    q("SELECT count(*) FROM (SELECT DISTINCT work_id, author_id FROM AC)")[0],
    "| at a study institution",
    q("SELECT avg((k > 0)::INT) FROM (SELECT count(cid) AS k FROM AC GROUP BY work_id, author_id)")[0],
    "| institutions with a ROR id",
    q("SELECT count(DISTINCT cid) FROM R")[0],
)
con.execute("CREATE TABLE PIW AS SELECT DISTINCT pi_id, work_id FROM AC JOIN PIA USING (author_id)")
say(
    "contact PIs",
    a["pi_id"].nunique(),
    "linked",
    lk["pi_id"].nunique(),
    "with papers",
    q("SELECT count(DISTINCT pi_id) FROM PIW")[0],
    "| applications of linked PIs",
    a["pi_id"].isin(set(lk["pi_id"])).mean(),
)
con.execute("""CREATE TABLE CO AS SELECT p.pi_id, p.work_id, WK.d, WK.nih, AC.author_id, AC.cid FROM PIW p JOIN AC USING (work_id) JOIN WK USING (work_id)
  WHERE NOT EXISTS (SELECT 1 FROM PIA WHERE PIA.pi_id = p.pi_id AND PIA.author_id = AC.author_id)""")
con.execute(f"""COPY (SELECT a.project_num, c.cid,
   count(DISTINCT work_id) FILTER (d >= a.due - INTERVAL 5 YEAR) AS papers1, count(DISTINCT author_id) FILTER (d >= a.due - INTERVAL 5 YEAR) AS authors1,
   count(DISTINCT work_id) FILTER (d >= a.due - INTERVAL 8 YEAR AND d < a.due - INTERVAL 3 YEAR) AS papers2, count(DISTINCT author_id) FILTER (d >= a.due - INTERVAL 8 YEAR AND d < a.due - INTERVAL 3 YEAR) AS authors2,
   max(d) AS last_paper, min(d) AS first_paper, count(DISTINCT work_id) AS papers_ever
   FROM APP a JOIN CO c ON c.pi_id = a.pi_id AND c.d < a.due AND c.cid IS NOT NULL AND NOT coalesce(list_contains(c.nih, a.key), false) GROUP BY 1, 2) TO '{O}/feat_contact.parquet' (FORMAT parquet)""")
say(
    "contact PI and institution",
    q(
        f"SELECT count(*), count(DISTINCT project_num), sum((papers1 > 0)::INT), sum((papers2 > 0)::INT) FROM read_parquet('{O}/feat_contact.parquet')"
    ),
)
con.execute(
    f"COPY (SELECT DISTINCT pi_id, cid, d, work_id FROM CO WHERE cid IS NOT NULL) TO '{O}/pi_first.parquet' (FORMAT parquet)"
)
# institution pairs, whole years
con.execute(
    "CREATE TABLE WC AS SELECT DISTINCT work_id, cid, year(d) AS y FROM AC JOIN WK USING (work_id) WHERE cid IS NOT NULL"
)
con.execute("CREATE TABLE NI AS SELECT cid, y, count(*) AS n FROM WC GROUP BY 1, 2")
con.execute(
    "CREATE TABLE NP AS SELECT a.cid AS cid1, b.cid AS cid2, a.y, count(*) AS n FROM WC a JOIN WC b ON a.work_id = b.work_id AND a.cid <> b.cid GROUP BY 1, 2, 3"
)
con.execute("CREATE TABLE YS AS SELECT unnest(range(2013, 2026)) AS Y")
con.execute(f"""COPY (WITH p AS (SELECT Y, cid1, cid2, sum(n) FILTER (y BETWEEN Y-5 AND Y-1) AS j1, sum(n) FILTER (y BETWEEN Y-8 AND Y-4) AS j2 FROM (SELECT YS.Y, NP.cid1, NP.cid2, NP.y AS yy, NP.n FROM YS JOIN NP ON NP.y BETWEEN YS.Y-8 AND YS.Y-1) s(Y, cid1, cid2, y, n) GROUP BY 1, 2, 3),
   i AS (SELECT Y, cid, sum(n) FILTER (y BETWEEN Y-5 AND Y-1) AS n1, sum(n) FILTER (y BETWEEN Y-8 AND Y-4) AS n2 FROM (SELECT YS.Y, NI.cid, NI.y, NI.n FROM YS JOIN NI ON NI.y BETWEEN YS.Y-8 AND YS.Y-1) s(Y, cid, y, n) GROUP BY 1, 2)
   SELECT p.Y, p.cid1, p.cid2, coalesce(j1,0) AS j1, coalesce(j2,0) AS j2, a.n1 AS a1, b.n1 AS b1, a.n2 AS a2, b.n2 AS b2 FROM p JOIN i a ON a.Y = p.Y AND a.cid = p.cid1 JOIN i b ON b.Y = p.Y AND b.cid = p.cid2) TO '{O}/feat_pair.parquet' (FORMAT parquet)""")
say("institution pairs", q(f"SELECT count(*) FROM read_parquet('{O}/feat_pair.parquet')"))
con.execute(
    f"COPY (SELECT cid, y, count(*) AS n FROM WC GROUP BY 1, 2) TO '{O}/inst_papers.parquet' (FORMAT parquet)"
)
con.execute(
    f"COPY (SELECT cid, y, topic, count(*) AS n FROM WC JOIN WK USING (work_id) WHERE topic IS NOT NULL GROUP BY 1, 2, 3) TO '{O}/inst_topic.parquet' (FORMAT parquet)"
)
con.execute(
    f"COPY (SELECT pi_id, year(d) AS y, topic, count(*) AS n FROM PIW JOIN WK USING (work_id) WHERE topic IS NOT NULL GROUP BY 1, 2, 3) TO '{O}/pi_topic.parquet' (FORMAT parquet)"
)
say("topics written")
# coauthors in common
con.execute(
    "CREATE TABLE AW AS SELECT DISTINCT a.author_id, a.work_id, year(WK.d) AS y FROM AC a JOIN WK USING (work_id)"
)
con.execute("CREATE TABLE OUTS(pi_id BIGINT, Y INTEGER, cid VARCHAR, s1 BIGINT, s2 BIGINT)")
con.execute("CREATE TABLE PY AS SELECT DISTINCT pi_id, Y FROM APP")
for Y in range(2013, 2026):
    for name, lo, hi in (("s1", Y - 5, Y - 1), ("s2", Y - 8, Y - 4)):
        con.execute(
            f"""CREATE OR REPLACE TEMP TABLE Q AS SELECT DISTINCT c.pi_id, c.author_id FROM CO c JOIN PY ON PY.pi_id = c.pi_id AND PY.Y = {Y} WHERE year(c.d) BETWEEN {lo} AND {hi}"""
        )
        con.execute(f"""CREATE OR REPLACE TEMP TABLE Z AS SELECT Q.pi_id, b.cid, Q.author_id FROM Q JOIN AW ON AW.author_id = Q.author_id AND AW.y BETWEEN {lo} AND {hi}
              ANTI JOIN PIW ON PIW.pi_id = Q.pi_id AND PIW.work_id = AW.work_id JOIN AC b ON b.work_id = AW.work_id AND b.author_id <> Q.author_id AND b.cid IS NOT NULL GROUP BY 1, 2, 3""")
        con.execute(
            f"INSERT INTO OUTS SELECT pi_id, {Y}, cid, {'count(*), 0' if name == 's1' else '0, count(*)'} FROM Z GROUP BY pi_id, cid"
        )
    say("coauthors in common", Y, q("SELECT count(*) FROM OUTS")[0])
con.execute(
    f"COPY (SELECT pi_id, Y, cid, sum(s1) AS s1, sum(s2) AS s2 FROM OUTS GROUP BY 1, 2, 3) TO '{O}/feat_shared.parquet' (FORMAT parquet)"
)
say("done")
