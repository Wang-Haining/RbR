"""Collaboration records from paper bylines: contact PIs with other institutions, coauthors in common, and pairs of institutions.

    for t in $(seq 0 15); do uv run python -I src/use_exante/history_papers.py scan $t 16; done    # cluster, 2 minutes each on 8 cores, 10 GB
    uv run python -I src/use_exante/history_papers.py tables                                       # cluster, a minute on 24 cores, 17 GB

Papers are those of out/pi_works_authors.parquet (build/collab_works.py): articles and preprints of NIH PIs since 2008 with 2 to 20 authors. An
institution is the one printed on the paper; bylines name no school. Papers that acknowledge the application's own project are left out. Two
windows: the five years before the due date T (1) and the five years that end three years before T (2). Reads applications.parquet of
history_sources.py and writes to work/out/use_exante/records/history/ (person keys, never in results/):

bylines/              authors and institutions of every paper, and the NIH projects it acknowledges
ror.parquet           institutions of the study with a ROR id
pi_papers.parquet     papers of the contact PI with an author at the institution, by application, exact dates
shared.parquet        coauthors of the contact PI who also wrote with somebody at the institution on other papers, by application, calendar years
pairs.parquet         papers with authors at both institutions, by calendar year
pairs_own.parquet     the same among papers that acknowledge the application's project
papers.parquet        papers of every institution, by calendar year
"""

# ruff: noqa: E731

import glob
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN, OPENALEX, OUT, TMP  # noqa: E402

H = OUT / "use_exante" / "records" / "history"
BY = H / "bylines"
BY.mkdir(parents=True, exist_ok=True)
CORES = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
step = sys.argv[1]
con = duckdb.connect()
q = lambda s: con.execute(s).fetchone()


def setting(gigabytes: int, name: str) -> None:
    con.execute(
        f"SET threads TO {CORES}; SET memory_limit='{gigabytes}GB'; SET temp_directory='{TMP}/history_{name}'; "
        "SET preserve_insertion_order=false"
    )


if step == "scan":
    task, tasks = int(sys.argv[2]), int(sys.argv[3])
    files = sorted(
        glob.glob(f"{OPENALEX}/data/parquet/works/*/*.parquet"), key=lambda f: (-os.path.getsize(f), f)
    )
    bins = [[0, []] for _ in range(tasks)]
    for f in files:
        b = min(bins, key=lambda b: b[0])
        b[0] += os.path.getsize(f)
        b[1].append(f)
    setting(70, task)
    con.execute(
        "CREATE TABLE ids AS SELECT DISTINCT 'https://openalex.org/' || work_id AS id FROM "
        f"read_parquet('{OUT}/pi_works_authors.parquet')"
    )
    con.execute("CREATE TABLE A(work_id VARCHAR, author_id VARCHAR, ror VARCHAR)")
    con.execute("CREATE TABLE K(work_id VARCHAR, publication_date DATE, nih VARCHAR[])")
    for f in bins[task][1]:
        con.execute(f"""
        CREATE OR REPLACE TEMP TABLE X AS
        SELECT w.id, w.publication_date,
               list_transform(w.authorships, lambda x: {{'a': x.author.id, 'r': list_transform(x.institutions, lambda z: z.ror)}}) AS au,
               list_filter(list_transform(w.awards, lambda x: regexp_extract(regexp_replace(upper(x.funder_award_id),
                   '[^A-Z0-9]', '', 'g'), '([A-Z]{{2}}[0-9]{{6}})', 1)), lambda x: x <> '') AS nih
        FROM read_parquet('{f}') w WHERE w.publication_year >= 2008 AND w.id IN (SELECT id FROM ids)""")
        con.execute("""
        INSERT INTO A SELECT DISTINCT replace(id, 'https://openalex.org/', ''), replace(u.a, 'https://openalex.org/', ''), r
        FROM (SELECT id, u, unnest(CASE WHEN len(u.r) = 0 OR u.r IS NULL THEN [NULL] ELSE u.r END) AS r
              FROM (SELECT id, unnest(au) AS u FROM X))""")
        con.execute(
            "INSERT INTO K SELECT replace(id, 'https://openalex.org/', ''), publication_date, nih FROM X"
        )
    con.execute(f"COPY A TO '{BY}/authors_{task:02d}.parquet' (FORMAT parquet, COMPRESSION zstd)")
    con.execute(f"COPY K TO '{BY}/papers_{task:02d}.parquet' (FORMAT parquet, COMPRESSION zstd)")
    print(f"files {len(bins[task][1])} of {len(files)} | papers", q("SELECT count(*) FROM K")[0])
    sys.exit()

assert step == "tables", step
setting(170, step)

# ---- institutions of the study by ROR id; an id that several of them share goes to the one with the same name, or to none
canon, ror = json.loads((IN / "canon.json").read_text()), {}
for f in sorted(IN.glob("ror_cache*.json")):
    ror.update(json.loads(f.read_text()))


def ror_id(name: str) -> str:
    v = ror.get(name, {})
    return v.get("id", "") if v.get("chosen") and v.get("rule") == "ror" else ""


of, names = defaultdict(set), defaultdict(list)
for k, c in canon.items():
    if ror_id(k[2:]):
        of[ror_id(k[2:])].add(c)
    names[c].append(k)
label = {v["id"]: v.get("name", "") for v in ror.values() if v.get("id")}
plain = lambda s: re.sub(r"[^A-Z0-9 ]", "", s.upper()).replace(" THE ", " ").strip()
one = {i: next(iter(cs)) for i, cs in of.items() if len(cs) == 1}
for i, cs in of.items():
    if len(cs) > 1:
        same = [c for c in cs if any(plain(k[2:].split(",")[0]) == plain(label.get(i, "")) for k in names[c])]
        if len(same) == 1:
            one[i] = same[0]
R = pd.DataFrame({"ror": list(one), "cid": list(one.values())})
R.to_parquet(H / "ror.parquet", index=False)

apps = pd.read_parquet(H / "applications.parquet")
apps["key"] = apps["core"].str.extract(r"([A-Z]{2}[0-9]{6})", expand=False)
apps["yt"], apps["due"] = apps["due"].dt.year, apps["due"].dt.date
link = pd.read_csv(IN / "pi_oa.csv", dtype=str)[["pi_id", "oa_id"]].dropna()
link["pi_id"] = link["pi_id"].astype(float).astype("int64")
link = link[link["pi_id"].isin(set(apps["pi_id"]))].drop_duplicates()
con.register("r_", R)
con.register("a_", apps.rename(columns={"cid": "own"}).drop(columns=["core", "code"]))
con.register("l_", link)
con.execute("CREATE TABLE R AS SELECT * FROM r_")
con.execute("CREATE TABLE APP AS SELECT * FROM a_")
con.execute("CREATE TABLE PIA AS SELECT pi_id, oa_id AS author_id FROM l_")
con.execute(f"""
CREATE TABLE WK AS SELECT work_id, any_value(publication_date) AS d, any_value(year(publication_date)) AS yr, any_value(nih) AS nih
FROM read_parquet('{BY}/papers_*.parquet') GROUP BY work_id""")
con.execute(f"""
CREATE TABLE AC AS SELECT DISTINCT x.work_id, x.author_id, R.cid
FROM read_parquet('{BY}/authors_*.parquet') x LEFT JOIN R ON x.ror = R.ror""")
con.execute("CREATE TABLE PIW AS SELECT DISTINCT pi_id, work_id FROM AC JOIN PIA USING (author_id)")
con.execute("""
CREATE TABLE CO AS SELECT p.pi_id, p.work_id, WK.d, WK.yr, WK.nih, AC.author_id, AC.cid
FROM PIW p JOIN AC USING (work_id) JOIN WK USING (work_id)
WHERE NOT EXISTS (SELECT 1 FROM PIA WHERE PIA.pi_id = p.pi_id AND PIA.author_id = AC.author_id)""")
linked = apps["pi_id"].isin({x[0] for x in con.execute("SELECT DISTINCT pi_id FROM PIW").fetchall()})
print(
    "papers",
    q("SELECT count(*) FROM WK")[0],
    "| institutions with a ROR id",
    R["cid"].nunique(),
    "| applications of a linked PI",
    round(linked.mean(), 4),
)

# ---- the contact PI's own papers
con.execute(f"""
COPY (SELECT a.project_num, c.cid, count(DISTINCT work_id) FILTER (d >= a.due - INTERVAL 5 YEAR) AS papers1,
             count(DISTINCT work_id) FILTER (d >= a.due - INTERVAL 8 YEAR AND d < a.due - INTERVAL 3 YEAR) AS papers2
      FROM APP a JOIN CO c ON c.pi_id = a.pi_id AND c.d < a.due AND c.cid IS NOT NULL
           AND NOT coalesce(list_contains(c.nih, a.key), false)
      GROUP BY 1, 2) TO '{H}/pi_papers.parquet' (FORMAT parquet)""")

# ---- papers of institutions and of pairs of institutions
con.execute("CREATE TABLE WC AS SELECT DISTINCT work_id, cid FROM AC WHERE cid IS NOT NULL")
con.execute(f"""
COPY (SELECT cid, yr, count(*) AS n FROM WC JOIN WK USING (work_id) GROUP BY 1, 2) TO '{H}/papers.parquet' (FORMAT parquet)""")
con.execute(f"""
COPY (SELECT u.cid AS cid1, v.cid AS cid2, WK.yr, count(*) AS n
      FROM WC u JOIN WC v ON u.work_id = v.work_id AND u.cid <> v.cid JOIN WK ON WK.work_id = u.work_id
      GROUP BY 1, 2, 3) TO '{H}/pairs.parquet' (FORMAT parquet)""")
con.execute("""
CREATE TABLE PK AS SELECT DISTINCT work_id, yr, k AS key FROM (SELECT work_id, yr, unnest(nih) AS k FROM WK)
WHERE k IN (SELECT key FROM APP WHERE key IS NOT NULL)""")
con.execute(f"""
COPY (SELECT w.key, u.cid AS cid1, v.cid AS cid2, w.yr, count(DISTINCT w.work_id) AS n
      FROM PK w JOIN WC u USING (work_id) JOIN WC v ON v.work_id = w.work_id AND u.cid <> v.cid
           JOIN (SELECT DISTINCT key, own FROM APP) p ON p.key = w.key AND p.own = u.cid
      GROUP BY 1, 2, 3, 4) TO '{H}/pairs_own.parquet' (FORMAT parquet)""")

# ---- coauthors in common
con.execute(
    "CREATE TABLE AW AS SELECT DISTINCT a.author_id, a.work_id, WK.yr FROM AC a JOIN WK USING (work_id)"
)
con.execute("CREATE TABLE S(project_num VARCHAR, cid VARCHAR, s1 BIGINT, s2 BIGINT)")
for yt in range(int(apps["yt"].min()), int(apps["yt"].max()) + 1):
    for counts, lo, hi in (("count(*), 0", yt - 5, yt - 1), ("0, count(*)", yt - 8, yt - 4)):
        con.execute(f"""
        CREATE OR REPLACE TEMP TABLE Q AS SELECT DISTINCT x.project_num, x.pi_id, x.key, c.author_id
        FROM APP x JOIN CO c ON c.pi_id = x.pi_id AND c.yr BETWEEN {lo} AND {hi}
             LEFT JOIN PK ON PK.work_id = c.work_id AND PK.key = x.key
        WHERE x.yt = {yt} AND PK.work_id IS NULL""")
        con.execute(f"""
        INSERT INTO S SELECT project_num, cid, {counts} FROM (
            SELECT DISTINCT Q.project_num, Q.author_id, b.cid
            FROM Q JOIN AW ON AW.author_id = Q.author_id AND AW.yr BETWEEN {lo} AND {hi}
                 ANTI JOIN PIW ON PIW.pi_id = Q.pi_id AND PIW.work_id = AW.work_id
                 LEFT JOIN PK ON PK.work_id = AW.work_id AND PK.key = Q.key
                 JOIN AC b ON b.work_id = AW.work_id AND b.author_id <> Q.author_id AND b.cid IS NOT NULL
            WHERE PK.work_id IS NULL) GROUP BY 1, 2""")
con.execute(f"""
COPY (SELECT project_num, cid, sum(s1) AS s1, sum(s2) AS s2 FROM S GROUP BY 1, 2) TO '{H}/shared.parquet' (FORMAT parquet)""")
print(
    "application and institution pairs with a coauthor in common",
    q(f"SELECT count(*) FROM read_parquet('{H}/shared.parquet')")[0],
)
