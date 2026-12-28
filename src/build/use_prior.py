"""Earlier ties between an application's contact PI and an institution, for given pairs of the two.

    UNIT=school USE_PAST=1 COPI=B PAIRS=<pairs.parquet> uv run python -I src/build/use_prior.py

As use_balance.py: the contact PI had coauthored an article or preprint of at most 20 authors, published
before the due date, with an NIH PI who held an award at the institution in the five years before the due
date. Reviewers of the study section are left out, so the tie is to the institution and not to a reviewer.
The pairs are those of src/use_exante/units.py (out/use_exante/pairs.parquet). Three versions, written
beside the input as pairs_prior.parquet:

prior_tie      leaves out everyone who ever held a standing seat on the study section, as use_balance.py
prior_tie_due  leaves out those who held a standing seat before the due date
prior_tie_3y   as prior_tie_due, with joint papers published more than three years before the due date"""

import os
import sys
from pathlib import Path

# ruff: noqa: F821  (the names below come from the exec-loaded set-up)
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN, TMP  # noqa: E402
from paths import OUT as WORK_OUT  # noqa: E402

os.environ["USE_SYM"] = "0"
src = (Path(__file__).parent / "strategic_full.py").read_text()
exec(src.split("stand_cnt = ")[0])  # set-up only

import duckdb  # noqa: E402

PAIRS = Path(os.environ["PAIRS"])
U = pd.read_parquet(PAIRS)[["project_num", "cid"]].drop_duplicates().reset_index(drop=True)
con = duckdb.connect()
con.execute(f"SET threads TO 16; SET memory_limit='120GB'; SET temp_directory='{TMP}'")
con.execute(
    "CREATE TABLE pl AS SELECT DISTINCT CAST(pi_id AS BIGINT) pi, CAST(substr(oa_id, 2) AS BIGINT) aid FROM "
    f"read_csv('{IN}/pi_oa.csv', all_varchar=true)"
)
need = sorted({int(p) for p in a.loc[a["project_num"].isin(set(U["project_num"])), "pi_id"].dropna()})
con.register("need", pd.DataFrame({"pi": need}))
E = con.execute(f"""
WITH f AS (SELECT work_id, CAST(publication_date AS DATE) d, unnest(author_ids) a FROM
  read_parquet('{WORK_OUT}/pi_works_authors.parquet')),
     g AS (SELECT work_id, d, CAST(substr(a, 2) AS BIGINT) aid FROM f WHERE a IS NOT NULL AND d IS NOT NULL)
SELECT p.pi, q.pi co, min(x.d) d
FROM g x JOIN pl p ON x.aid = p.aid JOIN need n ON n.pi = p.pi JOIN g y ON x.work_id = y.work_id JOIN pl q ON
  y.aid = q.aid
WHERE q.pi <> p.pi
GROUP BY 1, 2
""").df()
say(
    f"edges (contact PI, NIH PI coauthor) {len(E)} | contact PIs with an edge {E['pi'].nunique()} of "
    f"{len(need)}"
)
E["d"] = E["d"].values.astype("datetime64[D]")
nb = {int(k): (v["co"].values, v["d"].values) for k, v in E.groupby("pi")}
linked = set(con.execute("SELECT DISTINCT pi FROM pl").df()["pi"])
pool = {
    k: (v["when"].values.astype("datetime64[D]"), v["pi_id"].values, v["lf"].values)
    for k, v in pos.groupby("cid")
}
code_of = a.drop_duplicates("agenda").set_index("agenda")["code"]
rs = r[~r["temp"]].copy()
rs["code"] = rs["agenda"].map(code_of)
rs = rs.dropna(subset=["code"])
sec_people = rs.groupby("code")["last_first"].agg(set).to_dict()
sec_seats = {
    k: (v["date"].values.astype("datetime64[D]"), v["last_first"].values) for k, v in rs.groupby("code")
}
ai2 = a.drop_duplicates("project_num").set_index("project_num")
n = len(U)
tie, tie_due, tie_3y = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
ncand, app_l = np.zeros(n, int), np.zeros(n, bool)
cache = {}
Y3, Y5 = np.timedelta64(3 * 365, "D"), np.timedelta64(5 * 365, "D")
for i, (pn, cid) in enumerate(zip(U["project_num"].values, U["cid"].values, strict=True)):
    if pn not in cache:
        ap = ai2.loc[pn]
        due = np.datetime64(ap["due"], "D")
        pi = int(ap["pi_id"]) if not pd.isna(ap["pi_id"]) else -1
        v = nb.get(pi)
        s = sec_seats.get(ap["code"])
        cache[pn] = (
            due,
            pi,
            set(v[0][v[1] < due].tolist()) if v is not None else set(),
            set(v[0][v[1] < due - Y3].tolist()) if v is not None else set(),
            sec_people.get(ap["code"], set()),
            set(s[1][s[0] < due]) if s is not None else set(),
        )
    due, pi, co, co3, ever, before = cache[pn]
    app_l[i] = pi in linked
    v = pool.get(cid)
    if v is None:
        continue
    m = (v[0] < due) & (v[0] >= due - Y5)
    c = {int(p) for p, lf in zip(v[1][m], v[2][m], strict=False) if int(p) != pi and lf not in ever}
    c2 = {int(p) for p, lf in zip(v[1][m], v[2][m], strict=False) if int(p) != pi and lf not in before}
    ncand[i] = len(c)
    tie[i], tie_due[i], tie_3y[i] = bool(c & co), bool(c2 & co), bool(c2 & co3)
U["prior_tie"], U["prior_tie_due"], U["prior_tie_3y"] = tie, tie_due, tie_3y
U["n_cand"], U["contact_linked"] = ncand, app_l
U.to_parquet(PAIRS.with_name("pairs_prior.parquet"), index=False)
say(
    f"pairs {len(U)} | contact PI linked {app_l.mean():.3f} | earlier tie: all reviewers {tie.mean():.4f}, "
    f"reviewers before the due date {tie_due.mean():.4f}, papers three years before {tie_3y.mean():.4f}"
)
(PAIRS.with_name("pairs_prior.log")).write_text("\n".join(log) + "\n")
