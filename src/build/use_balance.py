"""Prior collaboration between an application's contact PI and each institution of the use test.

    USE_PAST=1 UNIT=school COPI=B uv run python -I src/build/use_balance.py

For every unit of strategic_full.py (application x institution), marks whether the contact PI had coauthored
an article or preprint of at most 20 authors, published before the due date, with an NIH PI who held an award
at that institution in the five years before the due date. People who ever sat as standing reviewers of the
study section are left out, so the tie is to the institution and not to a reviewer. Writes
out/strategic{SFX}/units_prior.parquet."""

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

U = pd.read_parquet(OUT / "units.parquet")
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
sec_people = rs.dropna(subset=["code"]).groupby("code")["last_first"].agg(set).to_dict()
ai2 = a.drop_duplicates("project_num").set_index("project_num")
tie, ncand, app_l = np.zeros(len(U), bool), np.zeros(len(U), int), np.zeros(len(U), bool)
cache = {}
for i, (pn, cid, code) in enumerate(
    zip(U["project_num"].values, U["cid"].values, U["code"].values, strict=False)
):
    if pn not in cache:
        ap = ai2.loc[pn]
        due = np.datetime64(ap["due"], "D")
        pi = int(ap["pi_id"]) if not pd.isna(ap["pi_id"]) else -1
        v = nb.get(pi)
        cache[pn] = (due, pi, set(v[0][v[1] < due].tolist()) if v is not None else set())
    due, pi, co = cache[pn]
    app_l[i] = pi in linked
    v = pool.get(cid)
    if v is None:
        continue
    m = (v[0] < due) & (v[0] >= due - np.timedelta64(5 * 365, "D"))
    block = sec_people.get(code, set())
    c = {int(p) for p, lf in zip(v[1][m], v[2][m], strict=False) if int(p) != pi and lf not in block}
    ncand[i] = len(c)
    tie[i] = bool(c & co)
U["prior_tie"], U["n_cand"], U["contact_linked"] = tie, ncand, app_l
U.to_parquet(OUT / "units_prior.parquet", index=False)
say(
    f"units {len(U)} | contact PI linked {app_l.mean():.3f} | prior tie {tie.mean():.4f}\n"
    + U.groupby(["unit", "band"])["prior_tie"].agg(["size", "mean"]).round(4).to_string()
)
