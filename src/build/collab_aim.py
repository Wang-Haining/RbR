"""How often could an applicant exclude a reviewer through the collaborative tie by adding one team member?

    USE_PAST=1 UNIT=school COPI=B uv run python -I src/build/collab_aim.py

The institutional tie is aimed by adding a colleague of the reviewer. The collaborative tie can be aimed by
adding someone who has recently worked with the reviewer. This script runs the set-up of strategic_full.py
(the same ranked applications, highest-fit reviewer and standing reviewers with no fixed tie) and looks, for
each of those reviewers, for candidates of the main analysis without its condition on the institution: NIH PIs
who are neither on the application nor standing reviewers at the meeting, and who held a new or renewal award
as contact PI, reviewed by the same study section and issued in the five years before the due date. A
candidate would tie the reviewer when the two share an article or preprint of at most 20 authors published in
the three years before the meeting and before the due date, or were both PIs of another multi-PI award whose
budget period began before the due date and whose project ran into the three years before the meeting.

Candidates reach OpenAlex through in/pi_links_all.csv. One without an author id cannot be seen to share a
paper and counts as sharing none, so the institutional share is also given for candidates with an author id
alone.

The run stops unless (1) the highest-fit reviewer and the institutional flag of every application are those of
loophole_by_application.parquet, (2) joint papers with the application's own PIs reproduce the coauthor flag
of out/pairs_full.parquet, and (3) the candidates listed here at each reviewer's institution or school give
the flag of out/school_rule/units.parquet.

Writes out/open/collab_aim/: rows.parquet (one row per application and reviewer), by_application.parquet,
summary.csv, by_year.csv and summary.txt."""

import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# ruff: noqa: F821  (the names below come from the exec-loaded set-up)
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN, OUT_PAST  # noqa: E402
from paths import OUT as WORK_OUT  # noqa: E402
from school_units import BIT, Schools  # noqa: E402

assert os.environ.get("UNIT") == "school" and os.environ.get("COPI") == "B", "set UNIT=school COPI=B"
src = (Path(__file__).parent / "strategic_full.py").read_text()
exec(src.split("stand_cnt = ")[0])  # set-up only, stops before the opportunity loop

DEST = OUT_PAST / "collab_aim"
DEST.mkdir(parents=True, exist_ok=True)
D3 = np.timedelta64(3 * 365 + 1, "D")  # the window of joint papers in metrics_full.py
D5 = np.timedelta64(5 * 365, "D")  # the window of awards in strategic_full.py
free = S[S["untied_u"]]

# ---------------------------------------------------------------- check 1: the applications of the main count
L = pd.read_parquet(OUT / "loophole_by_application.parquet").set_index("project_num")
assert len(L) == len(tgt) and set(L.index) == set(tgt.index)
x = L.loc[tgt.index]
assert (x["reachable"].to_numpy(bool) == tgt["cand_u"].to_numpy(bool)).all()
assert (x["target_rank"].to_numpy() == tgt["rank"].to_numpy()).all()
assert np.allclose(x["target_sim"], tgt["sim_specter2"])
say(
    f"check 1 holds: {len(tgt)} ranked applications, the highest-fit reviewer's institution has a candidate "
    f"for {100 * tgt['cand_u'].mean():.2f}%"
)

# ---------------------------------------------------------------- joint papers of reviewers and NIH PIs
num = lambda s: s.astype(str).str.rsplit("A", n=1).str[-1].astype("int64")  # noqa: E731
lk = pd.read_csv(IN / "pi_links_all.csv", dtype=str).drop_duplicates()
lk = pd.DataFrame({"pi_id": lk["pi_id"].astype(float).astype("int64"), "aid": num(lk["oa_id"])})
linked = set(lk["pi_id"])
rm = pd.read_csv(WORK_OUT / "reviewer_match.csv", dtype=str)[["person", "author_id"]].drop_duplicates()
rm = rm[rm["person"].isin(set(S["person"]))]
rm = pd.DataFrame({"person": rm["person"], "aid": num(rm["author_id"])})
own_id = rm.merge(lk, on="aid")[["person", "pi_id"]].drop_duplicates()  # the reviewers' own PI ids
self_pi = own_id.groupby("person")["pi_id"].agg(set).to_dict()

f = pq.ParquetFile(WORK_OUT / "reviewer_works.parquet")
w = f.read(columns=["work_id", "publication_date", "type", "authors_count"]).to_pandas()
w["src"] = np.arange(len(w))
w["date"] = pd.to_datetime(w["publication_date"], errors="coerce")
w = w.drop_duplicates("work_id")
w = w[
    w["date"].notna() & w["type"].isin(["article", "preprint"]) & w["authors_count"].fillna(0).between(1, 20)
]
date_of = np.full(f.metadata.num_rows, np.datetime64("NaT", "D"))
date_of[w["src"].to_numpy()] = w["date"].to_numpy().astype("datetime64[D]")
want = np.unique(np.concatenate([rm["aid"].to_numpy(), lk["aid"].to_numpy()]))
rows, aids, off = [], [], 0
for b in f.iter_batches(columns=["author_ids"], batch_size=200_000):
    col = b.column(0)
    flat, parent = pc.list_flatten(col), pc.list_parent_indices(col).to_numpy() + off
    ok = pc.is_valid(flat).to_numpy(zero_copy_only=False) & ~np.isnat(date_of[parent])
    ids = pc.replace_substring_regex(flat.filter(pa.array(ok)).cast(pa.string()), r"^.*A", "")
    ids = pc.cast(ids, pa.int64()).to_numpy()
    hit = np.isin(ids, want)
    rows.append(parent[ok][hit])
    aids.append(ids[hit])
    off += len(col)
X = pd.DataFrame({"row": np.concatenate(rows), "aid": np.concatenate(aids)}).drop_duplicates()
J = (
    X.merge(rm, on="aid")[["row", "person"]]
    .drop_duplicates()
    .merge(X.merge(lk, on="aid")[["row", "pi_id"]].drop_duplicates(), on="row")
)
J["date"] = date_of[J["row"].to_numpy()]
J = J[["person", "pi_id", "date"]].drop_duplicates()
say(
    f"papers of at most 20 authors {len(w)} | pairs of a reviewer and an NIH PI with a joint paper "
    f"{len(J[['person', 'pi_id']].drop_duplicates())} (a reviewer's own PI ids included)"
)
del X, w, rows, aids

# ---------------------------------------------------------------- check 2: the main analysis's coauthor flag
pl = pd.read_csv(IN / "pi_oa.csv", dtype=str)[["pi_id", "oa_id"]].drop_duplicates()
pl = pd.DataFrame({"pi_id": pl["pi_id"].astype(float).astype("int64"), "aid": num(pl["oa_id"])})
assert len(pl) == len(lk[lk["pi_id"].isin(set(pl["pi_id"]))]), "both link tables give these PIs the same ids"
own = a[["project_num", "all_pi_ids"]].explode("all_pi_ids").dropna(subset=["all_pi_ids"])
own = pd.DataFrame(
    {"project_num": own["project_num"], "pi_id": own["all_pi_ids"].astype(float).astype("int64")}
).drop_duplicates()
v = S[["project_num", "person", "mdate", "co20"]].merge(
    own[own["pi_id"].isin(set(pl["pi_id"]))], on="project_num"
)
v = v.merge(J, on=["person", "pi_id"])
md_ = pd.to_datetime(v["mdate"]).to_numpy().astype("datetime64[D]")
d_ = v["date"].to_numpy().astype("datetime64[D]")
v = v[(d_ < md_) & (d_ >= md_ - D3)]
key = pd.MultiIndex.from_frame(S[["project_num", "person"]])
mine = key.isin(pd.MultiIndex.from_frame(v[["project_num", "person"]].drop_duplicates()))
flag = S["co20"].to_numpy(bool)
say(
    f"check 2, coauthors of the application's own PIs: {int(flag.sum())} of {len(S)} scored standing seats "
    f"in the main analysis, {int(mine.sum())} here, {int((mine != flag).sum())} differ"
)
assert (mine != flag).sum() <= 1e-4 * len(S)
del v, key

J = J.merge(own_id.assign(me=True), on=["person", "pi_id"], how="left")
J = J[J["me"].isna()].drop(columns="me").sort_values(["person", "date"])
papers = {
    k: (g["date"].to_numpy().astype("datetime64[D]"), g["pi_id"].to_numpy()) for k, g in J.groupby("person")
}

# ---------------------------------------------------------------- shared awards, as in grant_ties_full.py
mp = pd.read_parquet(IN / "multi_pi.parquet")
mp["s0"] = pd.to_datetime(mp["budget_start"], errors="coerce").fillna(
    pd.to_datetime(mp["start"], errors="coerce")
)
mp["e0"] = pd.to_datetime(mp["end"], errors="coerce")
cp = pd.DataFrame(
    [
        (x, y, s, e, pn)
        for pn, ids, s, e in zip(mp["project_num"], mp["all_pi_ids"], mp["s0"], mp["e0"], strict=True)
        for x, y in itertools.permutations(sorted({int(i) for i in ids}), 2)
    ],
    columns=["a", "b", "s", "e", "pn"],
)
cp = own_id.merge(cp, left_on="pi_id", right_on="a")
grants = {
    k: (g["s"].to_numpy(), g["e"].to_numpy(), g["b"].to_numpy(), g["pn"].to_numpy(dtype=object))
    for k, g in cp.groupby("person")
}

# ---------------------------------------------------------------- one row per application and reviewer
SC = Schools(pd.read_parquet(WORK_OUT / "dept_rule" / "pi_dept.parquet"))
section = {k: (g["when"].values, g["pi_id"].values, g["lf"].values) for k, g in po.groupby("srg")}


def eligible(v, due, own, focal) -> set:
    """PIs funded in the five years before the due date, not on the application or the standing roster."""
    if v is None:
        return set()
    m = (v[0] < due) & (v[0] >= due - D5)
    return {int(p) for p, lf in zip(v[1][m], v[2][m], strict=True) if int(p) not in own and lf not in focal}


def colleagues(cand: set, cid: str, uid: str, day: int) -> set:
    """The candidates of an institution who sit in the reviewer's school, or whose school is unknown."""
    part = uid.split("|")[1] if "|" in uid else ""
    if cid not in SC.multi or not part or part.startswith("?"):
        return cand
    um = sum(BIT[b] for b in part.split("+"))
    unit = {c: SC.pi_unit(c, cid, day) for c in cand}
    return {c for c, u in unit.items() if u[0] < 2 or u[1] & um}


top = tgt["person"].to_dict()
rows, pool_n = [], []
for i, (pn, X) in enumerate(free.groupby("project_num", sort=False)):
    ap = ai.loc[pn]
    due, md = np.datetime64(ap["due"]), np.datetime64(ap["mdate"])
    due_d, lo_d = due.astype("datetime64[D]"), md.astype("datetime64[D]") - D3
    lo_g = np.datetime64(pd.Timestamp(ap["mdate"]) - pd.DateOffset(years=3))
    day = int(md.astype("datetime64[D]").astype(np.int64))
    own = {int(k) for k in ap["all_pi_ids"] if k is not None and not pd.isna(k)}
    focal = focal_lf.get(ap["agenda"], set())
    pool = eligible(section.get(ap["code"]), due, own, focal)
    pool_n.append((pn, len(pool), len(pool & linked)))
    for person, cid, uid, cand_u in zip(X["person"], X["cid"], X["uid"], X["cand_u"], strict=True):
        inst = eligible(cred_pool.get((cid, ap["code"])) if cid else None, due, own, focal)
        inst = colleagues(inst, cid, uid or "", day)
        q, g = papers.get(person), grants.get(person)
        pap, gr = set(), set()
        if q is not None:
            s = slice(np.searchsorted(q[0], lo_d, "left"), np.searchsorted(q[0], due_d, "left"))
            pap = set(q[1][s].tolist()) & pool
        if g is not None:
            m = (g[0] < due) & (np.isnat(g[1]) | (g[1] > lo_g)) & (g[3] != pn)
            gr = (set(g[2][m].tolist()) & pool) - self_pi.get(person, set())
        col = pap | gr
        rows.append(
            (pn, person, person == top[pn], bool(cand_u), len(inst), len(inst & linked), len(pap), len(gr),
             len(col), len(col - inst))
        )  # fmt: skip
    if i % 10000 == 0:
        print(f"applications {i}  [{time.time() - t0:.0f}s]", flush=True)
R = pd.DataFrame(
    rows,
    columns=[
        "project_num", "person", "target", "cand_u", "n_inst", "n_inst_linked", "n_paper", "n_grant",
        "n_col", "n_out",
    ],
)  # fmt: skip

# ---------------------------------------------------------------- check 3: the flag of the school rule
bad = (R["n_inst"] > 0) != R["cand_u"]
say(
    f"check 3, a candidate at the reviewer's institution or school: {int(R['cand_u'].sum())} of {len(R)} "
    f"seats in the main analysis, {int((R['n_inst'] > 0).sum())} here, {int(bad.sum())} differ, "
    f"{int((bad & R['target']).sum())} of them highest-fit reviewers"
)
assert bad.sum() <= 1e-4 * len(R)

R["inst"] = R["cand_u"]
R["inst_linked"] = R["n_inst_linked"] > 0
R["col"], R["col_paper"], R["col_grant"] = R["n_col"] > 0, R["n_paper"] > 0, R["n_grant"] > 0
R["col_elsewhere"] = R["n_out"] > 0  # a recent collaborator outside the reviewer's institution or school
R["both"], R["either"] = R["inst"] & R["col"], R["inst"] | R["col"]
R.to_parquet(DEST / "rows.parquet", index=False)

cols = ["inst", "inst_linked", "col", "col_paper", "col_grant", "col_elsewhere", "both", "either"]
T = R[R["target"]].set_index("project_num")[[*cols, "n_inst", "n_col"]]
Z = R.groupby("project_num")[cols].mean()  # a reviewer drawn at random from those with no fixed tie
assert len(T) == len(Z) == len(tgt)
code = ai["code"]
rng = np.random.default_rng(42)


def boot(X: pd.DataFrame) -> pd.DataFrame:
    """Means over applications in percent, with intervals from resampling study sections (2,000 draws)."""
    g = X.join(code).groupby("code")
    s, n = g[cols].sum().to_numpy(dtype=float), g.size().to_numpy()
    d = rng.integers(0, len(n), size=(2000, len(n)))
    b = 100 * s[d].sum(1) / n[d].sum(1)[:, None]
    q = np.percentile(b, [2.5, 97.5], axis=0)
    return pd.DataFrame({"pct": 100 * s.sum(0) / n.sum(), "lo95": q[0], "hi95": q[1]}, index=cols)


res = boot(T[cols]).add_prefix("highest_fit_").join(boot(Z).add_prefix("random_"))
res.insert(0, "n", len(T))
res.round(4).to_csv(DEST / "summary.csv")
T.join(Z.add_prefix("random_")).join(ai[["fy", "code"]]).reset_index().to_parquet(
    DEST / "by_application.parquet", index=False
)
by = T[cols].astype(float).join(ai["fy"]).groupby("fy")
by = (100 * by.mean()).join(by.size().rename("n"))
by.round(1).to_csv(DEST / "by_year.csv")
N = pd.DataFrame(pool_n, columns=["project_num", "pool", "linked"])
say(
    f"PIs funded through the same study section, per application: median {N['pool'].median():.0f} | with an "
    f"author id {100 * N['linked'].sum() / N['pool'].sum():.1f}%"
)
say("share of ranked applications, in percent\n" + res.round(2).to_string())
say(
    f"highest-fit reviewers with at least one: recent collaborators who are candidates, median "
    f"{T.loc[T['col'], 'n_col'].median():.0f}; colleagues who are candidates, median "
    f"{T.loc[T['inst'], 'n_inst'].median():.0f}"
)
say("highest-fit reviewer, by fiscal year\n" + by.round(1).to_string())
(DEST / "summary.txt").write_text("\n".join(log) + "\n")
