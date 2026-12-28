"""When does the first joint paper of a PI and a reviewer appear, and how thick is the collaboration?

    uv run python -I src/build/collab_timing.py

Pairs of a funded application and a reviewer. Listed reviewers are standing members of the reviewing meeting
who held a standing seat on the study section in the year before the due date. Off-roster reviewers are
former standing members of the same section, absent from the meeting in any role, last listed more than a
year before the due date and with a standing seat within three years of it (listings read up to the meeting
only). Pairs are left out when the reviewer is a PI of the application or sits at the applicant institution.

A joint paper is an article or preprint of at most 20 authors with the reviewer and any PI of the application
among its authors. For every pair with a joint paper the script writes the date of the first one, its type and
author count, the number of joint papers before the due date and in the three years before it, where the
reviewer stands in the author list, and how many of the reviewer's regular coauthors are on the first joint
paper. A regular coauthor is an author of at least two of the reviewer's earlier papers of at most 20 authors
that are not joint papers with the application's PIs; PIs of the application are not counted.

Writes out/collab_timing/pairs.parquet (pairs with a joint paper), counts.parquet (pairs per application and
group) and diagnostics.txt.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import coi_common as cc  # noqa: E402

try:
    from paths import IN, OUT  # noqa: E402
except ImportError:  # the copy on the cluster keeps one root folder
    IN, OUT = cc.G / "in", cc.G / "out"

DEST = OUT / "collab_timing"
DEST.mkdir(parents=True, exist_ok=True)
t0 = time.time()
LOG = []


def say(s):
    LOG.append(s)
    print(s, flush=True)


D = lambda n: np.timedelta64(n, "D")  # noqa: E731
aid_int = lambda s: int(str(s).rsplit("A", 1)[-1])  # noqa: E731

ror = cc.load_ror()
meetings = cc.load_meetings()
r = cc.load_rosters(ror)
a = cc.load_awards(ror, meetings)
rev_ids = cc.load_people(a)
a = a[a["mdate"] < pd.to_datetime(a["budget_start"])].copy()
resub = a["project_num"].str.contains(r"-\d{2}A\d+$", regex=True)
renew = a["award_type"].astype(str).eq("2") | resub
a["due"] = pd.to_datetime(dict(year=a["cyc_year"], month=a["cyc"] + renew.astype(int), day=5))
rmin = r["date"].min()
a = a[a["mdate"] >= rmin + pd.DateOffset(years=3)].copy()
say(
    f"applications {len(a):,} | meetings {a['agenda'].nunique():,} | sections {a['code'].nunique():,} | "
    f"meeting dates {a['mdate'].min().date()} to {a['mdate'].max().date()} | rosters from {rmin.date()}"
)

# papers: articles and preprints of at most 20 authors
f = pq.ParquetFile(OUT / "reviewer_works.parquet")
w = f.read(columns=["work_id", "publication_date", "type", "authors_count"]).to_pandas()
w["_src"] = np.arange(len(w))
n_all = len(w)
w = w.drop_duplicates("work_id")
w["date"] = pd.to_datetime(w["publication_date"], errors="coerce").values.astype("datetime64[D]")
say(
    f"papers in the table {n_all:,} | distinct {len(w):,} | dated {w['date'].notna().sum():,} | types "
    + ", ".join(f"{k} {v:,}" for k, v in w["type"].value_counts().head(6).items())
)
w = w[
    w["date"].notna() & w["type"].isin(["article", "preprint"]) & w["authors_count"].fillna(0).between(1, 20)
]
w = w.reset_index(drop=True)
wdate, wtype, wn = (
    w["date"].values.astype("datetime64[D]"),
    (w["type"] == "preprint").values,
    w["authors_count"].values,
)
yrs = pd.Series(wdate).dt.year
say(
    f"research papers of at most 20 authors {len(w):,} | preprints {wtype.mean():.3f} | years"
    f" {int(yrs.min())} to {int(yrs.max())} | 5th and 95th percentile {int(yrs.quantile(0.05))},"
    f" {int(yrs.quantile(0.95))}"
)
for nm, m in (("articles", ~wtype), ("preprints", wtype)):
    d = pd.Series(wdate[m])
    say(
        f"  {nm}: dated January 1 {((d.dt.month == 1) & (d.dt.day == 1)).mean():.3f} | first of a month "
        f"{(d.dt.day == 1).mean():.3f} | latest {d.max().date()}"
    )
src_to_row = np.full(f.metadata.num_rows, -1, dtype=np.int64)
src_to_row[w["_src"].values] = np.arange(len(w))
rows, aids, off = [], [], 0
for b in f.iter_batches(columns=["author_ids"], batch_size=200_000):
    col = b.column(0)
    flat, parent = pc.list_flatten(col), pc.list_parent_indices(col).to_numpy()
    rr = src_to_row[parent + off]
    ok = (rr >= 0) & pc.is_valid(flat).to_numpy(zero_copy_only=False)
    fl = flat.filter(pa.array(ok)).cast(pa.string())
    ai = pc.cast(pc.replace_substring_regex(fl, r"^.*A", ""), pa.int64()).to_numpy()
    rows.append(rr[ok])
    aids.append(ai)
    off += len(col)
rows, aids = np.concatenate(rows), np.concatenate(aids)
o = np.argsort(rows, kind="stable")  # keeps the stored order of authors within a paper
r_by_row, a_by_row = rows[o], aids[o]
row_ptr = np.searchsorted(r_by_row, np.arange(len(w) + 1))
o = np.lexsort((rows, aids))
a_by_aid, r_by_aid = aids[o], rows[o]
del rows, aids
say(f"author rows {len(a_by_row):,} | loaded in {time.time() - t0:.0f}s")
empty = np.array([], dtype=np.int64)


def rows_of(ids):
    out = [
        r_by_aid[np.searchsorted(a_by_aid, i, "left") : np.searchsorted(a_by_aid, i, "right")] for i in ids
    ]
    return np.unique(np.concatenate(out)) if out else empty


def authors_of(row):
    return a_by_row[row_ptr[row] : row_ptr[row + 1]]


rev_int = {p: {aid_int(x) for x in ids} for p, ids in rev_ids.items()}
rev_rows = {}
hist_any = {k: np.sort(v.values.astype("datetime64[D]")) for k, v in r.groupby(["code", "person"])["date"]}
hist_std = {
    k: np.sort(v.values.astype("datetime64[D]")) for k, v in r[~r["temp"]].groupby(["code", "person"])["date"]
}
sec_people = r[~r["temp"]].groupby("code")["person"].agg(lambda s: sorted(set(s))).to_dict()
roster_by = {k: g for k, g in r.groupby("agenda")}
rs = r.sort_values("date")
last_ror = {k: g.tolist() for k, g in rs.groupby(["code", "person"])["ror"]}
last_dates = {k: g.values.astype("datetime64[D]") for k, g in rs.groupby(["code", "person"])["date"]}
lf_of = lambda p: p.split("|")[0] + "|" + ((p.split("|")[1].split() or [""])[0] if "|" in p else "")  # noqa: E731

out, cnt = [], []
for n_app, ap in enumerate(a.itertuples(index=False)):
    code, agenda = ap.code, ap.agenda
    md, due = np.datetime64(ap.mdate, "D"), np.datetime64(ap.due, "D")
    ro = roster_by.get(agenda)
    if ro is None:
        continue
    pis = {aid_int(x) for x in ap.pi_oa}
    pv = rows_of(pis)
    fp = set(ro["person"])
    cand = []
    for m in ro[~ro["temp"]].itertuples(index=False):
        hs = hist_std.get((code, m.person), empty.astype("datetime64[D]"))
        if ((hs >= due - D(365)) & (hs < due)).any():
            cand.append((m.person, "listed", m.ror))
    for p in sec_people.get(code, []):
        if p in fp:
            continue
        ha, hs = hist_any[code, p], hist_std[code, p]
        ha, hs = ha[ha < md], hs[hs < md]
        if not len(hs) or ha.max() >= due - D(365) or hs.max() < due - D(3 * 365):
            continue
        k = np.searchsorted(last_dates[code, p], md) - 1
        cand.append((p, "off", last_ror[code, p][k] if k >= 0 else ""))
    n = {"listed": 0, "off": 0}
    for p, grp, rr_ in cand:
        if lf_of(p) in ap.pi_names or (rr_ and rr_ == ap.org_ror):
            continue
        ids = rev_int.get(p)
        if not ids:
            continue
        n[grp] += 1
        if not len(pv):
            continue
        if p not in rev_rows:
            rev_rows[p] = rows_of(ids)
        rv = rev_rows[p]
        J = np.intersect1d(rv, pv, assume_unique=True)
        if not len(J):
            continue
        J = J[np.argsort(wdate[J], kind="stable")]
        j0 = J[0]
        d0 = wdate[j0]
        before = rv[(wdate[rv] < d0) & ~np.isin(rv, J)]
        n_reg = -1
        if len(before):
            au = np.concatenate([authors_of(x) for x in before])
            u, c = np.unique(au, return_counts=True)
            reg = set(u[c >= 2].tolist()) - ids - pis
            n_reg = len(reg & set(authors_of(j0).tolist()))
        au0 = authors_of(j0)
        pos = np.flatnonzero(np.isin(au0, list(ids)))
        ppos = np.flatnonzero(np.isin(au0, list(pis)))
        jd = wdate[J]
        pre = wtype[J]
        out.append(
            (
                ap.project_num,
                code,
                agenda,
                p,
                grp,
                due,
                md,
                d0,
                bool(wtype[j0]),
                int(wn[j0]),
                len(au0),
                int(pos[0]) if len(pos) else -1,
                int(ppos[0]) if len(ppos) else -1,
                n_reg,
                len(before),
                int((jd < due).sum()),
                int(((jd < due) & (jd >= due - D(3 * 365))).sum()),
                int(((jd < md) & (jd >= md - D(3 * 365))).sum()),
                len(J),
                jd[pre].min() if pre.any() else np.datetime64("NaT"),
                int(pre.sum()),
                bool((pd.Timestamp(d0).month == 1) and (pd.Timestamp(d0).day == 1)),
            )
        )
    cnt.append((ap.project_num, code, agenda, due, md, n["listed"], n["off"], len(pv)))
    if n_app % 5000 == 0:
        print(
            f"{n_app:,} applications, {len(out):,} pairs with a joint paper, {time.time() - t0:.0f}s",
            flush=True,
        )

cols = [
    "project_num",
    "code",
    "agenda",
    "person",
    "group",
    "due",
    "mdate",
    "first",
    "first_preprint",
    "first_n_authors",
    "first_n_listed_authors",
    "rev_pos",
    "pi_pos",
    "n_regular",
    "rev_n_before",
    "n_before_due",
    "n_3y_before_due",
    "n_3y_before_meeting",
    "n_joint",
    "first_preprint_date",
    "n_preprints",
    "first_jan1",
]
P = pd.DataFrame(out, columns=cols)
P["t"] = (P["first"] - P["due"]).dt.days
C = pd.DataFrame(
    cnt, columns=["project_num", "code", "agenda", "due", "mdate", "n_listed", "n_off", "n_pi_papers"]
)
P.to_parquet(DEST / "pairs.parquet")
C.to_parquet(DEST / "counts.parquet")
say(
    f"applications with a roster {len(C):,} | with PI papers in the table {(C['n_pi_papers'] > 0).sum():,} |"
    f" pairs: listed {C['n_listed'].sum():,}, off-roster {C['n_off'].sum():,} | applications with an"
    f" off-roster reviewer {(C['n_off'] > 0).sum():,}"
)
for g, d in P.groupby("group"):
    y = d[(d["t"] <= 0) & (d["t"] >= -365)]
    say(
        f"{g}: pairs with a joint paper {len(d):,} | with one in the three years before the due date"
        f" {(d['n_3y_before_due'] > 0).sum():,} | first joint paper in the year before the due date"
        f" {len(y):,}, of them preprints {int(y['first_preprint'].sum()):,}, in the last 30 days"
        f" {(y['t'] >= -30).sum():,}, last 90 days {(y['t'] >= -90).sum():,}"
    )
(DEST / "diagnostics.txt").write_text("\n".join(LOG) + "\n")
print(f"done {time.time() - t0:.0f}s")
