"""Panel fit under the two routes of the rule at BBSRC, for panels of the 1, 3, 5 and 10 closest members.

    uv run python -I src/panelfit_bbsrc.py

Routes as in panelfit_eval.py. A: members recused as recent co-authors of the applicants; B: members recused
only for sharing an organization with the applicants; C and D: one outside organization leaves with all its
members. Variants: `all` (every member can be aimed at) and `core` (only the core members listed on the last
snapshot before the due date). An organization holds a candidate as in build/bbsrc_opportunity.py. Members
with no tie need at least k + 1 scored members; `legacy` is the panel of three for every
application with at least three such members.
Reads work_bbsrc/in/core.csv and work_bbsrc/out_pub/{pairs.parquet,price_by_application.parquet,
split_index.parquet,split_scores.npy}; writes
work/out/panel_fit_routes_pub/bbsrc_{by_application.parquet,curves.npz,summary.csv,summary.txt}."""

import re
import sys
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panelfit_eval as pe  # noqa: E402
from bbsrc_dates import OUT, ROUTES, due_compact  # noqa: E402
from paths import IN_BBSRC as IN  # noqa: E402

warnings.filterwarnings("ignore")
IA, IB = 2, 3  # five papers a half
DEST = ROUTES
DEST.mkdir(parents=True, exist_ok=True)


def k_(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


# candidate organizations: the set-up of bbsrc_opportunity.py, up to its loop over applications
_opp = Path(__file__).parent / "build" / "bbsrc_opportunity.py"
opp = {"__file__": str(_opp)}
exec(_opp.read_text().split("rec = []")[0], opp)

core = pd.read_csv(IN / "core.csv", dtype=str).fillna("")
core["nk"] = core["last"].map(k_) + "|" + core["first"].map(k_).str[:1]
snaps = {c: {d: set(g2["nk"]) for d, g2 in g.groupby("captured")} for c, g in core.groupby("committee")}
P = pd.read_parquet(OUT / "pairs.parquet")
A0 = pd.read_parquet(OUT / "price_by_application.parquet").set_index("app")
IX = pd.read_parquet(OUT / "split_index.parquet")
S = np.load(OUT / "split_scores.npy")
K = S.shape[2]
IX["row"] = np.arange(len(IX))
P = P.merge(IX[["app", "person", "row"]].drop_duplicates(["app", "person"]), on=["app", "person"], how="left")
assert P["row"].notna().all()
P = P[P["app"].isin(A0.index) & P["sim"].notna()].copy()
pp = P["person"].str.split("|", expand=True)
P["nk"] = pp[1].map(k_) + "|" + pp[2].map(k_).str[:1]

rows, CS = [], {}
for app, X in P.groupby("app"):
    rd, com = X["round"].iat[0], X["committee"].iat[0]
    due = due_compact(rd)
    b = [d for d in sorted(snaps[com]) if d <= due]
    inc = X["nk"].isin(snaps[com][b[-1]] if b else set()).to_numpy()
    me = X["self"].to_numpy()
    co = X["co"].to_numpy() & ~me
    inst = X["inst"].to_numpy() & ~co & ~me
    el = ~(X["inst"] | X["co"] | X["self"]).to_numpy()
    ok_ = X["okey"].to_numpy()
    gmap, grp = {}, np.zeros(len(X), dtype=int)
    for i, c in enumerate(ok_):
        grp[i] = gmap.setdefault(c, len(gmap) + 1) if c else -(i + 2)
    ri = opp["ridx"][rd]
    cand = {g for o, g in gmap.items() if opp["has"](app, com, ri, o, True)}
    pool = set(gmap.values())  # organizations with a key: the ones that can hold a candidate
    Sx = S[X["row"].astype(int).to_numpy()]
    for k in (*pe.KS, "legacy"):
        kk, min_el = (3, 3) if k == "legacy" else (k, k + 1)
        acc = {"all": pe.Acc(), "core": pe.Acc()}
        for j in range(K):
            for a, bb in ((IA, IB), (IB, IA)):
                sel, mea = Sx[:, a, j], Sx[:, bb, j]
                fin = np.isfinite(sel) & np.isfinite(mea)
                if fin.sum() < 5:
                    continue
                s, m, e, g = sel[fin], mea[fin], el[fin], grp[fin]
                st = np.ones(fin.sum(), bool)
                for v, aim in (("all", st), ("core", inc[fin])):
                    if not (e & aim).any():
                        continue
                    bench = v == "all" and k != "legacy"
                    pl = pool if bench else None
                    t = pe.choose(s, e, g, kk, aim=aim, cand=cand, scale=s.std(ddof=1), pool=pl)
                    ga = g[e & aim]
                    acc[v].add_targets(pe.evaluate(s, m, e, g, st, kk, t, ga, np.unique(ga), min_el))
                    if bench:
                        acc[v].add_targets(pe.rank_only(s, m, e, g, st, kk, cand, pool, min_el, aim=aim))
                if k != "legacy":
                    acc["all"].add_recusal("A", pe.recusal(s, m, e, co[fin], st, kk))
                    acc["all"].add_recusal("B", pe.recusal(s, m, e, inst[fin], st, kk))
        for v, x in acc.items():
            r, c = x.rows({"app": app, "variant": v, "k": str(k), "has_candidate": bool(cand)})
            rows += r
            pe.add_curves(CS, (v, str(k)), c)
A = pd.DataFrame(rows)
A.to_parquet(DEST / "bbsrc_by_application.parquet", index=False)
np.savez_compressed(DEST / "bbsrc_curves.npz", **{"|".join(k): v for k, v in CS.items()})
T = pe.summarise(A, CS, "BBSRC")
T.to_csv(DEST / "bbsrc_summary.csv", index=False)
log = pe.lines(T)
(DEST / "bbsrc_summary.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
