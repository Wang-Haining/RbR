"""BBSRC opportunity and fit loss when the target is chosen among core committee members only.

    uv run python -I src/build/bbsrc_opportunity_core.py

Core members are those on the committee's public membership page (archived snapshots,
work_bbsrc/in/core.csv). "before": listed in the last snapshot on or before the round's due date. "both":
also listed in the first snapshot after it. The target is the best-fitting core member with no tie; the
candidate pool and the fit loss follow bbsrc_opportunity.py and bbsrc_fit.py (loss on the full meeting, in
roster SD). It also reports the share of a meeting's scored members who were on the core page or in the Pool
of Experts (work_bbsrc/in/pool.csv, bbsrc_pool.py) before the due date. Run bbsrc_opportunity.py first.
Deadlines and the output folder come from bbsrc_dates.py.
Writes work_bbsrc/out_pub/opportunity_core_summary.txt and opportunity_core_by_application.parquet."""

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bbsrc_opportunity as bo  # noqa: E402  (reuses its pool and candidate test)

from bbsrc_dates import OUT, due_compact  # noqa: E402
from bbsrc_orgs import listed  # noqa: E402
from paths import IN_BBSRC as IN  # noqa: E402


def k(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


core = pd.read_csv(IN / "core.csv", dtype=str).fillna("")
core["nk"] = core["last"].map(k) + "|" + core["first"].map(k).str[:1]
snaps = {c: {d: set(g2["nk"]) for d, g2 in g.groupby("captured")} for c, g in core.groupby("committee")}

pool = pd.read_csv(IN / "pool.csv", dtype=str).fillna("")  # bbsrc_pool.py
pool["nk"] = pool["last"].map(k) + "|" + pool["first"].map(k).str[:1]
pool["f2"] = pool["first"].map(k).str[:2]
pool["okey"] = pool["organisation"].map(lambda x: bo.org_key(listed(x), bo.stop))  # as the roster lines
psnaps = {d: g for d, g in pool.groupby("captured")}


def in_pool(g, nk, f2, okey):
    """Surname and first initial agree, and so do the first two letters of the first name or the
    organization."""
    h = g[g["nk"] == nk]
    same = (h["f2"] == f2) | (h["okey"] == okey) | (h["f2"].str.len() < 2) | (len(f2) < 2)
    return bool(len(h) and same.any())


P = pd.read_parquet(OUT / "pairs.parquet")
A = pd.read_parquet(OUT / "price_by_application.parquet").set_index("app")
P = P[P["app"].isin(A.index) & P["sim"].notna()].copy()
pp = P["person"].str.split("|", expand=True)
P["nk"] = pp[1].map(k) + "|" + pp[2].map(k).str[:1]
P["f2"] = pp[2].map(k).str[:2]


def top3(x):
    return float(np.sort(x)[::-1][:3].mean()) if len(x) >= 3 else np.nan


rec = []
for app, X in P.groupby("app"):
    X = X.sort_values("sim", ascending=False)
    rd, com = X["round"].iat[0], X["committee"].iat[0]
    due = due_compact(rd)
    ds = sorted(snaps[com])
    b = [d for d in ds if d <= due]
    a = [d for d in ds if d > due]
    before = snaps[com][b[-1]] if b else set()
    both = before & snaps[com][a[0]] if a else set()
    tie = (X["inst"] | X["co"] | X["self"]).to_numpy()
    sim, ok = X["sim"].to_numpy(), X["okey"].to_numpy()
    pb, pa = [d for d in sorted(psnaps) if d <= due], [d for d in sorted(psnaps) if d > due]
    who = list(zip(X["nk"], X["f2"], X["okey"], strict=False))
    inp = np.array([in_pool(psnaps[pb[-1]], *w) for w in who]) if pb else np.zeros(len(X), bool)
    inn = np.array([in_pool(psnaps[pa[0]], *w) for w in who]) if pa else np.zeros(len(X), bool)
    inc = X["nk"].isin(before).to_numpy()
    t0 = int(np.flatnonzero(~tie)[0])
    vis = {
        "listed_before": (inc | inp).mean(),
        "listed_either": (inc | inp | inn).mean(),
        "core_share": inc.mean(),
        "target_listed_before": bool((inc | inp)[t0]),
        "target_listed_either": bool((inc | inp | inn)[t0]),
        "pool_gap_days": (pd.Timestamp(due) - pd.Timestamp(pb[-1])).days if pb else np.nan,
    }
    row = vis | {
        "app": app,
        "round": rd,
        "committee": com,
        "ri": bo.ridx[rd],
        "gap_days": (pd.Timestamp(due) - pd.Timestamp(b[-1])).days if b else np.nan,
    }
    for lab, S in (("before", before), ("both", both)):
        iscore = X["nk"].isin(S).to_numpy()
        el = ~tie & iscore
        row["n_core_" + lab] = int(iscore.sum())
        row["main_target_core_" + lab] = bool(iscore[np.flatnonzero(~tie)[0]])
        if not el.any():
            continue
        tg = int(np.flatnonzero(el)[0])
        row["rank_" + lab] = int((~tie)[: tg + 1].sum())  # rank of the core target among members with no tie
        row["opp_" + lab] = bo.has(app, com, bo.ridx[rd], ok[tg], True)
        rest = [o for i, o in enumerate(ok) if el[i]]
        rand = [bo.has(app, com, bo.ridx[rd], o, True) for o in rest]
        row["opp_rand_" + lab] = float(np.mean(rand)) if rest else np.nan
        gone = (ok == ok[tg]) if ok[tg] else (np.arange(len(sim)) == tg)
        loss = (top3(sim[~tie]) - top3(sim[~tie & ~gone])) / A.at[app, "roster_sd"]
        row["loss_" + lab], row["share_" + lab] = loss, loss / A.at[app, "margin"]
    rec.append(row)
D = pd.DataFrame(rec)
D.to_parquet(OUT / "opportunity_core_by_application.parquet", index=False)
L = [
    f"ranked applications {len(D)} | days from the last snapshot to the due date: "
    f"median {D['gap_days'].median():.0f}, p75 {D['gap_days'].quantile(0.75):.0f}"
]
for lab in ("before", "both"):
    d = D[D["opp_" + lab].notna()]
    L.append(
        f"[{lab}] applications with a core target {len(d)} | "
        f"scored core members per application: median {D['n_core_' + lab].median():.0f} | "
        f"main target is a core member {D['main_target_core_' + lab].mean():.1%} | "
        f"core target's rank among members with no tie: median {d['rank_' + lab].median():.0f}"
    )
    for cut, name in ((0, "all rounds"), (6, "from 2020RM1")):
        e = d[d["ri"] >= cut]
        L.append(
            f"   {name}: n {len(e)} | "
            f"core target has a candidate {e['opp_' + lab].astype(float).mean():.1%} | "
            f"random core member with no tie {e['opp_rand_' + lab].mean():.1%} | "
            f"fit loss median {e['loss_' + lab].median():.2f} roster SD, "
            f"{100 * e['share_' + lab].median():.0f}% of the fit advantage"
        )
L.append(
    f"members on the core or pool list: "
    f"last capture before the due date {D['listed_before'].mean():.1%}, "
    f"or the first after {D['listed_either'].mean():.1%} | core alone {D['core_share'].mean():.1%} | "
    f"main target listed: before {D['target_listed_before'].mean():.1%}, "
    f"either {D['target_listed_either'].mean():.1%} | "
    f"days from the last pool capture to the due date: median {D['pool_gap_days'].median():.0f}"
)
(OUT / "opportunity_core_summary.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
