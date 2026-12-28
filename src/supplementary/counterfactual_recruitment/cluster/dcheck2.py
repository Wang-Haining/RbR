"""Minimum panel, from roster structure and the availability of stored half scores only. No fit value is compared and no loss is computed.

A reviewer counts in a split when both half scores of that split exist (five papers a half, as panelfit_nih.py: slots 2 and 3). The eligible set
is taken at its smallest (no tie to the retained team, and not at the observed co-PI's unit), so 'left after the largest institution is set
aside' bounds every member of every comparable set from below. Printed: aggregates only.

    uv run python -I dcheck2.py   ->  tab/panel3.parquet"""
import numpy as np, pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import F, T
O = f"{F}/work/out/supplementary/outside_co_pis"
I = pd.read_parquet(f"{O}/common_team_index.parquet", columns=["project_num", "person", "kind", "el", "temp", "cid", "act", "n_papers", "home_tie"])
S = np.load(f"{O}/common_team_scores.npy", mmap_mode="r")
A = pd.read_parquet(f"{T}/tab/apps.parquet", columns=["project_num", "copi_npap", "copi_linked", "n_listed"])
keep = I.project_num.isin(set(A.project_num)).values
I = I[keep].reset_index(drop=True)
X = np.isfinite(np.asarray(S[keep])[:, 2:4, :])          # pairs x 2 halves x 20 splits
both = X.all(1)                                          # both halves, by split
print("pairs", len(I), "| reviewers with at least 10 papers", int((I.n_papers >= 10).sum()), "| with both half scores in every split", int(both.all(1).sum()), "| in no split", int((~both.any(1)).sum()))
grp = np.where(I.cid.fillna("").values != "", I.cid.fillna("").values, "|" + I.person.astype(str).values)
gid = pd.factorize(grp)[0]
el = I.el.values.astype(bool) & ~I.act.values.astype(bool) & ~((I.kind.values == "due") & I.home_tie.fillna(False).values.astype(bool))
print("eligible pairs counted", int(el.sum()))
tmp = I.temp.values.astype(bool)
rows = []
for (p, kind), ix in I.groupby(["project_num", "kind"]).indices.items():
    g, e, t = gid[ix], el[ix], tmp[ix]
    if kind == "meet":
        masks = [(both[ix, j] & ~t, both[ix, j] & ~t & e) for j in range(20)]
    else:
        masks = [(X[ix, a, j] & ~t, X[ix, a, j] & ~t & e) for j in range(20) for a in (0, 1)]
    n_st = np.array([m0.sum() for m0, _ in masks])
    n_el = np.array([m1.sum() for _, m1 in masks])
    mx = np.array([np.bincount(g[m1]).max() if m1.any() else 0 for _, m1 in masks])
    left = n_el - mx
    rows.append((p, kind, len(masks), int(np.median(n_st)), int(n_st.min()), int(np.median(n_el)), int(left.min()), int(np.median(left)), int(((n_st >= 5) & (left >= 3)).sum()), int((left >= 3).sum()), int(mx.max())))
D = pd.DataFrame(rows, columns=["project_num", "kind", "n_splits", "st_median", "st_min", "el_median", "left_min", "left_median", "splits_ok", "splits_left3", "largest"])
for kind, d in D.groupby("kind"):
    q = lambda s: [int(v) for v in np.quantile(s, [.05, .25, .5, .75, .95])]
    print(f"\n{kind}: applications {len(d)} | splits per application {int(d.n_splits.iloc[0])}")
    print("  standing reviewers with half scores (median over splits): quantiles", q(d.st_median), "| eligible among them", q(d.el_median), "| largest single institution among the eligible, max", int(d.largest.max()))
    print("  left after the largest institution is set aside, minimum over splits: <3:", int((d.left_min < 3).sum()), "| 3-5:", int(d.left_min.between(3, 5).sum()), "| 6-9:", int(d.left_min.between(6, 9).sum()), "| >=10:", int((d.left_min >= 10).sum()))
    print("  applications by the number of splits that meet the condition (at least five standing reviewers with half scores and at least three left): all", int((d.splits_ok == d.n_splits).sum()),
          "| some", int(((d.splits_ok > 0) & (d.splits_ok < d.n_splits)).sum()), "| none", int((d.splits_ok == 0).sum()), "| at least three left in all splits", int((d.splits_left3 == d.n_splits).sum()))
W = D.pivot(index="project_num", columns="kind", values=["splits_ok", "n_splits", "left_min"])
has = W[("n_splits", "due")].notna() & W[("n_splits", "meet")].notna()
allok = has & (W[("splits_ok", "due")] == W[("n_splits", "due")]) & (W[("splits_ok", "meet")] == W[("n_splits", "meet")])
anyok = has & (W[("splits_ok", "due")] > 0) & (W[("splits_ok", "meet")] > 0)
print("\napplications with both rosters:", int(has.sum()), "| condition met in every split on both:", int(allok.sum()), "| in at least one split on both:", int(anyok.sum()), "| in none on one of them:", int((has & ~anyok).sum()))
out = pd.DataFrame({"project_num": W.index, "has": has.values, "ok3": allok.values, "ok3_any": anyok.values})
A = A.merge(out, on="project_num", how="left").fillna({"has": False, "ok3": False, "ok3_any": False})
base = A.copi_linked & (A.copi_npap >= 5) & (A.copi_npap <= 300)
print("co-PI linked with 5 to 300 papers:", int(base.sum()), "| and both rosters:", int((base & A.has).sum()), "| and the condition in every split:", int((base & A.ok3).sum()), "| in at least one split:", int((base & A.ok3_any).sum()))
A[["project_num", "ok3", "has", "ok3_any"]].to_parquet(f"{T}/tab/panel3.parquet", index=False)
