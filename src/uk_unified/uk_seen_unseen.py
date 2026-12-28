"""UK use test at the meeting only: listed members against new members, no member from outside the meeting.

    uv run python -I src/uk_unified/uk_seen_unseen.py <units.parquet> <out.csv>
        [--strict <uk_use_unified.py> [--org]] [--rows <rows.parquet>]

Units of uk_use_unified.py, meeting comparison, main exclusion (no named or any-size paper with an applicant
elsewhere). Listed members sat at the meeting and on a recent attendance list (BBSRC) or the board page in
the year before the deadline (MRC); new members sat at the meeting without that. Off-roster rows are dropped,
so the listed and new rows are the same whichever off-roster rule built the table. Model as fit() of
uk_use_unified.py: application fixed effects, listed x band with new as the reference, band terms, size and
paper-count fifths per funder (cut on the listed and new units), 2,000 resamples of meetings, seed 42.
The difference in the top band is also given as a percentage of the observed rate at listed organizations, which
is estimated again in every resample (pct, pct_lo, pct_hi; Fig. 4c). A row has none when some resample holds no
listed organization with an event.

With --strict, a new organization stays only when none of its new members could have been seen before the
deadline: at BBSRC no attendance list of the committee from two rounds before the meeting or earlier (the
round just before meets around the deadline and, as in the listed definition, does not count as seen) and no
appearance on the core-member page on or before the deadline; at MRC no appearance on the board page before
the deadline. Organizations with a member who fails are dropped, as members with an older appearance are
neither clearly visible nor unseen. With --org as well, a new organization must also have no other member,
absent from the meeting, who could be seen in the windows of the listed definition (visible_elsewhere).
The data tables of uk_use_unified.py (attendance, page captures) are read from the file named after --strict.

With --rows, the units that enter the fits are stored without the names of their members. Given that table as
<units.parquet>, the script returns the same estimates without --strict.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED, DRAWS = 42, 2000
BANDS = ["1-3", "4-10", "11+", "unscored"]
KEPT = ["comparison", "arm", "ex_name", "ex_any", "funder", "app", "meeting", "band", "size", "n_prof"]
KEPT += ["coi", "any", "collab"]


def fifths(v: pd.Series) -> pd.Series:
    """As uk_use_unified.py: class 0 for the value 0; the positive values in fifths cut on values."""
    pos = v[v > 0]
    if not len(pos):
        return pd.Series(0, index=v.index)
    edges = np.unique(np.quantile(pos, [0.2, 0.4, 0.6, 0.8], method="higher"))
    return pd.Series(np.where(v > 0, 1 + np.searchsorted(edges, v, side="left"), 0), index=v.index)


def fit(D: pd.DataFrame, y: str) -> dict:
    D = D[
        D.groupby("app")["arm"].transform(lambda s: (s == "listed").any() and (s == "new").any())
    ].reset_index(drop=True)
    cols = {f"listed:{b}": ((D["arm"] == "listed") & (D["band"] == b)).values for b in BANDS}
    cols.update({f"band:{b}": (D["band"] == b).values for b in BANDS[1:]})
    for fu in sorted(D["funder"].unique()):
        for col in ("size5", "pf5"):
            for j in sorted(D.loc[D["funder"] == fu, col].unique())[1:]:
                cols[f"{fu}:{col}:{j}"] = ((D["funder"] == fu) & (D[col] == j)).values
    g = D["app"].astype("category").cat.codes.values
    m = D["meeting"].astype("category").cat.codes.values
    nm = int(m.max()) + 1
    Wt = np.random.default_rng(SEED).multinomial(nm, np.full(nm, 1 / nm), size=DRAWS).astype(float)

    def sweep(v: np.ndarray) -> np.ndarray:
        v = v.astype(float)
        return v - (np.bincount(g, weights=v) / np.bincount(g))[g]

    names = list(cols)
    X = np.column_stack([sweep(c) for c in cols.values()])
    keep = X.std(0) > 1e-9
    X, names = X[:, keep], [n for n, k in zip(names, keep, strict=True) if k]
    XX = np.zeros((nm, X.shape[1], X.shape[1]))
    np.add.at(XX, m, X[:, :, None] * X[:, None, :])
    rc = np.finfo(float).eps * X.shape[1]
    inv0 = np.linalg.pinv(XX.sum(0), rcond=rc, hermitian=True)
    invb = np.linalg.pinv(np.tensordot(Wt, XX, 1), rcond=rc, hermitian=True)
    yd = sweep(D[y].values)
    Xy = np.zeros((nm, X.shape[1]))
    np.add.at(Xy, m, X * yd[:, None])
    b = inv0 @ Xy.sum(0)
    bb = np.einsum("bij,bj->bi", invb, Wt @ Xy)
    top = D["band"] == "1-3"
    lt, nt = top & (D["arm"] == "listed"), top & (D["arm"] == "new")
    out = dict(
        outcome=y, apps=D["app"].nunique(), meetings=nm, units=len(D),
        listed_top=f"{int(D.loc[lt, y].sum())}/{int(lt.sum())}",
        new_top=f"{int(D.loc[nt, y].sum())}/{int(nt.sum())}",
    )  # fmt: skip
    if "listed:1-3" not in names:
        return dict(out, note="listed x top band not identified")
    i = names.index("listed:1-3")
    out.update(
        per_1000=1000 * b[i], lo=1000 * np.percentile(bb[:, i], 2.5), hi=1000 * np.percentile(bb[:, i], 97.5)
    )
    # listed organizations of the top band and those with an event, by meeting
    n1, k1 = np.bincount(m, lt, nm), np.bincount(m, lt * D[y].to_numpy(float), nm)
    if (Wt @ k1 > 0).all():
        rel = 100 * bb[:, i] / ((Wt @ k1) / (Wt @ n1))
        pct_lo, pct_hi = np.percentile(rel, [2.5, 97.5])
        out.update(pct=100 * b[i] / (k1.sum() / n1.sum()), pct_lo=pct_lo, pct_hi=pct_hi)
    if "listed:11+" in names:
        j = names.index("listed:11+")
        d = bb[:, i] - bb[:, j]
        out.update(
            net11=1000 * (b[i] - b[j]),
            net11_lo=1000 * np.percentile(d, 2.5),
            net11_hi=1000 * np.percentile(d, 97.5),
        )
    return out


def tables(src: Path) -> dict:
    """The data tables of uk_use_unified.py (attendance, page captures, MRC lists), without building units."""
    ns = {"__file__": str(src), "__name__": "uk_strict"}
    exec(compile(src.read_text().split("APPS = []")[0], str(src), "exec"), ns)
    return ns


def unseen_only(D: pd.DataFrame, ns: dict) -> pd.DataFrame:
    """Keep listed organizations and the new ones none of whose new members was seen before the deadline."""
    ridx, att, core, mpage = ns["RIDX"], ns["ATT"], ns["CORE"], ns["MPAGE"]
    keep = []
    for r in D.itertuples():
        if r.arm != "new":
            keep.append(True)
            continue
        com, due = r.committee.split(":", 1)[1], pd.Timestamp(r.due)
        seen = False
        for k, *_ in json.loads(r.members):
            if r.funder == "BBSRC":
                i = ridx[r.round]
                seen |= any(j <= i - 2 for j in att.get((com, k), ())) or any(
                    d <= due for d in core[com].on.get(k, {})
                )
            else:
                seen |= any(d < due for d in mpage[com].on.get(k, {}))
        keep.append(not seen)
    return D[np.array(keep)]


def visible_elsewhere(D: pd.DataFrame, ns: dict) -> np.ndarray:
    """Whether another member of the organization, absent from the meeting, could be seen before the deadline
    in the windows of the listed definition: at BBSRC on an attendance list of rounds i-4 to i-2 or on a
    capture of the core-member page in the year to the deadline; at MRC on a capture of the board page in
    that year."""
    sat, core, mpage, ridx = ns["SAT"], ns["CORE"], ns["MPAGE"], ns["RIDX"]
    year, vis = pd.Timedelta(days=365), {}
    out = []
    for r in D.itertuples():
        com, due = r.committee.split(":", 1)[1], pd.Timestamp(r.due)
        key = (r.funder, com, r.round)
        if key not in vis:
            v: set = set()
            if r.funder == "BBSRC":
                i = ridx[r.round]
                here = sat.get((com, i), {})
                for j in range(i - 4, i - 1):
                    v |= {o for k, os in sat.get((com, j), {}).items() if k not in here for o in os}
                page, hi_ok = core[com], (lambda d, due=due: d <= due)
            else:
                here = ns["mrc_meeting"](com, pd.Timestamp(r.meet)) or {}
                page, hi_ok = mpage[com], (lambda d, due=due: d < due)
            for k, ds in page.on.items():
                if k not in here:
                    v |= {o for d, os in ds.items() if d >= due - year and hi_ok(d) for o in os}
            vis[key] = v
        out.append(r.org in vis[key])
    return np.array(out, dtype=bool)


if __name__ == "__main__":
    U = pd.read_parquet(sys.argv[1])
    D = U[
        (U["comparison"] == "meeting") & U["arm"].isin(["listed", "new"]) & ~U["ex_name"] & ~U["ex_any"]
    ].copy()
    if "--strict" in sys.argv:
        n0 = D.groupby(["funder", "arm"]).size()
        ns = tables(Path(sys.argv[sys.argv.index("--strict") + 1]))
        D = unseen_only(D, ns)
        if "--org" in sys.argv:
            D = D[(D["arm"] != "new") | ~visible_elsewhere(D, ns)]
        print(
            "units before and after the strict rule\n"
            + pd.concat(
                [n0, D.groupby(["funder", "arm"]).size()], axis=1, keys=["before", "after"]
            ).to_string()
        )
    if "--rows" in sys.argv:
        D[KEPT].to_parquet(sys.argv[sys.argv.index("--rows") + 1], index=False)
    D["size5"] = D.groupby("funder")["size"].transform(fifths)
    D["pf5"] = D.groupby("funder")["n_prof"].transform(fifths)
    rows = []
    for fu, S in [("BBSRC", D[D["funder"] == "BBSRC"]), ("MRC", D[D["funder"] == "MRC"]), ("pooled", D)]:
        for y in ("coi", "any", "collab"):
            rows.append(dict(funder=fu, **fit(S, y)))
    out = pd.DataFrame(rows)
    print(out.round(1).to_string(index=False))
    out.round(3).to_csv(sys.argv[2], index=False)
