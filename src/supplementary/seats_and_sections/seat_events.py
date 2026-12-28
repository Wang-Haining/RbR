"""Gains and losses of a standing seat: every change of an institution on a study section, its window, and the matched institutions.

    uv run python -I src/supplementary/seats_and_sections/seat_events.py

A gain is the institution's first standing seat on the section's rosters, or its first in more than three years, at least a year after the section's
first roster. A loss is its last standing seat, at least a year before the section's last roster, with no return within three years. For a gain, the
earlier period ends with the meeting of the first seat, and the later one lasts until a year after the last. For a loss, the earlier period runs from
the first seat to the last, and the later one starts a year after the last. Due dates decide the period. A window has two to six rounds before and
two to nine after, chosen to weigh most while at least three matched institutions remain. These have the closest number of investigators with an R01
or R37 award through the review group (five years before the window, at most ten, within 0.7 on the log scale). They are not recently listed at any
due date of a window for a gain, and at every due date for a loss. Writes tables/seat_events.parquet, tables/seat_controls.parquet and
seat_events.csv (counts)."""

# ruff: noqa: B007, B905, E731, F403, F405, I001

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import *
from collections import defaultdict

PRE, POST, MINR = 6, 9, 2  # rounds: at most six before, nine after, at least two complete ones on each side
KNN, CALIPER, MINC = (
    10,
    0.7,
    3,
)  # comparison institutions: the ten closest in strength, within 0.7 on the log scale, at least three
D1, Y1 = np.timedelta64(1, "D"), np.timedelta64(365, "D")
day = lambda s: s.to_numpy().astype("datetime64[D]")

a = pd.read_parquet(TABLES / "apps.parquet", columns=["project_num", "code", "due", "cyc", "cyc_year", "cid"])
a = a[a["cid"] != ""].copy()
G = groups()
rounds = [(y, c) for y in range(2013, 2026) for c in (2, 6, 10)]
RK = {q: i for i, q in enumerate(rounds)}
TK = np.array([np.datetime64(f"{y}-{c:02d}-05") for y, c in rounds])
a["k"] = [RK[(y, c)] for y, c in zip(a["cyc_year"], a["cyc"])]
a["d"] = day(a["due"])
cells = a.groupby(["code", "d"]).agg(n=("project_num", "size"), k=("k", "first")).reset_index()
assert a.groupby(["code", "d"])["k"].nunique().max() == 1
own = a.groupby(["code", "d", "cid"]).size()

r = pd.read_parquet(TABLES / "rosters.parquet")
r["d"] = day(r["date"])
st = r[~r["temp"]].copy()
known = (
    st[st["cid"] != ""]
    .groupby(["code", "person"])["cid"]
    .agg(lambda s: s.iloc[0] if s.nunique() == 1 else "")
)
blank = st["cid"] == ""
fill = pd.Series(
    [known.get((c, p), "") for c, p in zip(st.loc[blank, "code"], st.loc[blank, "person"])],
    index=st.index[blank],
    dtype=object,
)
n_blank = int(blank.sum())
st.loc[blank, "cid"] = fill
n_filled = int((fill != "").sum())
span = r.groupby("code")["d"].agg(["min", "max"])
s0, s1 = span["min"].to_dict(), span["max"].to_dict()
anyrole = {k: np.sort(v.unique()) for k, v in r[r["cid"] != ""].groupby(["code", "cid"])["d"]}
seat_p = {
    k: (v["d"].to_numpy(), v["cid"].to_numpy()) for k, v in st.sort_values("d").groupby(["code", "person"])
}
s = st[st["cid"] != ""].drop_duplicates(["code", "cid", "d"]).sort_values(["code", "cid", "d"])
seats = {k: v.to_numpy() for k, v in s.groupby(["code", "cid"])["d"]}
gap = s.groupby(["code", "cid"])["d"].diff().dt.days
s["spell"] = (gap.isna() | (gap > 365)).astype(int)
s["spell"] = s.groupby(["code", "cid"])["spell"].cumsum()
sp = (
    s.groupby(["code", "cid", "spell"])["d"]
    .agg(["min", "max"])
    .reset_index()
    .rename(columns={"min": "b", "max": "e"})
)
sp["prev"] = sp.groupby(["code", "cid"])["e"].shift(1)
sp["next"] = sp.groupby(["code", "cid"])["b"].shift(-1)

# strength in the field: investigators with an R01 or R37 record through the review group in the five years before the window
pos = pd.read_parquet(TABLES / "pos.parquet", columns=["pi_id", "when", "cid", "srg_key", "activity"])
pos = pos[pos["activity"].isin(["R01", "R37"])].copy()
pos["g"] = pos["srg_key"].map(G)
print(f"R01 and R37 records {len(pos)}, through a study section of the study {pos['g'].notna().mean():.3f}")
pos = pos.dropna(subset=["g"])
pos["d"] = day(pos["when"])
PG = {g: (v["d"].to_numpy(), v["cid"].to_numpy(), v["pi_id"].to_numpy()) for g, v in pos.groupby("g")}
_c = {}


def strength(g, t):
    if (g, t) not in _c:
        d, c, p = PG[g]
        m = (d < t) & (d >= t - 5 * Y1 - D1)
        _c[(g, t)] = pd.DataFrame({"c": c[m], "p": p[m]}).drop_duplicates().groupby("c").size()
    return _c[(g, t)]


cell_by = {
    c: (v["d"].to_numpy(), v["n"].to_numpy(), v["k"].to_numpy())
    for c, v in cells.sort_values("d").groupby("code")
}
PC = defaultdict(list)
for c_, p_ in seat_p:
    PC[c_].append(p_)
EV, CO = [], []
lost = defaultdict(int)
LM = {}
for c, (
    dd,
    nn,
    kk,
) in cell_by.items():  # whether an institution is recently listed at each due date of the section
    ids = [i for (c_, i) in seats if c_ == c]
    L = np.zeros((len(ids), len(dd)), bool)
    for m, i in enumerate(ids):
        v = seats[(c, i)]
        q = np.searchsorted(v, dd)  # seats before each due date
        L[m] = (q > 0) & (v[np.maximum(q - 1, 0)] >= dd - Y1)
    LM[c] = ({i: m for m, i in enumerate(ids)}, L)

for z in sp.itertuples():
    c, i, g = z.code, z.cid, G.get(z.code)
    if c not in cell_by or g not in PG:
        continue
    dd, nn, kk = cell_by[c]
    b, e = np.datetime64(z.b, "D"), np.datetime64(z.e, "D")
    where, L = LM[c]
    prev = np.datetime64(z.prev, "D") if pd.notna(z.prev) else None
    nxt = np.datetime64(z.next, "D") if pd.notna(z.next) else None
    for kind in ("entry", "exit"):
        if kind == "entry":
            if b < s0[c] + Y1 or (prev is not None and b - prev <= 3 * Y1):
                continue
            lost["entries"] += 1
            pre_all = (dd <= b) & (dd >= s0[c] + Y1)
            post_all = (dd > b) & (dd <= e + Y1)
            fade_all = np.zeros(len(dd), bool)
            if prev is not None:
                pre_all &= dd > prev + Y1
        else:
            if e > s1[c] - Y1 or (nxt is not None and nxt - e <= 3 * Y1):
                continue
            lost["exits"] += 1
            pre_all = (dd <= e) & (dd > b)
            fade_all = (dd > e) & (dd <= e + Y1)
            post_all = dd > e + Y1
            if nxt is not None:
                post_all &= dd <= nxt
        kp, kq = np.unique(kk[pre_all]), np.unique(kk[post_all])
        if len(kp) < MINR or len(kq) < MINR:
            lost[kind + ": fewer than two rounds on a side"] += 1
            continue
        kp, kq = kp[-PRE:], kq[:POST]
        x = strength(g, dd[pre_all & (kk >= kp[0])].min())  # dated at the first round of the longest window
        if i not in x.index:
            lost[kind + ": institution not at risk"] += 1
            continue
        ids = [j for j in x.index if j != i]
        gx = np.abs(np.log1p(x[ids].to_numpy()) - np.log1p(x[i]))
        near = gx <= CALIPER
        ids = [j for j, f in zip(ids, near) if f]
        gx = gx[near]
        if len(ids) < MINC:
            lost[kind + ": fewer than three institutions of like strength"] += 1
            continue
        Z = np.zeros((len(ids), len(dd)), bool)
        for m, j in enumerate(ids):
            if j in where:
                Z[m] = L[where[j]]
        best = None
        for np_ in range(len(kp), MINR - 1, -1):
            for nq in range(len(kq), MINR - 1, -1):
                pre, post = pre_all & (kk >= kp[-np_]), post_all & (kk <= kq[nq - 1])
                n0, n1 = nn[pre].sum(), nn[post].sum()
                h = n0 * n1 / (n0 + n1)
                if best is not None and h <= best[0]:
                    continue
                use = pre | post | fade_all
                ok = ~Z[:, use].any(1) if kind == "entry" else Z[:, use].all(1)
                if ok.sum() >= MINC:
                    best = (h, pre, post, use, ok)
        if best is None:
            lost[kind + ": fewer than three comparisons in any window"] += 1
            continue
        _, pre, post, use, ok = best
        idx = np.flatnonzero(ok)
        o = idx[np.argsort(gx[idx], kind="stable")[:KNN]]
        win = (b, b + D1) if kind == "entry" else (e, e + D1)
        ppl = [
            p
            for p in PC[c]
            if ((seat_p[(c, p)][1] == i) & (seat_p[(c, p)][0] >= win[0]) & (seat_p[(c, p)][0] < win[1])).any()
        ]
        moved = False
        for p in ppl:
            d_, c_ = seat_p[(c, p)]
            moved |= bool(
                (
                    (c_ != i)
                    & (c_ != "")
                    & ((d_ < b) & (d_ >= b - Y1) if kind == "entry" else (d_ > e) & (d_ <= e + Y1))
                ).any()
            )
        ar = anyrole.get((c, i), np.array([], dtype="datetime64[D]"))
        first, last = dd[use].min(), dd[use].max()
        other = (
            bool(((ar >= first - Y1) & (ar < b)).any())
            if kind == "entry"
            else bool(((ar > e) & (ar < last)).any())
        )
        n_ev = len(EV)
        EV.append(
            (
                n_ev,
                kind,
                c,
                i,
                g,
                b,
                e,
                first,
                dd[pre].max(),
                dd[post].min(),
                last,
                int(x[i]),
                int(ok.sum()),
                len(o),
                len(ppl),
                moved,
                not other,
                len(np.unique(kk[pre])),
                len(np.unique(kk[post])),
                int(nn[pre].sum()),
                int(nn[post].sum()),
            )
        )
        for m in o:
            CO.append((n_ev, ids[m]))

E = pd.DataFrame(
    EV,
    columns=[
        "ev",
        "kind",
        "code",
        "cid",
        "g",
        "b",
        "e",
        "first",
        "pre_end",
        "post_start",
        "last",
        "x",
        "pool",
        "controls",
        "people",
        "moved",
        "clean_role",
        "r_pre",
        "r_post",
        "n_pre",
        "n_post",
    ],
)
C = pd.DataFrame(CO, columns=["ev", "cid"])
E.to_parquet(TABLES / "seat_events.parquet", index=False)
C.to_parquet(TABLES / "seat_controls.parquet", index=False)
rows = [
    ("standing seats without a known institution", n_blank, ""),
    ("of them filled from the same person's other seats on the section", n_filled, ""),
]
rows += [(k, v, "") for k, v in sorted(lost.items())]
for kind, X in E.groupby("kind"):
    rows += [
        (f"{kind}: events used", len(X), ""),
        (f"{kind}: study sections", X["code"].nunique(), ""),
        (f"{kind}: lineage groups", X["g"].nunique(), f"effective {effective(X['g'].value_counts()):.1f}"),
        (f"{kind}: institutions", X["cid"].nunique(), f"effective {effective(X['cid'].value_counts()):.1f}"),
        (
            f"{kind}: median rounds before / after",
            f"{X['r_pre'].median():.0f} / {X['r_post'].median():.0f}",
            "",
        ),
        (
            f"{kind}: with six rounds before and nine after",
            int(((X["r_pre"] >= 6) & (X["r_post"] >= 9)).sum()),
            "",
        ),
        (f"{kind}: with three before and six after", int(((X["r_pre"] >= 3) & (X["r_post"] >= 6)).sum()), ""),
        (f"{kind}: the member moved between institutions with the seat", int(X["moved"].sum()), ""),
        (
            f"{kind}: nobody from the institution in any other role in the window",
            int(X["clean_role"].sum()),
            "",
        ),
        (
            f"{kind}: median strength of the institution, investigators in the group",
            float(X["x"].median()),
            "",
        ),
        (f"{kind}: median number of comparisons available", float(X["pool"].median()), ""),
    ]
R = pd.DataFrame(rows, columns=["item", "value", "note"])
R.to_csv(RESULTS / "seat_events.csv", index=False)
print(R.to_string())
