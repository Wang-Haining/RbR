"""What else changed around the seat: awards, papers and listing of the institution before and after, against its matched institutions.

For every change and round of its window: investigators of the institution with an R01 or R37 award record through the review group in the year
before the due date; its papers in the calendar year before; and, as a check on the design, whether the institution was recently listed. Same windows,
matched institutions and weights as seat_estimate.py. Writes seat_context.csv."""

# ruff: noqa: B023, B905, E731, F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seat_lib import *

W0 = windows()
G = groups()
W0["k"] = A["round"].to_numpy()[W0["row"]]
DATE = {k: t for k, t in _TK} if "_TK" in globals() else None
if DATE is None:
    DATE = {
        3 * y + k: np.datetime64(f"{y}-{c:02d}-05")
        for y in range(2012, 2028)
        for k, c in enumerate((2, 6, 10))
    }
pos = pd.read_parquet(TABLES / "pos.parquet", columns=["pi_id", "when", "cid", "srg_key", "activity"])
pos = pos[pos["activity"].isin(["R01", "R37"]) & pos["cid"].isin(IX)].copy()
pos["g"] = pos["srg_key"].map(G)
pos = pos.dropna(subset=["g"])
pos["d"] = day(pos["when"])
ks = sorted(W0["k"].unique())
PI = {}
for g, v in pos.groupby("g"):
    d, c, p = v["d"].to_numpy().astype("datetime64[D]"), v["cid"].map(IX).to_numpy(), v["pi_id"].to_numpy()
    for k in ks:
        m = (d < DATE[k]) & (d >= DATE[k] - Y1)
        u = pd.DataFrame({"c": c[m], "p": p[m]}).drop_duplicates()
        PI[(g, k)] = np.bincount(u["c"], minlength=len(IDS)).astype(float)
ip = pd.read_parquet(TABLES / "inst_papers.parquet")
ip = ip[ip["cid"].isin(IX)]
PY = {}
for y, v in ip.groupby("y"):
    b = np.zeros(len(IDS))
    np.add.at(b, v["cid"].map(IX).to_numpy(), v["n"].to_numpy(float))
    PY[int(y)] = b
zero = np.zeros(len(IDS))
cells = W0.groupby(["ev", "side", "k"]).size().rename("n").reset_index()
cells = cells[cells["side"] != "fading"]
ev = E.set_index("ev")
ci, gi = ev["cid"].map(IX).to_dict(), ev["g"].to_dict()
CJ = {e: np.array([IX[x] for x in v]) for e, v in CTL.items()}
rec = {c: np.zeros(len(cells)) for c in ("pi", "pi_c", "pa", "pa_c")}
for n, (e, k) in enumerate(zip(cells["ev"], cells["k"])):
    a, b = PI.get((gi[e], k), zero), PY.get(k // 3 - 1, zero)
    j = CJ[e]
    rec["pi"][n], rec["pi_c"][n], rec["pa"][n], rec["pa_c"][n] = (
        a[ci[e]],
        a[j].mean(),
        np.log1p(b[ci[e]]),
        np.log1p(b[j]).mean(),
    )
cells = cells.assign(**rec)
Z = {
    c: cells.assign(v=cells[c] * cells["n"]).groupby(["ev", "side"])["v"].sum().unstack()
    / cells.groupby(["ev", "side"])["n"].sum().unstack()
    for c in rec
}
out = []
H = per_event(counts(W0, matrix(co_pis())))[["w", "g", "cid", "code", "kind"]]
for name, a, b, unit in (
    (
        "investigators with an R01 or R37 through the lineage group in the year before",
        "pi",
        "pi_c",
        "investigators",
    ),
    ("log(1 + papers) of the institution in the calendar year before", "pa", "pa_c", "log points"),
):
    for kind in ("entry", "exit"):
        R = H[H["kind"] == kind].copy()
        for c in (a, b):
            R[c + "0"], R[c + "1"] = Z[c]["before"].reindex(R.index), Z[c]["after"].reindex(R.index)
        R = R.dropna()
        R["d"] = (R[a + "1"] - R[b + "1"]) - (R[a + "0"] - R[b + "0"])
        th, bs = boot(R)
        se, lo, hi, _ = twoway(R)
        m = lambda c: float(np.average(R[c], weights=R["w"]))
        out.append(
            {
                "change": kind,
                "measure": name,
                "unit": unit,
                "events": len(R),
                "before": m(a + "0"),
                "after": m(a + "1"),
                "comparison_before": m(b + "0"),
                "comparison_after": m(b + "1"),
                "difference": th,
                "lo": interval(bs)[0],
                "hi": interval(bs)[1],
                "two_way_lo": lo,
                "two_way_hi": hi,
            }
        )
R = pd.DataFrame(out)
R.to_csv(RESULTS / "seat_context.csv", index=False)
print(R.assign(measure=R["measure"].str[:40]).round(3).to_string())
