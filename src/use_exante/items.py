"""Sample flow and the further numbers of the two tests: raw rates, wider bands, a stricter review cycle, earlier ties of the contact PI.

    uv run python -I src/use_exante/items.py        # after all_funded.py

Every number is computed for both tests with the same code. Writes flow.csv (sample flow of the test by earlier rosters) and items.csv
to results/nih/use_exante/."""

# ruff: noqa: E731

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import KEEP_IN as KEEP  # noqa: E402
from shared import RESULTS as RES  # noqa: E402
from shared import UN, WORK, M  # noqa: E402

T = UN["load"]()
A = T["apps"]
main_all, due_all = (pd.read_parquet(UN["UNITS"] / f"{k}.parquet") for k in ("main", "due"))
main, due = M.compared(main_all), M.compared(due_all)
rows = []


def put(item: str, place: str, quantity: str, a=None, b=None, a_n: str = "", b_n: str = "") -> None:
    """a, b: number, or (estimate, lo, hi)."""
    f = lambda v: (np.nan,) * 3 if v is None else (tuple(v) if isinstance(v, tuple) else (v, np.nan, np.nan))
    x, y = f(a), f(b)
    n = ("", ", lower", ", upper")
    rows.append(
        {"item": item.split(" ", 1)[1], "quantity": quantity}
        | {f"by earlier rosters{k}": v for k, v in zip(n, y, strict=True)}
        | {"by earlier rosters, sample": b_n}
        | {f"by attendance{k}": v for k, v in zip(n, x, strict=True)}
        | {"by attendance, sample": a_n}
    )


def est(F: dict, term: str = "on:1-3") -> tuple:
    u = M.per_unit(F, term)
    return u["estimate"], u["lo"], u["hi"]


def agree(name: str, got, other) -> None:
    """Stops unless build/strategic_full.py, which runs the comparison by attendance on its own, gives the same numbers."""
    a, b = (np.atleast_1d(np.asarray(v, float)) for v in (got, other))
    print(f"{name}: {a.round(4).tolist()}, build/strategic_full.py {b.round(4).tolist()}", flush=True)
    assert np.allclose(a, b, rtol=0, atol=1e-6), name


def sample(D: pd.DataFrame) -> str:
    return f"{D['project_num'].nunique():,} applications, {D['code'].nunique()} study sections"


F, G = M.fit(main), M.fit(due, arms=("on",))
RUN = WORK / "out" / "open" / "strategic_B_past_school"
_t = pd.read_csv(RUN / "use_test.csv").set_index("term").loc["on:1-3"]
agree("adjusted excess by attendance", est(F), _t[["beta_per_1000", "lo", "hi"]])

# ---- 1 and 8. sample flow
V = T["members_due"].merge(A[["project_num", "due", "outside"]], on="project_num")
listed = V[V["vis"]].groupby("project_num")
A = A.assign(
    n_listed=A["project_num"].map(listed.size()).fillna(0).astype(int),
    n_scored=A["project_num"].map(listed["sim"].apply(lambda s: int(s.notna().sum()))).fillna(0).astype(int),
)
allu = pd.read_parquet(KEEP / "due_all_funded.parquet")
comp_all = M.compared(allu)
flow = []
for lab, X, U, C in (
    ("all funded applications", A, allu, comp_all),
    ("with an outside co-PI", A[A["outside"]], due_all, due),
):
    have = X["project_num"].isin(set(U["project_num"]))
    on, off = set(U.loc[U["unit"] == "on", "project_num"]), set(U.loc[U["unit"] == "off", "project_num"])
    late = pd.to_datetime(X["sec_first_roster"]) >= pd.to_datetime(X["due"])
    none, few = X["n_listed"] == 0, (X["n_listed"] > 0) & (X["n_scored"] < 5)
    steps = [
        ("meetings of January 2017 to April 2026, applicant institution linked to the rosters", len(X)),
        ("no standing reviewer on the rosters of the year before the due date", int(none.sum())),
        (
            "   of them, the first roster of the study section is dated on or after the due date",
            int((none & late).sum()),
        ),
        ("fewer than five of those reviewers have a fit score", int(few.sum())),
        ("ranked on the earlier rosters", int((X["n_scored"] >= 5).sum())),
        ("   of them, no institution in either group", int(((X["n_scored"] >= 5) & ~have).sum())),
        ("with a listed or an off-roster institution", int(have.sum())),
        ("   listed institutions only", len(on - off)),
        ("   off-roster institutions only", len(off - on)),
        ("compared: both", C["project_num"].nunique()),
        ("   study sections", C["code"].nunique()),
        ("   application-institution pairs", len(C)),
        ("   listed institutions, unscored ones included", int((C["unit"] == "on").sum())),
        ("   off-roster institutions, unscored ones included", int((C["unit"] == "off").sum())),
    ]
    assert steps[4][1] + steps[1][1] + steps[3][1] == len(X) and len(on & off) == steps[9][1]
    flow += [{"sample": lab, "step": s, "n": n} for s, n in steps]
flow = [
    {"sample": "all funded applications", "step": s, "n": n}
    for s, n in (
        ("applications of the study", 48852),
        ("   meeting before January 2017: fewer than three years of rosters before it", 11822),
        ("   meeting January 2017 to April 2026", 37030),
        ("   applicant institution not linked to the rosters", 1479),
    )
] + flow
assert 48852 - 11822 == 37030 and len(A) == 37030 - 1479
pd.DataFrame(flow).to_csv(RES / "flow.csv", index=False)
print(pd.DataFrame(flow).to_string(index=False))

# ---- 2. the stricter agreement of the review cycle, all funded applications
Cy = pd.read_parquet(WORK / "out" / "supplementary" / "review_cycle" / "cycles.parquet")
N = pd.read_parquet(WORK / "out" / "supplementary" / "review_cycle" / "strict.parquet")
Cy = Cy.merge(N, on="project_num", how="left")
same = Cy["by_dates"] == Cy["by_number"]
ids = set(Cy.loc[same & (Cy["rule"] == Cy["num"]) & (Cy["num"] == Cy["interval"]), "project_num"])
sa = M.compared(pd.read_parquet(WORK / "out" / "open" / "strategic_B_all_past_school" / "units.parquet"))
for lab, Da, Db in (
    ("applications with an outside co-PI", main, due),
    ("all funded applications", sa, comp_all),
):
    x, y = Da[Da["project_num"].isin(ids)], Db[Db["project_num"].isin(ids)]
    Fx, Fy = M.fit(x), M.fit(y, arms=("on",))
    put(
        "2 stricter agreement of the review cycle",
        "806-807",
        f"adjusted excess per 1,000 institutions, {lab}",
        est(Fx),
        est(Fy),
        sample(x),
        sample(y),
    )

# ---- 3. raw rates in every application with an outside co-PI that contributes institutions
for t, U in (("A", main_all), ("B", due_all)):
    x = U[U["unit"] == "on"]
    r = {
        b: (int(g["hit"].sum()), len(g), g.loc[g["hit"], "project_num"].nunique())
        for b, g in x.groupby("band")
    }
    on, off = set(x["project_num"]), set(U.loc[U["unit"] == "off", "project_num"])
    z = x[x["project_num"].isin(on - off) & (x["band"] == "1-3")]
    lack = M.compared(U)
    lack = lack[(lack["unit"] == "on") & (lack["band"] == "unscored") & lack["hit"]]
    out = {
        "r": r,
        "n": U["project_num"].nunique(),
        "only": len(on - off),
        "only_hits": int(z["hit"].sum()),
        "only_n": len(z),
        "unscored": lack["project_num"].nunique(),
    }
    if t == "A":
        ra = out
    else:
        rb = out
print("A", ra)
print("B", rb)
_h = pd.read_csv(RUN / "hit_rates.csv").query("unit == 'on'").set_index("band")
agree(
    "listed institutions by attendance, hosting a co-PI and all",
    [ra["r"][b][i] for b in ("1-3", "4-10", "11+") for i in (0, 1)],
    [_h.loc[b, c] for b in ("1-3", "4-10", "11+") for c in ("sum", "size")],
)
sa_, sb_ = (
    f"{ra['n']:,} applications with institutions in the test",
    f"{rb['n']:,} applications with institutions in the test",
)
for b in ("1-3", "4-10", "11+"):
    put(
        "3 all applications with an outside co-PI",
        "955",
        f"listed institutions, ranks {b}: hosting a co-PI",
        ra["r"][b][0],
        rb["r"][b][0],
        f"of {ra['r'][b][1]:,}; {sa_}",
        f"of {rb['r'][b][1]:,}; {sb_}",
    )
    put(
        "3 all applications with an outside co-PI",
        "955",
        f"   per 1,000, ranks {b}",
        1000 * ra["r"][b][0] / ra["r"][b][1],
        1000 * rb["r"][b][0] / rb["r"][b][1],
    )
put(
    "3 all applications with an outside co-PI",
    "955",
    "distinct applications behind the top-band hits",
    ra["r"]["1-3"][2],
    rb["r"]["1-3"][2],
)
n_out = int(A["outside"].sum())
put(
    "3 all applications with an outside co-PI",
    "956",
    "applications with listed but no off-roster institutions",
    ra["only"],
    rb["only"],
)
put(
    "3 all applications with an outside co-PI",
    "956",
    "   their top-band listed institutions hosting a co-PI",
    ra["only_hits"],
    rb["only_hits"],
    f"of {ra['only_n']:,}",
    f"of {rb['only_n']:,}",
)
put(
    "3 all applications with an outside co-PI",
    "956",
    "   per 1,000",
    1000 * ra["only_hits"] / ra["only_n"],
    1000 * rb["only_hits"] / rb["only_n"],
)


def host_unranked(U: pd.DataFrame) -> int:
    """Applications with a co-PI at a listed institution whose listed reviewers have no fit score, without a co-PI in the top band."""
    x = U[(U["unit"] == "on") & U["hit"]]
    return len(
        set(x.loc[x["band"] == "unscored", "project_num"]) - set(x.loc[x["band"] == "1-3", "project_num"])
    )


put(
    "3 all applications with an outside co-PI",
    "958",
    "applications whose co-PI's listed institution has no scored reviewer",
    host_unranked(main_all),
    host_unranked(due_all),
    sa_,
    sb_,
)

# institutions with a co-PI that another reviewer's tie leaves out although an untied listed reviewer of the unit is in the top band
seen = {}
_build = UN["build"]


def catch(M_, A_, C_, blocked, copi):
    seen["x"] = (M_, A_, C_, copi)
    return _build(M_, A_, C_, blocked, copi)


def left_out(make) -> int:
    UN["build"] = catch
    try:
        make(T)
    finally:
        UN["build"] = _build
    M_, A_, C_, (cs, cm) = seen["x"]
    m = M_.merge(A_[["project_num", "cid"]].rename(columns={"cid": "cid_app"}), on="project_num")
    m = UN["by_school"](m[(m["cid"] != "") & (m["cid"] != m["cid_app"])].sort_values("ord"), "st", "mk")
    m = m[m.groupby(["project_num", "cid"])["tied"].transform("any")]
    m = m[(m["kind"] == "on") & ~m["tied"] & (m["rank_eq"] <= 3)]
    co = {k: list(zip(v[cs], v[cm], strict=True)) for k, v in C_.groupby(["project_num", "cid"])}
    hit = [
        (p, c) in co and (not mu or not u or any(st < 2 or (k & u) for st, k in co[(p, c)]))
        for p, c, mu, u in zip(m["project_num"], m["cid"], m["multi"], m["um"], strict=True)
    ]
    return m.loc[hit, "project_num"].nunique()


lo_ = (left_out(UN["main_units"]), left_out(UN["due_units"]))
put(
    "3 all applications with an outside co-PI",
    "958",
    "applications whose co-PI's top-band institution is left out for another reviewer's tie",
    *lo_,
    sa_,
    sb_,
)

# ---- 5. wider top bands and the net of ranks 11 and below


def bands(D: pd.DataFrame, top: int, arms: tuple) -> dict:
    b = np.where(
        D["rank_eq"].isna(),
        "unscored",
        np.where(D["rank_eq"] <= top, "1-3", np.where(D["rank_eq"] <= 10, "4-10", "11+")),
    )
    use = [x for x in M.BANDS if (b == x).any()]
    return M.fit(D.assign(band=b), arms=arms, bands=use)


for top in (3, 5, 10):
    x, y = bands(main, top, ("on", "unseen")), bands(due, top, ("on",))
    if top == 3:
        agree("ranks 1 to 3 by attendance", est(x), est(F))
    put(
        "5 wider top bands",
        "976",
        f"adjusted excess per 1,000 institutions, ranks 1 to {top}",
        est(x),
        est(y),
        sample(main),
        sample(due),
    )
    put(
        "5 wider top bands",
        "976",
        f"   listed institutions in ranks 1 to {top}",
        x["top_on"][1],
        y["top_on"][1],
        f"of {x['top_on'][0]:,}; off-roster {x['top_off'][1]} of {x['top_off'][0]:,}",
        f"of {y['top_on'][0]:,}; off-roster {y['top_off'][1]} of {y['top_off'][0]:,}",
    )
for H_, t in ((F, "A"), (G, "B")):
    i, j = H_["names"].index("on:1-3"), H_["names"].index("on:11+")
    u = M.summary(H_["beta"][i] - H_["beta"][j], H_["bb"][:, i] - H_["bb"][:, j])
    net = (u["estimate"], u["lo"], u["hi"])
    if t == "A":
        na = net
put(
    "5 net of ranks 11 and below",
    "977",
    "ranks 1 to 3 minus ranks 11 and below, per 1,000 institutions",
    na,
    net,
    sample(main),
    sample(due),
)

# ---- 4. earlier ties of the contact PI, and an earlier co-PI at the institution
P = pd.read_parquet(UN["UNITS"] / "pairs_prior.parquet").drop_duplicates(["project_num", "cid"])


def with_tie(D: pd.DataFrame, col: str) -> pd.DataFrame:
    D = D.merge(P[["project_num", "cid", col]], on=["project_num", "cid"], how="left", validate="many_to_one")
    assert D[col].notna().all()
    return D.assign(prior=D[col].astype(bool))


def tie_rows(D: pd.DataFrame, arms: tuple) -> dict:
    off = D[(D["unit"] == "off") & (D["band"] == "1-3")]["prior"]
    bal = M.fit(D.assign(hit=D["prior"]), arms=arms)
    adj = M.fit(D, arms=arms, extra=("prior",))
    return {
        "off": 1000 * off.mean(),
        "on": 1000 * D[(D["unit"] == "on") & (D["band"] == "1-3")]["prior"].mean(),
        "bal": est(bal),
        "adj": est(adj),
        "coef": est(adj, "prior"),
    }


for col, lab in (
    ("prior_tie", "coauthors who never held a standing seat on the study section"),
    ("prior_tie_due", "coauthors without a standing seat before the due date"),
):
    x, y = tie_rows(with_tie(main, col), ("on", "unseen")), tie_rows(with_tie(due, col), ("on",))
    put(
        "4 earlier ties of the contact PI",
        "968",
        f"off-roster institutions of the top band with a tie, per 1,000 ({lab})",
        x["off"],
        y["off"],
        sample(main),
        sample(due),
    )
    put(
        "4 earlier ties of the contact PI",
        "968",
        "   listed institutions of the top band with a tie, per 1,000",
        x["on"],
        y["on"],
    )
    put(
        "4 earlier ties of the contact PI",
        "968",
        "   adjusted excess of ties at listed institutions, per 1,000",
        x["bal"],
        y["bal"],
    )
    put(
        "4 earlier ties of the contact PI",
        "969",
        "   adjusted excess of co-PIs with the tie added, per 1,000 institutions",
        x["adj"],
        y["adj"],
    )
    put(
        "4 earlier ties of the contact PI",
        "969",
        "   difference by the tie itself, per 1,000 institutions",
        x["coef"],
        y["coef"],
    )
Gp = pd.read_parquet(WORK / "copi" / "copi_gap.parquet")
L = pd.read_parquet(WORK / "copi" / "copi_labels_final.parquet")[["copi_id", "due", "cid_B"]]
Gp["due_s"] = Gp["due"].dt.strftime("%Y-%m-%d")
Gp["serial"] = Gp["project_num"].str.extract(r"^\d([A-Z0-9]{3}[A-Z]{2}\d{6})")[0]  # as in src/build/export.py
Gp = Gp.merge(L, left_on=["copi_id", "due_s"], right_on=["copi_id", "due"], how="left", suffixes=("", "_l"))
Gp = Gp[Gp["cid_B"].fillna("").ne("") & (Gp["cid_B"] != Gp["contact_cid"])]
cur = Gp.drop_duplicates("project_num").set_index("project_num")[["contact_pi", "due", "serial"]]
by_pi = {k: g[["due", "serial", "cid_B"]].to_numpy() for k, g in Gp.groupby("contact_pi")}
prior = {}
for p in set(main["project_num"]) | set(due["project_num"]):
    if p in cur.index:
        c = cur.loc[p]
        prior[p] = {q for d, s, q in by_pi.get(c["contact_pi"], []) if d < c["due"] and s != c["serial"]}
got = []
for D, arms in ((main, ("on", "unseen")), (due, ("on",))):
    d = D.assign(repeat=[c in prior.get(p, ()) for p, c in zip(D["project_num"], D["cid"], strict=True)])
    H_ = M.fit(d, arms=arms, extra=("repeat",))
    z = d[d["repeat"]]
    got.append((est(H_, "repeat"), len(z), z["project_num"].nunique(), int(z["hit"].sum()), est(H_)))
put(
    "4 earlier outside co-PI of the contact PI",
    "971",
    "difference in hosting a co-PI, per 1,000 institutions",
    got[0][0],
    got[1][0],
    f"{got[0][1]} institutions on {got[0][2]} applications, {got[0][3]} hosting",
    f"{got[1][1]} institutions on {got[1][2]} applications, {got[1][3]} hosting",
)
put(
    "4 earlier outside co-PI of the contact PI",
    "971",
    "adjusted excess with this indicator added, per 1,000 institutions",
    got[0][4],
    got[1][4],
    sample(main),
    sample(due),
)
pd.DataFrame(rows).to_csv(RES / "items.csv", index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_colwidth", 95)
print(pd.DataFrame(rows).drop(columns=["item"]).round(2).to_string(index=False))
