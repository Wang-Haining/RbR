"""SNSF: tables of the comparison between the institute and the university, from snsf_same_start.py.

    uv run python -I src/supplementary/unit_of_exclusion/snsf_same_start_table.py        # after both placements, and after snsf_levels.py

Per application each loss is the mean over its evaluations (random halves of the papers) in which somebody can leave, as in the main analysis,
and zero where nobody can. Shares divide by one common advantage, that of the panel before any institutional exclusion. Intervals resample
division-deadline rounds (2,000 draws, seed 42), everything on the same draws, and reductions use unrounded values. Writes to
results/supplementary/unit_of_exclusion/:
snsf_pools.csv        units, candidates and pools at the two levels, and whether every institute lies in one university
snsf_losses.csv       chance of the event, loss per affected application and over all applications, at both levels
snsf_reductions.csv   reduction of each loss from the university to the institute, relative and absolute, and the difference between reductions
snsf_contrasts.csv    what the choice of the unit adds: targeted minus random loss at each level, and targeted minus ordinary loss
snsf_losses_by_placement.csv    the same with members placed by the workplace on record, and by how surely the members are placed
snsf_members_leaving.csv    members who leave with the targeted unit, and how many of them are on the panel of three
snsf_candidates.csv    targeted loss when candidates come from the division, the application's group of disciplines or its main discipline
snsf_same_university.csv    targeted loss at the institute, any outside institute against those of the university targeted under the broader definition

The last three hold the same rows for each way of placing the members. Their evaluations count as zero when no unit has a candidate."""

# ruff: noqa: E731, E741

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results" / "supplementary" / "unit_of_exclusion"
RES.mkdir(parents=True, exist_ok=True)
KEEP = ROOT / "work" / "out" / "supplementary" / "unit_of_exclusion"
sys.path[:0] = [str(ROOT / "src")]
N = 6


def load(place: str) -> tuple:
    R = pd.concat(
        [pd.read_parquet(KEEP / f"snsf_same_start_{place}_{i}of{N}.parquet") for i in range(N)],
        ignore_index=True,
    )
    I = pd.concat(
        [pd.read_parquet(KEEP / f"snsf_same_start_info_{place}_{i}of{N}.parquet") for i in range(N)],
        ignore_index=True,
    ).set_index("app")
    return R, I


def by_app(R: pd.DataFrame, I: pd.DataFrame) -> pd.DataFrame:
    """Each loss: the mean over the application's evaluations in which somebody can leave, as in the main analysis; zero where nobody can."""
    X = pd.DataFrame(index=I.index)
    X["cluster"] = I["cluster"]
    g = R.groupby("app")
    X["adv"], X["n_eval"] = g["adv"].mean(), g.size()
    for t in "iu":
        assert R[t + "_ord"].notna().all()  # four members are left after every ordinary exclusion
        X[t + "_ord"] = R[R[t + "_gone"] > 0].groupby("app")[t + "_ord"].mean()
        for k in ("same", "rnd", "after"):
            X[f"{t}_{k}"] = R[R[f"{t}_{k}"].notna()].groupby("app")[f"{t}_{k}"].mean()
        X[t + "_tied"], X[t + "_any"] = X[t + "_ord"].notna(), X[t + "_same"].notna()
        X[t + "_adv"], X[t + "_size"] = g[t + "_adv"].mean(), g[t + "_size"].mean()
        X = X.fillna({f"{t}_{k}": 0.0 for k in ("ord", "same", "rnd", "after")})
        X[t + "_total"] = X[t + "_ord"] + X[t + "_after"]
        for k in ("_panel", "_same_group", "_same_disc"):
            X[t + k] = g[t + k].mean()
    X["i_same_uni"] = g["i_same_uni"].mean()
    assert X["adv"].notna().all()
    return X


R, I = load("main")
X = by_app(R, I)
assert I.index.is_unique and len(I) == 7173, len(I)
print("applications", len(I), "| evaluations", len(R))
codes = np.sort(X["cluster"].unique())
draw = (
    np.random.default_rng(42)
    .multinomial(len(codes), np.full(len(codes), 1 / len(codes)), size=2000)
    .astype(float)
)


def boot(cols: dict, cluster: pd.Series, f) -> tuple:
    s = {
        k: pd.Series(np.asarray(v, float))
        .groupby(np.asarray(cluster))
        .sum()
        .reindex(codes, fill_value=0)
        .to_numpy()
        for k, v in cols.items()
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        z = f({k: draw @ v for k, v in s.items()})
    return float(f({k: v.sum() for k, v in s.items()})), *np.nanpercentile(z, [2.5, 97.5])


# ---- gate: the ordinary and the targeted loss of snsf_levels.py from the same evaluations
C = pd.read_parquet(KEEP / "snsf_levels_cost.parquet")
for lev, t in (("institute", "i"), ("university", "u")):
    b = C[(C["level"] == lev) & (C["route"] == "B")].set_index("app")
    m = R[(R[t + "_left"] >= 4) & (R[t + "_gone"] > 0)].groupby("app")[t + "_ord"].mean()
    j = b.loc[b["n_removed"] > 0, "fix"]
    d1 = float((m.reindex(j.index) - j).abs().max())
    c = C[(C["level"] == lev) & (C["route"] == "maxc")].set_index("app")["fix"].dropna()
    d2 = float(
        (R[R[t + "_after"].notna()].groupby("app")[t + "_after"].mean().reindex(c.index) - c).abs().max()
    )
    print(
        f"gate {lev}: ordinary loss {len(j)} applications, largest difference {d1:.1e} | targeted loss {len(c)} applications, largest difference {d2:.1e}"
    )
    assert d1 < 1e-9 and d2 < 1e-9

# ---- pools
hu = I["home_uni_known"]
rows = [
    ("applications ranked at both levels", len(I), None),
    ("members in office with a fit score, mean", I["members"].mean(), None),
    (
        "   without a collaborative tie: the panel before any institutional exclusion is drawn from them, mean",
        I["no_collab"].mean(),
        None,
    ),
    (
        "   left after the ordinary exclusions, institute, mean",
        (I["no_collab"] - I["home_inst"]).mean(),
        None,
    ),
    (
        "   left after the ordinary exclusions, university, mean",
        (I["no_collab"] - I["home_uni"]).mean(),
        None,
    ),
    ("members tied through the applicant's institute, mean", I["home_inst"].mean(), None),
    ("members tied through the applicant's university, mean", I["home_uni"].mean(), None),
    (
        "members tied through the institute but not through the university (an institution that names a class)",
        int(I["tied_inst_not_uni"].sum()),
        int(I["home_inst"].sum()),
    ),
    ("   applications", int((I["tied_inst_not_uni"] > 0).sum()), len(I)),
    (
        "applications with a member tied through the applicant's institute",
        int((I["home_inst"] > 0).sum()),
        len(I),
    ),
    ("   and scored on both halves of papers in some evaluation", int(X["i_tied"].sum()), len(I)),
    (
        "applications with a member tied through the applicant's university",
        int((I["home_uni"] > 0).sum()),
        len(I),
    ),
    ("   and scored on both halves of papers in some evaluation", int(X["u_tied"].sum()), len(I)),
    ("units among the untied members, institute, mean", I["units_inst"].mean(), None),
    ("units among the untied members, university, mean", I["units_uni"].mean(), None),
    ("   of them with a candidate, institute, mean", I["cand_units_inst"].mean(), None),
    ("   of them with a candidate, university, mean", I["cand_units_uni"].mean(), None),
    ("members whose unit has a candidate, institute, mean", I["members_cand_inst"].mean(), None),
    ("members whose unit has a candidate, university, mean", I["members_cand_uni"].mean(), None),
    (
        "members whose institute has a candidate although their university, other than the applicant's, has none",
        int(I["cand_inst_not_uni"].sum()),
        int(I["members_cand_inst"].sum()),
    ),
    ("applicant's institute known", int(I["home_unit_known"].sum()), len(I)),
    ("applicant's university known", int(hu.sum()), len(I)),
    (
        "members leaving with the targeted unit, institute, mean over evaluations with one",
        R["i_size"].mean(),
        None,
    ),
    (
        "members leaving with the targeted unit, university, mean over evaluations with one",
        R["u_size"].mean(),
        None,
    ),
    (
        "   of them on the panel of three, institute, mean over evaluations with one",
        R["i_panel"].mean(),
        None,
    ),
    (
        "   of them on the panel of three, university, mean over evaluations with one",
        R["u_panel"].mean(),
        None,
    ),
    (
        "members leaving in an ordinary exclusion, institute, mean over all applications",
        I["home_inst"].mean(),
        None,
    ),
    (
        "members leaving in an ordinary exclusion, university, mean over all applications",
        I["home_uni"].mean(),
        None,
    ),
    (
        "   mean over the applications in which somebody leaves, institute",
        I.loc[I["home_inst"] > 0, "home_inst"].mean(),
        None,
    ),
    (
        "   mean over the applications in which somebody leaves, university",
        I.loc[I["home_uni"] > 0, "home_uni"].mean(),
        None,
    ),
]
pd.DataFrame(rows, columns=["what", "value", "of"]).to_csv(RES / "snsf_pools.csv", index=False)
print(pd.DataFrame(rows, columns=["what", "value", "of"]).round(2).to_string(index=False))

NAME = {
    "ord": "ordinary exclusion",
    "after": "targeted exclusion, after the ordinary ones (the levels start from different panels)",
    "same": "targeted exclusion, from the panel before any institutional exclusion",
    "rnd": "random unit with a candidate, from the same panel",
    "total": "ordinary and targeted exclusions together, from the same panel",
}


def losses(X: pd.DataFrame) -> list:
    out = []
    n = np.ones(len(X))
    for k in ("ord", "same", "rnd", "after", "total"):
        for t, lev in (("i", "institute"), ("u", "university")):
            ev = (
                X[t + "_tied"]
                if k == "ord"
                else (X[t + "_any"] | (X[t + "_tied"] if k == "total" else False))
            )
            c = {
                "l": X[f"{t}_{k}"],
                "a": X["adv"],
                "n": n,
                "e": ev.astype(float),
                "ae": X["adv"].where(ev, 0.0),
            }
            s, p, f, q, r = (
                boot(c, X["cluster"], h)
                for h in (
                    lambda s: 100 * s["e"] / s["n"],
                    lambda s: 100 * s["l"] / s["a"],
                    lambda s: 1000 * s["l"] / s["n"],
                    lambda s: 100 * s["l"] / s["ae"],
                    lambda s: 1000 * s["l"] / s["e"],
                )
            )
            row = {
                "loss": NAME[k],
                "level": lev,
                "applications": len(X),
                "applications in which it can occur": int(ev.sum()),
            }
            for lab, v in (
                ("% of applications", s),
                ("all applications, % of the common advantage", p),
                ("all applications, fit units x1,000", f),
                ("affected applications, % of their advantage", q),
                ("affected applications, fit units x1,000", r),
            ):
                row |= {lab: v[0], lab + ", lo": v[1], lab + ", hi": v[2]}
            out.append(row)
    return out


def reductions(X: pd.DataFrame) -> list:
    c = {f"{t}{k}": X[f"{t}_{k}"] for t in "iu" for k in ("ord", "same", "rnd", "after", "total")} | {
        "a": X["adv"],
        "n": np.ones(len(X)),
    }
    red = lambda s, k: 100 * (1 - s["i" + k] / s["u" + k])
    out = []
    for k in ("ord", "same", "rnd", "after", "total"):
        e, d, u = (
            boot(c, X["cluster"], lambda s, k=k: red(s, k)),
            boot(c, X["cluster"], lambda s, k=k: 100 * (s["u" + k] - s["i" + k]) / s["a"]),
            boot(c, X["cluster"], lambda s, k=k: 1000 * (s["u" + k] - s["i" + k]) / s["n"]),
        )
        out.append(
            {
                "quantity": NAME[k],
                "applications": len(X),
                "relative reduction, %": e[0],
                "lo": e[1],
                "hi": e[2],
                "points of the common advantage": d[0],
                "p_lo": d[1],
                "p_hi": d[2],
                "fit units x1,000": u[0],
                "u_lo": u[1],
                "u_hi": u[2],
            }
        )
    c |= {"ia": X["i_adv"], "ua": X["u_adv"]}
    own = lambda s: 100 * (1 - (s["iafter"] / s["ia"]) / (s["uafter"] / s["ua"]))
    e = boot(c, X["cluster"], own)
    out.append(
        {
            "quantity": "targeted exclusion after the ordinary ones: share of each level's own advantage",
            "applications": len(X),
            "relative reduction, %": e[0],
            "lo": e[1],
            "hi": e[2],
        }
    )
    e = boot(c, X["cluster"], lambda s: red(s, "ord") - own(s))
    out.append(
        {
            "quantity": "ordinary minus targeted reduction, targeted as a share of each level's own advantage",
            "applications": len(X),
            "relative reduction, %": e[0],
            "lo": e[1],
            "hi": e[2],
        }
    )
    less = lambda s, k: (s["uord"] - s["iord"]) - (s["u" + k] - s["i" + k])
    for k, lab in (
        ("same", "ordinary minus targeted reduction, both from the same panel"),
        ("after", "ordinary minus targeted reduction, targeted after the ordinary ones"),
    ):
        e, d, u = (
            boot(c, X["cluster"], lambda s, k=k: red(s, "ord") - red(s, k)),
            boot(c, X["cluster"], lambda s, k=k: 100 * less(s, k) / s["a"]),
            boot(c, X["cluster"], lambda s, k=k: 1000 * less(s, k) / s["n"]),
        )
        q = ("relative reduction, %", "lo", "hi", "points of the common advantage", "p_lo", "p_hi")
        q += ("fit units x1,000", "u_lo", "u_hi")
        out.append({"quantity": lab, "applications": len(X)} | dict(zip(q, (*e, *d, *u), strict=True)))
    return out


def contrasts(X: pd.DataFrame) -> list:
    """In points of the common advantage. The random choice is among the same units, from the same panel, and takes away one unit too, so the
    difference is what the choice adds. An ordinary exclusion happens in some applications only, and in more of them at the university."""
    c = {f"{t}{k}": X[f"{t}_{k}"] for t in "iu" for k in ("ord", "same", "rnd")} | {"a": X["adv"]}
    gap = lambda s, t, k: 100 * (s[t + "same"] - s[t + k]) / s["a"]
    out = []
    for k in ("rnd", "ord"):
        row = {"targeted exclusion minus": NAME[k], "applications": len(X)}
        for lab, f in (
            ("university", lambda s, k=k: gap(s, "u", k)),
            ("institute", lambda s, k=k: gap(s, "i", k)),
            ("institute minus university", lambda s, k=k: gap(s, "i", k) - gap(s, "u", k)),
            ("institute, % of university", lambda s, k=k: 100 * gap(s, "i", k) / gap(s, "u", k)),
        ):
            row[lab], row[lab + ", lo"], row[lab + ", hi"] = boot(c, X["cluster"], f)
        out.append(row)
    return out


K = pd.DataFrame(contrasts(X))
K.to_csv(RES / "snsf_contrasts.csv", index=False)
print(K.round(2).T.to_string(header=False))
T = pd.DataFrame(losses(X))
T.to_csv(RES / "snsf_losses.csv", index=False)
Q = pd.DataFrame(reductions(X))
Q.to_csv(RES / "snsf_reductions.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 95)
f = lambda d, a, l, h, n=2: [
    f"{x:.{n}f} ({y:.{n}f} to {z:.{n}f})" if x == x else "" for x, y, z in zip(d[a], d[l], d[h], strict=True)
]
V = T[["loss", "level", "applications in which it can occur"]].copy()
for c in (
    "% of applications",
    "all applications, % of the common advantage",
    "affected applications, % of their advantage",
    "all applications, fit units x1,000",
    "affected applications, fit units x1,000",
):
    V[c] = f(T, c, c + ", lo", c + ", hi")
print(V.T.to_string(header=False))
print(
    Q.assign(
        r=f(Q, "relative reduction, %", "lo", "hi", 1),
        p=f(Q, "points of the common advantage", "p_lo", "p_hi"),
        u=f(Q, "fit units x1,000", "u_lo", "u_hi"),
    )[["quantity", "r", "p", "u"]].to_string(index=False)
)


def with_interval(row: dict, c: dict, X: pd.DataFrame, items: dict) -> dict:
    for lab, f in items.items():
        row[lab], row[lab + ", lo"], row[lab + ", hi"] = boot(c, X["cluster"], f)
    return row


def leaving(X: pd.DataFrame, lab: str) -> list:
    """Every evaluation has a targeted unit at both levels, so the mean over applications is also the mean over evaluations."""
    c = {t + k: X[t + k] for t in "iu" for k in ("_size", "_panel")} | {"n": np.ones(len(X))}
    assert all(v.notna().all() for v in c.values() if isinstance(v, pd.Series))
    base = {"placement": lab, "applications": len(X), "evaluations": int(X["n_eval"].sum())}
    out = []
    for k, what in (
        ("_size", "members leaving with the targeted unit"),
        ("_panel", "   of them on the panel of three before any institutional exclusion"),
    ):
        items = {
            "university, mean": lambda s, k=k: s["u" + k] / s["n"],
            "institute, mean": lambda s, k=k: s["i" + k] / s["n"],
            "university minus institute": lambda s, k=k: (s["u" + k] - s["i" + k]) / s["n"],
            "relative reduction, %": lambda s, k=k: 100 * (1 - s["i" + k] / s["u" + k]),
        }
        out.append(with_interval(base | {"members": what}, c, X, items))
    return out


def candidates(X: pd.DataFrame, lab: str) -> list:
    c = {t + "_same" + k: X[t + "_same" + k] for t in "iu" for k in ("", "_group", "_disc")} | {"a": X["adv"]}
    out = []
    for k, what in (
        ("", "same division"),
        ("_group", "same group of disciplines"),
        ("_disc", "same main discipline"),
    ):
        items = {
            "university, %": lambda s, k=k: 100 * s["u_same" + k] / s["a"],
            "institute, %": lambda s, k=k: 100 * s["i_same" + k] / s["a"],
            "relative reduction, %": lambda s, k=k: 100 * (1 - s["i_same" + k] / s["u_same" + k]),
        }
        row = {"placement": lab, "applications": len(X), "grant of the candidate": what}
        out.append(with_interval(row, c, X, items))
    return out


def same_university(X: pd.DataFrame, lab: str) -> list:
    """The same university: the one targeted under the broader definition, in the same evaluation."""
    c = {"any": X["i_same"], "uni": X["i_same_uni"], "a": X["adv"]}
    items = {
        "any outside institute, %": lambda s: 100 * s["any"] / s["a"],
        "institute of the same university, %": lambda s: 100 * s["uni"] / s["a"],
        "the second as % of the first": lambda s: 100 * s["uni"] / s["any"],
    }
    return [with_interval({"placement": lab, "applications": len(X)}, c, X, items)]


# ---- how the members were placed
Rr, Ir = load("record")
Xr = by_app(Rr, Ir)
every = (I["dated"] == I["members"]).reindex(X.index)
rows, more = [], {"snsf_members_leaving": [], "snsf_candidates": [], "snsf_same_university": []}
for lab, x in (
    ("members placed as in the main analysis", X),
    ("workplace on record in place of the placement by grants, where both exist", Xr),
    ("applications whose scored members were all placed by a grant near the date", X[every]),
    ("the other applications", X[~every]),
):
    for name, table in zip(more, (leaving, candidates, same_university), strict=True):
        more[name] += table(x, lab)
    z = {r["quantity"]: r for r in reductions(x)}
    l_ = {(r["loss"], r["level"]): r for r in losses(x)}
    for k in ("ord", "same", "after"):
        a, u, r = l_[(NAME[k], "institute")], l_[(NAME[k], "university")], z[NAME[k]]
        rows.append(
            {
                "placement": lab,
                "applications": len(x),
                "loss": NAME[k],
                "institute, %": a["all applications, % of the common advantage"],
                "university, %": u["all applications, % of the common advantage"],
                "relative reduction, %": r["relative reduction, %"],
                "lo": r["lo"],
                "hi": r["hi"],
            }
        )
    r = z["ordinary minus targeted reduction, both from the same panel"]
    rows.append(
        {
            "placement": lab,
            "applications": len(x),
            "loss": r["quantity"],
            "relative reduction, %": r["relative reduction, %"],
            "lo": r["lo"],
            "hi": r["hi"],
        }
    )
P = pd.DataFrame(rows)
P.to_csv(RES / "snsf_losses_by_placement.csv", index=False)
print(P.round(2).to_string(index=False))
for name, table in more.items():
    pd.DataFrame(table).to_csv(RES / f"{name}.csv", index=False)
    print(name, pd.DataFrame(table).round(2).T.to_string(header=False), sep="\n")
share = I["dated"] / I["members"]
print(
    "members replaced per application, mean",
    round(Ir["swapped"].mean(), 2),
    "of",
    round(Ir["members"].mean(), 1),
    "| share of members placed by a grant near the date: quartiles",
    share.quantile([0, 0.25, 0.5, 0.75, 1]).round(2).tolist(),
)
print(
    "applications by division, all placed by a dated grant against the others:",
    X[every]["cluster"].str.split("|").str[0].value_counts(normalize=True).round(2).to_dict(),
    X[~every]["cluster"].str.split("|").str[0].value_counts(normalize=True).round(2).to_dict(),
)
