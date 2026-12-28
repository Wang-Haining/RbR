"""NIH, panels of three: what the aimed loss becomes when the institution is chosen on papers used for nothing else.

    uv run python -I src/supplementary/separate_papers/parts_tables.py PARTS STORED SECTIONS STORED_TABLE OUT_DIR [--draws 5000] [--seed 42]

PARTS is the per-application table of three_parts.py, STORED the per-application table of the main analysis
(panelfit_nih.py), SECTIONS gives each application's study section, STORED_TABLE is foresight_temp_school.csv.
Four steps, each on the share of the fit advantage lost (summed loss over summed fit advantage):

    1  the main analysis on its own applications (the four cases measured)
    2  the main analysis on the common applications: also measured in the four cases by three_parts.py
    3  the main analysis's choice (the papers that seat the panel) with the pool cut to reviewers who have three sets
    4  the same evaluations, the institution chosen on the third set

2 minus 1 changes the applications, 3 minus 2 the reviewers in the pool, 4 minus 3 only the papers that choose.
Intervals: study sections resampled, one set of draws for all steps, differences and ratios taken in each draw.
Writes parts_steps.csv (every step), parts_changes.csv (paired differences and ratios), parts_derived.csv (what
temporary reviewers and earlier rosters change, and the aimed loss beside the collaborative tie) and
parts_flow.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
for name in ("parts", "stored", "sections", "table", "out"):
    p.add_argument(name, type=Path)
p.add_argument("--draws", type=int, default=5000)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
CASES = {
    "main": ("standing", "meeting"),
    "temp": ("standing and temporary", "meeting"),
    "exante_year": ("standing", "year before the due date"),
    "exante_year_temp": ("standing and temporary", "year before the due date"),
}
KEY = "project_num"
a.out.mkdir(parents=True, exist_ok=True)


def wide(d: pd.DataFrame, tag: str) -> pd.DataFrame:
    """aimed, random and advantage of every case; missing where the aimed institution was not measured."""
    w = d.pivot(index=KEY, columns=["variant", "route"], values=["fix", "panel", "roster_mean"])
    t = pd.DataFrame(index=w.index)
    for v in CASES:
        ok = w["fix", v, "maxc"].notna() & w["panel", v, "maxc"].notna() & w["roster_mean", v, "maxc"].notna()
        t[f"{tag}|aimed|{v}"], t[f"{tag}|random|{v}"] = (
            w["fix", v, "maxc"].where(ok),
            w["fix", v, "cmean"].where(ok),
        )
        t[f"{tag}|adv|{v}"] = (w["panel", v, "maxc"] - w["roster_mean", v, "maxc"]).where(ok)
        assert t.loc[ok, f"{tag}|random|{v}"].notna().all()
    return t


def tie(d: pd.DataFrame, tag: str) -> pd.DataFrame:
    """The collaborative tie, standing reviewers: the rows of panelfit_edge.py."""
    x = (
        d[(d["variant"] == "main") & (d["route"] == "A") & (d["n_removed"] > 0)]
        .dropna(subset=["fix", "panel"])
        .set_index(KEY)
    )
    rm = (
        d[(d["variant"] == "main") & (d["route"] == "max")].drop_duplicates(KEY).set_index(KEY)["roster_mean"]
    )
    t = pd.DataFrame({f"{tag}|tie": x["fix"], f"{tag}|tie_adv": x["panel"] - rm.reindex(x.index)})
    return t.dropna()


P = pd.read_parquet(a.parts)
cols = [KEY, "variant", "k", "route", "fix", "panel", "roster_mean", "n_removed"]
S = pd.read_parquet(a.stored, columns=cols, filters=[("k", "==", "3"), ("variant", "in", list(CASES))])
S = S[S["route"].isin(["max", "maxc", "cmean", "A"])]
W = wide(S[S["route"].isin(["maxc", "cmean"])], "stored")
for s in ("same", "other"):
    W = W.join(wide(P[(P["scheme"] == s) & P["route"].isin(["maxc", "cmean"])], s), how="outer")
W = W.join(tie(S, "stored"), how="left").join(tie(P[P["scheme"].isin(["same", "ties"])], "cut"), how="left")
W["section"] = (
    pd.read_parquet(a.sections, columns=[KEY, "code"])
    .drop_duplicates(KEY)
    .set_index(KEY)["code"]
    .reindex(W.index)
)
own = W[[f"stored|aimed|{v}" for v in CASES]].notna().all(axis=1)
both = own & W[[f"{s}|aimed|{v}" for s in ("same", "other") for v in CASES]].notna().all(axis=1)
assert W.loc[own, "section"].notna().all()
C = W[both]
for v in CASES:  # one institution at random is the same under both choices, and so is the panel
    assert (
        np.abs(C[f"same|random|{v}"] - C[f"other|random|{v}"]).max() < 1e-9
        and np.abs(C[f"same|adv|{v}"] - C[f"other|adv|{v}"]).max() < 1e-9
    )

secs = np.sort(W.loc[own, "section"].unique())
rng = np.random.default_rng(a.seed)
N = np.zeros((a.draws, len(secs)))
for i in range(0, a.draws, 128):
    for j, r in enumerate(rng.integers(0, len(secs), size=(min(128, a.draws - i), len(secs)))):
        N[i + j] = np.bincount(r, minlength=len(secs))


def sums(z: pd.DataFrame, columns: list) -> tuple:
    g = z.groupby("section")[columns].sum().reindex(secs, fill_value=0.0)
    return g.sum(), pd.DataFrame(N @ g.to_numpy(), columns=columns)


def ci(b: pd.Series) -> tuple:
    return tuple(np.percentile(b, [2.5, 97.5]))


STEPS = {
    1: ("main analysis, its own applications", W[own], "stored"),
    2: ("main analysis, common applications", C, "stored"),
    3: ("chosen on the papers that seat the panel, reviewers with three sets", C, "same"),
    4: ("chosen on separate papers, reviewers with three sets", C, "other"),
}
est, rows = {}, []
for k, (what, z, tag) in STEPS.items():
    c = [f"{tag}|{q}|{v}" for v in CASES for q in ("aimed", "random", "adv")]
    e, b = sums(z, c)
    for v, (pool, roster) in CASES.items():
        x, y, g = (f"{tag}|{q}|{v}" for q in ("aimed", "random", "adv"))
        est[k, v] = dict(
            aimed=(100 * e[x] / e[g], 100 * b[x] / b[g]),
            random=(100 * e[y] / e[g], 100 * b[y] / b[g]),
            loss=(e[x] / len(z), b[x]),
            rloss=(e[y] / len(z), b[y]),
            adv=(e[g] / len(z), b[g]),
        )
        r = dict(
            step=k,
            what=what,
            variant=v,
            pool=pool,
            roster_of_the_choice=roster,
            n=len(z),
            n_sections=z["section"].nunique(),
        )
        for q in ("aimed", "random"):
            r |= {
                q: est[k, v][q][0],
                q + "_lower": ci(est[k, v][q][1])[0],
                q + "_upper": ci(est[k, v][q][1])[1],
            }
        r |= dict(
            zip(
                ("ratio_of_losses", "ratio_lower", "ratio_upper"),
                (e[x] / e[y], *ci(b[x] / b[y])),
                strict=True,
            )
        )
        r |= dict(
            aimed_loss_x1000=1000 * e[x] / len(z),
            random_loss_x1000=1000 * e[y] / len(z),
            advantage_x1000=1000 * e[g] / len(z),
        )
        rows.append(r)
R = pd.DataFrame(rows).assign(draws=a.draws, seed=a.seed)
st = pd.read_csv(a.table)
st = st[st["sample"] == "common"].set_index("variant")
gap = max(
    max(
        abs(r.aimed - st.loc[r.variant, "aimed"]),
        abs(r.random - st.loc[r.variant, "random"]),
        abs(r.n - st.loc[r.variant, "n"]),
    )
    for r in R[R["step"] == 1].itertuples()
)
print(f"step 1 against the stored table: largest difference {gap:.2e}")
assert gap < 1e-9
R.to_csv(a.out / "parts_steps.csv", index=False)

rows = []
for x, y, what in (
    (2, 1, "applications"),
    (3, 2, "reviewers in the pool"),
    (4, 3, "papers that choose the institution"),
    (4, 2, "all of the above, common applications"),
):
    for v in CASES:
        for q in ("aimed", "random"):
            (e1, b1), (e0, b0) = est[x, v][q], est[y, v][q]
            rows.append(
                dict(
                    change=what,
                    left=x,
                    right=y,
                    variant=v,
                    quantity=q,
                    left_value=e1,
                    right_value=e0,
                    difference=e1 - e0,
                    lower=ci(b1 - b0)[0],
                    upper=ci(b1 - b0)[1],
                    ratio=e1 / e0,
                    ratio_lower=ci(b1 / b0)[0],
                    ratio_upper=ci(b1 / b0)[1],
                )
            )
pd.DataFrame(rows).assign(draws=a.draws, seed=a.seed).to_csv(a.out / "parts_changes.csv", index=False)

rows = []


def derived(k: int, what: str, e: float, b: pd.Series, n: int) -> None:
    rows.append(
        dict(step=k, what=STEPS[k][0], quantity=what, estimate=e, lower=ci(b)[0], upper=ci(b)[1], n=n)
    )


for k, (_, z, _) in STEPS.items():
    for x, y, what in (
        ("temp", "main", "temporary reviewers join, meeting roster"),
        ("exante_year_temp", "exante_year", "temporary reviewers join, earlier rosters"),
        ("exante_year", "main", "earlier rosters in place of the meeting roster, standing"),
        (
            "exante_year_temp",
            "temp",
            "earlier rosters in place of the meeting roster, standing and temporary",
        ),
    ):
        for q, name in (("loss", "aimed loss in fit, % change"), ("aimed", "aimed share, % change")):
            (e1, b1), (e0, b0) = est[k, x][q], est[k, y][q]
            derived(k, f"{what}: {name}", 100 * (e1 / e0 - 1), 100 * (b1 / b0 - 1), len(z))
for k, tag, t in ((1, "stored", "stored"), (2, "stored", "stored"), (3, "same", "cut"), (4, "other", "cut")):
    z = STEPS[k][1]
    z = z[z[f"{t}|tie"].notna()]
    c = [f"{tag}|aimed|main", f"{tag}|adv|main", f"{t}|tie", f"{t}|tie_adv"]
    e, b = sums(z, c)
    x, g, y, h = c
    derived(k, "collaborative tie, own base", 100 * e[y] / e[h], 100 * b[y] / b[h], len(z))
    derived(k, "aimed, own base, the same applications", 100 * e[x] / e[g], 100 * b[x] / b[g], len(z))
    derived(
        k,
        "aimed minus collaborative, own bases",
        100 * (e[x] / e[g] - e[y] / e[h]),
        100 * (b[x] / b[g] - b[y] / b[h]),
        len(z),
    )
    derived(k, "aimed on the collaborator base", 100 * e[x] / e[h], 100 * b[x] / b[h], len(z))
    derived(
        k,
        "aimed minus collaborative, collaborator base",
        100 * (e[x] - e[y]) / e[h],
        100 * (b[x] - b[y]) / b[h],
        len(z),
    )
D = pd.DataFrame(rows).assign(draws=a.draws, seed=a.seed)
D.to_csv(a.out / "parts_derived.csv", index=False)

m = P[(P["route"] == "maxc") & P["scheme"].isin(["same", "other"])]
m = m[m[KEY].isin(C.index)].assign(total=lambda d: d["fix"] * d["n_eval"])
f = m.groupby(["variant", "scheme"])[["n_pairs", "n_on_panel", "n_same_choice", "n_dropped", "total"]].sum()
f["on_panel_pct"], f["same_choice_pct"] = (
    100 * f["n_on_panel"] / f["n_pairs"],
    100 * f["n_same_choice"] / f["n_pairs"],
)
f["loss_when_on_panel_x1000"] = (
    1000 * f.pop("total") / f["n_on_panel"]
)  # mean over the evaluations in which the exclusion costs something
f["evaluations_per_application"] = f["n_pairs"] / len(C)
f = f.reset_index().assign(
    applications_main=int(own.sum()), applications_common=len(C), sections_common=C["section"].nunique()
)
f.to_csv(a.out / "parts_flow.csv", index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 80)
print(
    R[
        [
            "step",
            "variant",
            "n",
            "aimed",
            "aimed_lower",
            "aimed_upper",
            "random",
            "ratio_of_losses",
            "aimed_loss_x1000",
            "advantage_x1000",
        ]
    ]
    .round(2)
    .to_string(index=False)
)
print(
    pd.read_csv(a.out / "parts_changes.csv")
    .query("quantity == 'aimed'")[
        [
            "change",
            "variant",
            "left_value",
            "right_value",
            "difference",
            "lower",
            "upper",
            "ratio",
            "ratio_lower",
            "ratio_upper",
        ]
    ]
    .round(2)
    .to_string(index=False)
)
print(D[["step", "quantity", "estimate", "lower", "upper", "n"]].round(2).to_string(index=False))
print(f.round(2).to_string(index=False))
