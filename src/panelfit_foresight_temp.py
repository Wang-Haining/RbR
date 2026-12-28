"""The aimed institutional tie's cost at NIH by what the applicant can see and who can sit on the panel.

    UNIT=school uv run python -I src/panelfit_foresight_temp.py

Four cases of the aim at the costliest institution that has a candidate team member (route maxc), for panels
of three reviewers. The applicant aims on the meeting roster (variants main and temp of panelfit_nih.py) or on
the rosters public before the due date (exante_year and exante_year_temp), and the panel is drawn from
standing reviewers (main, exante_year) or from standing and temporary reviewers (temp, exante_year_temp). An
aim at an institution with no reviewer in the pool costs zero.

For each case: the share of the panels' fit advantage lost (the summed loss over the summed advantage, as in
panelfit_edge.py), the same for one candidate institution drawn at random (route cmean) and their difference,
the mean loss and the mean fit advantage of an application, and how often the aimed institution has an
eligible reviewer in the pool. The cases are reported on their own applications and on the applications
ranked in all four. A second table gives one case relative to another (the change in the summed loss, in the
summed advantage and in the share lost, in per cent) on the applications ranked in all four: temporary
reviewers joining the pool under each roster the applicant aims on, the earlier rosters under each pool, and
both together; the rows named gap are the change with temporary reviewers under the earlier rosters minus the
change under the meeting roster, in percentage points; the rows of sample pair repeat the change with
temporary reviewers under the earlier rosters on the applications ranked in those two cases. Intervals
resample study sections, 2,000 draws, seed 42.

Reads out/panel_fit_routes/nih_by_application.parquet (out/panel_fit_routes_school with UNIT=school) and the
study section of each application (out/strategic_B/loophole_by_application.parquet); writes
out/panel_fit_routes_pub/foresight_temp.csv and foresight_temp_relative.csv (foresight_temp_school.csv and
foresight_temp_relative_school.csv with UNIT=school)."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bbsrc_dates as bd  # noqa: E402
from paths import OUT  # noqa: E402

UNIT = os.environ.get("UNIT", "")
NIH = OUT / ("panel_fit_routes" + ("_" + UNIT if UNIT else ""))
CASES = ("main", "temp", "exante_year", "exante_year_temp")
CONTRASTS = (  # (case, the case it is set against)
    ("temp", "main"),
    ("exante_year_temp", "exante_year"),
    ("exante_year", "main"),
    ("exante_year_temp", "temp"),
    ("exante_year_temp", "main"),
)
Q = ["loss", "rloss", "adv"]
DRAWS = 2000


def resample(w: pd.DataFrame, cols: list[str], rng: np.random.Generator) -> np.ndarray:
    """Sums of the columns under DRAWS resamples of the study sections: array (DRAWS, len(cols))."""
    s = w.groupby("cluster")[cols].sum().to_numpy()
    ix = rng.integers(0, len(s), size=(DRAWS, len(s)))
    return s[ix].sum(1)


def change(x, ref):
    return 100 * (x / ref - 1)


def trio(tl, tr, bl, br) -> dict:
    """Change from the reference to the case in the summed loss, the summed advantage and the share lost, in
    per cent: quantity -> (estimate, draws). tl, tr: sums of Q; bl, br: their resampled sums."""
    return {
        "loss": (change(tl[0], tr[0]), change(bl[:, 0], br[:, 0])),
        "advantage": (change(tl[2], tr[2]), change(bl[:, 2], br[:, 2])),
        "share": (change(tl[0] / tl[2], tr[0] / tr[2]), change(bl[:, 0] / bl[:, 2], br[:, 0] / br[:, 2])),
    }


def lines(sample: str, kind: str, case: str, ref: str, n: int, t: dict) -> list:
    out = []
    for q, (p, x) in t.items():
        lo, hi = np.percentile(x, [2.5, 97.5])
        out.append(
            {"sample": sample, "kind": kind, "variant": case, "relative_to": ref, "quantity": q, "n": n}
            | {"change_pct": p, "lo": lo, "hi": hi}
        )
    return out


def cell(sample: str, case: str, w: pd.DataFrame, b: np.ndarray) -> dict:
    """One case on one set of applications. w: its loss, rloss, adv and hit; b: resampled sums of Q."""
    loss, rloss, adv = (w[q].sum() for q in Q)
    aimed, rand = 100 * b[:, 0] / b[:, 2], 100 * b[:, 1] / b[:, 2]
    out = {"sample": sample, "variant": case, "n": len(w)}
    for name, p, x in (
        ("aimed", 100 * loss / adv, aimed),
        ("random", 100 * rloss / adv, rand),
        ("net", 100 * (loss - rloss) / adv, aimed - rand),
    ):
        lo, hi = np.percentile(x, [2.5, 97.5])
        out |= {name: p, name + "_lo": lo, name + "_hi": hi}
    return out | {
        "mean_loss": w["loss"].mean(),
        "mean_advantage": w["adv"].mean(),
        "aim_in_pool": 100 * w["hit"].mean(),
    }


def main() -> None:
    rng = np.random.default_rng(42)
    d = pd.read_parquet(
        NIH / "nih_by_application.parquet",
        columns=["project_num", "variant", "k", "route", "fix", "panel", "roster_mean", "hit"],
    )
    d = d[(d["k"] == "3") & d["variant"].isin(CASES)]
    key = ["project_num", "variant"]
    m = d[d["route"] == "maxc"].dropna(subset=["fix", "panel", "roster_mean"]).set_index(key)
    m["loss"], m["adv"] = m["fix"], m["panel"] - m["roster_mean"]
    # one institution at random among those that hold a candidate, same applications
    m["rloss"] = d[d["route"] == "cmean"].set_index(key)["fix"].reindex(m.index)
    assert m["rloss"].notna().all()
    sec = pd.read_parquet(
        OUT / "strategic_B/loophole_by_application.parquet", columns=["project_num", "code"]
    ).set_index("project_num")["code"]
    m["cluster"] = m.index.get_level_values("project_num").map(sec)
    assert m["cluster"].notna().all()
    by = {v: m.xs(v, level="variant") for v in CASES}

    rows = [cell("own", v, by[v], resample(by[v], Q, rng)) for v in CASES]
    common = by[CASES[0]].index
    for v in CASES[1:]:
        common = common.intersection(by[v].index)
    wide = pd.concat([by[v].loc[common, Q].add_suffix("|" + v) for v in CASES], axis=1)
    wide["cluster"] = by[CASES[0]].loc[common, "cluster"]
    b = resample(wide, [q + "|" + v for v in CASES for q in Q], rng)
    b = {v: b[:, 3 * i : 3 * i + 3] for i, v in enumerate(CASES)}
    rows += [cell("common", v, by[v].loc[common], b[v]) for v in CASES]
    out = pd.DataFrame(rows)

    tot = {v: by[v].loc[common, Q].sum().to_numpy() for v in CASES}
    tr = {(v, r): trio(tot[v], tot[r], b[v], b[r]) for v, r in CONTRASTS}
    rel = [x for (v, r), t in tr.items() for x in lines("common", "change", v, r, len(common), t)]
    (v0, r0), (v1, r1) = CONTRASTS[:2]
    gap = {q: (tr[v1, r1][q][0] - tr[v0, r0][q][0], tr[v1, r1][q][1] - tr[v0, r0][q][1]) for q in tr[v0, r0]}
    rel += lines("common", "gap", f"{v1} vs {r1}", f"{v0} vs {r0}", len(common), gap)
    ix = by[v1].index.intersection(by[r1].index)
    w = pd.concat([by[v].loc[ix, Q].add_suffix("|" + v) for v in (v1, r1)], axis=1)
    w["cluster"] = by[v1].loc[ix, "cluster"]
    bp = resample(w, [q + "|" + v for v in (v1, r1) for q in Q], rng)
    tp = trio(by[v1].loc[ix, Q].sum().to_numpy(), by[r1].loc[ix, Q].sum().to_numpy(), bp[:, :3], bp[:, 3:])
    rel = pd.DataFrame(rel + lines("pair", "change", v1, r1, len(ix), tp))

    sfx = ("_" + UNIT if UNIT else "") + ".csv"
    out.to_csv(bd.ROUTES / ("foresight_temp" + sfx), index=False)
    rel.to_csv(bd.ROUTES / ("foresight_temp_relative" + sfx), index=False)
    print(out.round(3).to_string())
    print(rel.round(1).to_string())


if __name__ == "__main__":
    main()
