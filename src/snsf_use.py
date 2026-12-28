"""SNSF use test at institute level: do project-funding teams reach into the units of sitting council members?

    uv run python -I src/snsf_use.py

Reads work_snsf/out/members.csv and person_units.parquet (written by snsf_units.py) and the SNSF open data
grants.csv and persons.csv. Run snsf_units.py first.

Sample: Project funding grants with a call deadline from 2015-01 to 2024-10 whose main discipline maps to
division I, II or III. The open data hold funded grants only, so everything here is conditional on funding.
A row is a grant paired with a unit of that division's council members (any report year 2013-2024) other
than the responsible applicant's own unit. The unit is listed when one of its members is in office at the
call deadline, off-roster when none is, and left out when the printed dates cannot settle it. The outcome
is a co-applicant from the unit, or a co-applicant or project partner from the unit; council members
themselves are never counted as the tie. Three ways of matching a person to a unit: the same unit key, a
nested unit at the same research institution, the same research institution (university level).

The estimate is the listed coefficient of a linear probability model with grant effects and unit-by-division
effects. Intervals come from 2,000 resamples of units (a unit is one cluster across divisions);
division-rounds are resampled as a check on the headline rows. The estimate is also given as a percentage of
the observed rate at listed units, which is estimated again in every resample (Fig. 4c).
Writes work/out/snsf/use_estimates.csv, use_event_time.csv and use_summary.txt. With SNSF_PAST=1 the names
end in _past, the event-time table is left out, and use_rows_past.parquet holds the rows behind the
estimates, which local/snsf_use_from_rows.py reads.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snsf_units import DISC, OUT, explode, nested, own_grants, read_tables, unit_key  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "work" / "out" / "snsf"
SEED = 42
REPS = 2000
DAY = 0.001  # dates are year fractions read back from a file; less than half a day of slack
DATED = "own grant near the date"
LINES = []
# SNSF_PAST=1: an off-roster row enters only when a member of the unit left office before the call deadline;
# rounds before a unit's first member takes office are left out. Writes *_past files. Off by default.
PAST = os.environ.get("SNSF_PAST", "") == "1"
TAG = "_past" if PAST else ""
SPECS = [  # label, column of members.csv, way of matching
    ("institute, same unit key", "unit", "exact"),
    ("institute, nested unit", "unit", "nested"),
    ("institute, every spelling the member used", "unit", "all spellings"),
    ("university", "univ", "exact"),
]
ROWS = ["GrantNumber", "uid", "cluster", "round", "listed"]
ROWS += ["co", "any", "co_dated", "any_dated", "same_univ"]


def say(*parts) -> None:
    text = " ".join(str(x) for x in parts)
    print(text, flush=True)
    LINES.append(text)


def in_office(m, t: float) -> int:
    """1 in office at date t, 0 not, -1 when the reports do not print the date that would settle it."""
    year = int(t)
    start = m.start if pd.notna(m.start) else m.estart
    if m.first == 2013:
        began = 1 if t >= 2013 else -1
    elif pd.notna(start):
        began = int(start <= t + DAY)
    else:
        began = 1 if year > m.first else 0 if year < m.first else -1
    if pd.notna(m.end):
        still = int(t <= m.end + DAY)
    elif m.last == 2024:
        still = 1
    else:
        still = 1 if year < m.last else 0 if year > m.last else -1
    if began == 0 or still == 0:
        return 0
    if began == -1 or still == -1 or (pd.notna(m.news) and m.news > t + DAY):
        return -1
    return 1


def ended_before(m, t: float) -> bool:
    """The member's term had ended by date t on the printed dates (the 0 of `still` in in_office)."""
    if pd.notna(m.end):
        return t > m.end + DAY
    if m.last == 2024:
        return False
    return int(t) > m.last


def unit_table(mem: pd.DataFrame, col: str) -> pd.DataFrame:
    """Units of council members at one level: one row per unit and division."""
    u = mem.loc[mem[col] != "", [col, "div"]].drop_duplicates().rename(columns={col: "key"})
    u = u.sort_values(["div", "key"]).reset_index(drop=True)
    u["uid"] = np.arange(len(u))
    return u


def unit_status(mem: pd.DataFrame, col: str, u: pd.DataFrame, rounds: pd.DataFrame) -> pd.DataFrame:
    """Listed (1), off-roster (0) or unsettled (-1) for every unit at every round of its division."""
    rows = []
    for unit in u.itertuples():
        sitters = [m for m in mem[(mem[col] == unit.key) & (mem["div"] == unit.div)].itertuples()]
        for t in rounds.loc[rounds["div"] == unit.div, "t"]:
            flags = [in_office(m, t) for m in sitters]
            rows.append(
                (
                    unit.uid,
                    t,
                    1 if 1 in flags else -1 if -1 in flags else 0,
                    any(ended_before(m, t) for m in sitters),
                )
            )
    return pd.DataFrame(rows, columns=["uid", "t", "listed", "past"])


def links(keys, u: pd.DataFrame, level: str, alias: dict) -> pd.DataFrame:
    """Which units each key belongs to under one way of matching."""
    out = []
    for key in keys:
        if not key:
            continue
        for unit in u.itertuples():
            if level == "nested":
                hit = key == unit.key or nested(key, unit.key)
            elif level == "all spellings":
                hit = key == unit.key or key in alias.get((unit.key, unit.div), ())
            else:
                hit = key == unit.key
            if hit:
                out.append((key, unit.uid))
    return pd.DataFrame(out, columns=["key", "uid"])


def build(g, people, mem, col, level, alias=None):
    """Grant-by-unit rows at one level, with listed status and the outcomes."""
    u = unit_table(mem, col)
    rounds = g[["div", "t"]].drop_duplicates()
    st = unit_status(mem, col, u, rounds)
    side = "univ" if col == "univ" else "unit"
    lk = links(pd.unique(np.concatenate([g[f"own_{side}"], people[side]])), u, level, alias or {})
    rows = g.merge(u, on="div").merge(st, on=["uid", "t"])
    own = g[["GrantNumber", f"own_{side}"]].merge(lk, left_on=f"own_{side}", right_on="key")
    rows = rows.merge(
        own[["GrantNumber", "uid"]].drop_duplicates().assign(own=1), on=["GrantNumber", "uid"], how="left"
    )
    rows = rows[rows["own"].isna()].drop(columns="own")
    tie = people.merge(lk, left_on=side, right_on="key")[["GrantNumber", "uid", "role", "dated", "member"]]
    for name, keep in {
        "co": (tie["role"] == "co-applicant") & ~tie["member"],
        "any": ~tie["member"],
        "co_dated": (tie["role"] == "co-applicant") & ~tie["member"] & tie["dated"],
        "any_dated": ~tie["member"] & tie["dated"],
        "any_with_members": pd.Series(True, index=tie.index),
    }.items():
        hit = tie.loc[keep, ["GrantNumber", "uid"]].drop_duplicates().assign(**{name: 1})
        rows = rows.merge(hit, on=["GrantNumber", "uid"], how="left")
        rows[name] = rows[name].fillna(0)
    rows["same_univ"] = rows["key"].str.split("|").str[0] == rows["own_unit"].str.split("|").str[0]
    return rows, u


def within(v: np.ndarray, a: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted residual of v on two sets of effects, by alternating projections."""
    v = v.copy()
    wa, wb = np.bincount(a, w), np.bincount(b, w)
    wa[wa == 0], wb[wb == 0] = 1, 1
    for _ in range(200):
        shift = np.bincount(a, w * v) / wa
        v -= shift[a]
        shift_b = np.bincount(b, w * v) / wb
        v -= shift_b[b]
        if max(np.abs(shift).max(), np.abs(shift_b).max()) < 1e-10:
            break
    return v


def slope(y, x, a, b, w) -> float:
    xr = within(x, a, b, w)
    return float((w * xr * within(y, a, b, w)).sum() / (w * xr * xr).sum())


def estimate(rows: pd.DataFrame, outcome: str, cluster: str, reps: int = REPS) -> dict:
    """Listed coefficient with grant and unit-by-division effects; interval from resampling clusters."""
    d = rows[rows["listed"] >= 0]
    y, x = d[outcome].to_numpy(float), d["listed"].to_numpy(float)
    a, b = pd.factorize(d["GrantNumber"])[0], pd.factorize(d["uid"])[0]
    c = pd.factorize(d[cluster])[0]
    n_c = c.max() + 1
    beta = slope(y, x, a, b, np.ones(len(d)))
    rng = np.random.default_rng(SEED)
    draws, rate = [], []
    for _ in range(reps):
        w = rng.multinomial(n_c, np.full(n_c, 1 / n_c))[c].astype(float)
        draws.append(slope(y, x, a, b, w))
        rate.append((w * x * y).sum() / (w * x).sum())
    draws, rate = np.array(draws), np.array(rate)
    se = draws.std(ddof=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    # In the percentage, the estimate and the rate at listed units come from the same resample.
    rel_lo, rel_hi = np.percentile(draws / rate, [2.5, 97.5]) if (rate > 0).all() else (np.nan, np.nan)
    moves = d.groupby("uid")["listed"].nunique()
    # Listed units per grant turn the excess per listed unit into excess ties per grant; the conversion uses
    # the unrounded estimate and interval.
    per_grant = x.sum() / d["GrantNumber"].nunique()
    return {
        "rows": len(d),
        "grants": d["GrantNumber"].nunique(),
        "units": d["uid"].nunique(),
        "units_that_switch": int((moves > 1).sum()),
        "clusters": int(n_c),
        "rows_listed": int(x.sum()),
        "ties_listed": int(y[x == 1].sum()),
        "rate_listed_per_1000": 1000 * y[x == 1].mean(),
        "rows_off": int((x == 0).sum()),
        "ties_off": int(y[x == 0].sum()),
        "rate_off_per_1000": 1000 * y[x == 0].mean(),
        "estimate_per_1000": 1000 * beta,
        "se_per_1000": 1000 * se,
        "lo_per_1000": 1000 * lo,
        "hi_per_1000": 1000 * hi,
        "mde80_per_1000": 1000 * 2.8 * se,
        "listed_per_grant": per_grant,
        "estimate_per_1000_grants": 1000 * beta * per_grant,
        "lo_per_1000_grants": 1000 * lo * per_grant,
        "hi_per_1000_grants": 1000 * hi * per_grant,
        "estimate_pct_listed": 100 * beta / y[x == 1].mean(),
        "lo_pct_listed": 100 * rel_lo,
        "hi_pct_listed": 100 * rel_hi,
    }


def runs_of(rows: pd.DataFrame, col: str, level: str) -> list:
    """The estimates at one level that resample units: label, outcome and rows."""
    runs = [("co-applicant", "co", rows), ("co-applicant or project partner", "any", rows)]
    if col == "unit" and level == "exact":
        runs += [
            ("co-applicant, dated institutes only", "co_dated", rows),
            ("co-applicant or project partner, dated institutes only", "any_dated", rows),
            ("co-applicant, unit at another research institution", "co", rows[~rows["same_univ"]]),
            (
                "co-applicant, another unit of the applicant's research institution",
                "co",
                rows[rows["same_univ"]],
            ),
        ]
    return runs


def event_time(rows: pd.DataFrame, u: pd.DataFrame, mem: pd.DataFrame, level: str, host: pd.DataFrame):
    """Ties to a unit before its one member takes office, during the term and after it ends."""
    one = mem[mem["unit"] != ""].groupby(["unit", "div"]).filter(lambda x: len(x) == 1)
    one = one.assign(entry=one["start"].fillna(one["estart"]))
    one = one[(one["first"] > 2013) & one["entry"].notna()]
    one = one.merge(u, left_on=["unit", "div"], right_on=["key", "div"])
    base = rows.groupby(["div", "t"])["any"].mean().rename("bench_any").reset_index()
    base["bench_co"] = rows.groupby(["div", "t"])["co"].mean().to_numpy()
    d = rows.merge(one[["uid", "entry", "end", "last", "PersonNumber"]], on="uid").merge(
        base, on=["div", "t"]
    )
    since, left = d["t"] - d["entry"] + DAY, d["t"] - d["end"] - DAY
    known_exit = d["end"].notna()
    d["bin"] = np.select(
        [
            (since >= -3) & (since < 0),
            (since >= 0) & (d["listed"] == 1),
            known_exit & (left > 0) & (left <= 3),
        ],
        ["3 years before taking office", "in office", "3 years after leaving"],
        default="",
    )
    d = d[d["bin"] != ""]
    out = d.groupby("bin").agg(
        units=("uid", "nunique"),
        rows=("uid", "size"),
        ties_co=("co", "sum"),
        ties_any=("any", "sum"),
        rate_co=("co", "mean"),
        rate_any=("any", "mean"),
        bench_co=("bench_co", "mean"),
        bench_any=("bench_any", "mean"),
    )
    for col in ("rate_co", "rate_any", "bench_co", "bench_any"):
        out[col] *= 1000
    out["ratio_co"], out["ratio_any"] = out["rate_co"] / out["bench_co"], out["rate_any"] / out["bench_any"]
    # Grants hosted at the unit's own spelling by people other than the member: if the spelling itself only
    # exists around the term, an excess during the term would be a naming artifact.
    seen = (
        d[["uid", "t", "bin", "PersonNumber"]]
        .drop_duplicates()
        .merge(u[["uid", "key", "div"]], on="uid")
        .merge(host, left_on=["key", "div", "t"], right_on=["own_unit", "div", "t"], how="left")
    )
    seen["hosted"] = seen["GrantNumber"].notna() & (seen["applicant"] != seen["PersonNumber"])
    per_round = seen.groupby(["uid", "t", "bin"])["hosted"].sum().groupby("bin").mean()
    out["grants_hosted_at_the_spelling_per_unit_round"] = per_round
    out.insert(0, "match", level)
    order = ["3 years before taking office", "in office", "3 years after leaving"]
    return out.reindex(order).reset_index()


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    g, p = read_tables()
    own = own_grants(g, p)
    g = g[
        (g["FundingInstrumentPublished"] == "Project funding") & g["MainDiscipline_Level1"].isin(DISC)
    ].copy()
    n_all = len(g)
    g = g[g["CallEndDate"].notna()].copy()
    g["div"] = g["MainDiscipline_Level1"].map(DISC)
    g["own_unit"] = [unit_key(a, b) for a, b in zip(g["ResearchInstitution"], g["Institute"], strict=True)]
    g["own_univ"] = g["ResearchInstitution"].fillna("")
    lead = explode(p, "ResponsibleApplicantGrantNumber").rename(columns={"PersonNumber": "applicant"})
    g = g.merge(lead.drop_duplicates("GrantNumber"), on="GrantNumber", how="left")
    g = g[["GrantNumber", "div", "t", "own_unit", "own_univ", "applicant", "State"]]
    long = g[(g["t"] >= 2011) & (g["t"] < 2024.85)]
    main_g = long[long["t"] >= 2015]
    say(f"project-funding grants in divisions I-III: {n_all}; without a call deadline {n_all - len(g)}")
    say(
        f"call deadlines 2015-01 to 2024-10: {len(main_g)} grants in {main_g.groupby(['div', 't']).ngroups} "
        f"division-rounds; all are funded grants (states: {main_g['State'].value_counts().to_dict()})"
    )

    mem = pd.read_csv(OUT / "members.csv")
    mem["unit"], mem["univ"] = mem["unit"].fillna(""), mem["univ"].fillna("")
    people = pd.read_parquet(OUT / "person_units.parquet")
    people["dated"] = people["source"] == DATED
    people["member"] = people["PersonNumber"].isin(mem["PersonNumber"].dropna())
    people = people[people["GrantNumber"].isin(long["GrantNumber"])]
    alias = {}
    for m in mem[mem["PersonNumber"].notna() & (mem["unit"] != "")].itertuples():
        mine = own[(own["PersonNumber"] == m.PersonNumber) & own["t"].between(m.first - 3, m.last + 1)]
        keys = {unit_key(a, b) for a, b in zip(mine["ResearchInstitution"], mine["Institute"], strict=True)}
        alias.setdefault((m.unit, m.div), set()).update(keys - {""})

    built, est, stored = {}, [], []
    for label, col, level in SPECS:
        rows, u = build(long, people, mem, col, level, alias)
        built[label] = (rows, u)
        rows = rows[rows["t"] >= 2015]
        if PAST:
            early = int(((rows["listed"] == 0) & ~rows["past"]).sum())
            say(f"\n{label}: off-roster rows before any member of the unit took office, left out: {early}")
            rows = rows[(rows["listed"] != 0) | rows["past"]]
        rows = rows.assign(cluster=rows["key"], round=rows["div"] + rows["t"].round(2).astype(str))
        say(
            f"\n{label}: {len(u)} unit-divisions ({u['key'].nunique()} units); rows {len(rows)}; "
            f"unsettled rows left out {(rows['listed'] < 0).sum()}"
        )
        stored.append(rows[ROWS].assign(level=label))
        for name, outcome, d in runs_of(rows, col, level):
            r = estimate(d, outcome, "cluster")
            est.append({"level": label, "outcome": name, "resampled": "units"} | r)
            say(
                f"  {name}: listed {r['ties_listed']}/{r['rows_listed']} = {r['rate_listed_per_1000']:.2f} "
                f"per 1,000; off-roster {r['ties_off']}/{r['rows_off']} = {r['rate_off_per_1000']:.2f}; "
                f"estimate {r['estimate_per_1000']:+.2f} "
                f"({r['lo_per_1000']:+.2f} to {r['hi_per_1000']:+.2f}); "
                f"minimum detectable {r['mde80_per_1000']:.2f}; units that switch {r['units_that_switch']} "
                f"of {r['units']}"
            )
            say(
                f"    per 1,000 grants: {r['estimate_per_1000_grants']:+.2f} "
                f"({r['lo_per_1000_grants']:+.2f} to {r['hi_per_1000_grants']:+.2f}), "
                f"at {r['listed_per_grant']:.3f} listed units per grant"
            )
            say(
                f"    % of the listed rate: {r['estimate_pct_listed']:+.1f} "
                f"({r['lo_pct_listed']:+.1f} to {r['hi_pct_listed']:+.1f})"
            )
        if level == "exact":
            r = estimate(rows, "co", "round")
            est.append({"level": label, "outcome": "co-applicant", "resampled": "division-rounds"} | r)
            say(
                f"  co-applicant, resampling {r['clusters']} division-rounds instead: "
                f"{r['lo_per_1000']:+.2f} to {r['hi_per_1000']:+.2f}"
            )
        ok = rows[rows["listed"] >= 0]
        took = ok.groupby("listed")[["any", "any_with_members"]].sum()
        say(
            "  ties that are a council member, removed: listed "
            f"{int(took.loc[1, 'any_with_members'] - took.loc[1, 'any'])}, off-roster "
            f"{int(took.loc[0, 'any_with_members'] - took.loc[0, 'any'])}"
        )
        tied = ok[ok["any"] == 1].groupby("listed")["any_dated"].mean()
        say(
            f"  ties read from a dated institute: listed {tied.get(1, np.nan):.2f}, off-roster "
            f"{tied.get(0, np.nan):.2f}"
        )
    pd.DataFrame(est).round(3).to_csv(RES / f"use_estimates{TAG}.csv", index=False)
    if PAST:  # the shares and event-time views below do not depend on the comparison rows
        pd.concat(stored).to_parquet(RES / f"use_rows{TAG}.parquet", index=False)
        (RES / f"use_summary{TAG}.txt").write_text("\n".join(LINES) + "\n")
        return

    # Missing and undated institutes of the people on the grants each arm is built from.
    win = people[people["GrantNumber"].isin(main_g["GrantNumber"])].copy()
    win["missing"], win["record"] = win["unit"] == "", (win["unit"] != "") & ~win["dated"]
    per_grant = win.groupby("GrantNumber")[["missing", "record"]].mean().reset_index()
    rows = built["institute, same unit key"][0]
    arm = rows[(rows["t"] >= 2015) & (rows["listed"] >= 0)].merge(per_grant, on="GrantNumber")
    say("\nshare of a grant's co-applicants and partners with no institute, and with only the person record,")
    say("averaged over rows by arm (0 off-roster, 1 listed):")
    say(arm.groupby("listed")[["missing", "record"]].mean().round(4).to_string())
    win = win.merge(main_g[["GrantNumber", "t"]].assign(year=main_g["t"].astype(int)), on="GrantNumber")
    say("the same shares by deadline year, and the share of rows that are listed:")
    by_year = win.groupby("year")[["missing", "record"]].mean()
    by_year["listed_rows"] = arm.assign(year=arm["t"].astype(int)).groupby("year")["listed"].mean()
    say(by_year.round(3).to_string())

    host = long[["GrantNumber", "own_unit", "div", "t", "applicant"]]
    views = [
        event_time(*built[label], mem, label, host)
        for label in ("institute, same unit key", "institute, nested unit")
    ]
    ev = pd.concat(views)
    ev.round(3).to_csv(RES / "use_event_time.csv", index=False)
    say("\nevent time, units with one member who joined after 2013 with a known date; rates per 1,000 rows;")
    say("bench = mean rate over all member units in the same division-round:")
    say(ev.round(2).to_string(index=False))
    (RES / "use_summary.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
