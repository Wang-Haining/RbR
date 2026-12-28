"""MRC opportunity: does the organization of the highest-fit board member hold a candidate to add?

    uv run python -I src/mrc_opportunity.py

The same count as build/bbsrc_opportunity.py, on the four MRC research boards. The reviewers of an application
are the members on the board's list in force on the day of its meeting, each with the organization on that
list. Organizations are keyed as in the use test (src/uk_unified/uk_use_unified.py: base_key for a
Gateway to Research name, canon for a membership line), so a line that names two organizations belongs to
both. An application with an applicant among them is left out, and a ranked application has at least five
scored members. A member has a fixed tie when an organization of the member is the lead organization of the
application or the member coauthored with an applicant (the co flag of the fit pipeline). The highest-fit
member is the scored member with the highest fit and no fixed tie.

A candidate is the principal investigator of another application that the same board funded at a meeting
held in the two years before this application's closing date, whose lead organization is one of the
member's, and who is neither named on the application nor a member of the meeting. An award is an
application Gateway to Research holds, as for the applications themselves (the color that marks an award in
the outcome workbooks is missing from many sheets). The comparison is the mean over the members with no fixed
tie, the highest-fit one included. The outcome workbooks start in February 2017, so the two-year share is
for the applications whose two years lie within them; two boards lack the workbook of some meetings, whose
awards cannot enter the pool, so the share is also given for the boards with every workbook (three meetings
in each year from 2017 to 2021). The share with every earlier meeting as the pool is kept for reference.

Reads work_mrc/fit/{in/apps.parquet, out/use_pairs_all.parquet}, work_mrc/in/{members,refs,rounds}.csv and the
Gateway to Research records under work_mrc/gtr (mrc_gtr_fetch.py pool). Writes work_mrc/out/
opportunity_by_application.parquet and opportunity_summary.txt.
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
from paths import ROOT  # noqa: E402

NS: dict = {"__file__": str(HERE / "build" / "bbsrc_fit.py")}
exec(  # noqa: S102  norm of the fit pipeline
    (HERE / "build" / "bbsrc_fit.py").read_text().split("def people()")[0].replace("sys.argv[1]", "''"), NS
)
norm = NS["norm"]
W = ROOT / "work_mrc"
RAW = W / "gtr"
WINDOW = pd.Timedelta(days=730)
UNI = ROOT / "src" / "uk_unified" / "uk_use_unified.py"
KEYS: dict = {"__file__": str(UNI), "__name__": "uk_use_unified_keys"}
exec(UNI.read_text().split('KNOWN.discard("")')[0], KEYS)  # noqa: S102  organization keys of the use test
KEYS["KNOWN"].discard("")
base_key, canon = (
    KEYS["base_key"],
    KEYS["canon"],
)  # tuples of keys: of a Gateway to Research name, of a list line


def nk(last: str, first: str) -> str:
    return norm(last).replace("'", "") + "|" + (norm(first).split(" ") or [""])[0]


def initial_key(last: str, first: str) -> str:
    """Surname and first initial: the key build/bbsrc_opportunity.py uses to keep people out of the pool."""

    def f(x: str) -> str:
        return re.sub(
            r"[^a-z]", "", unicodedata.normalize("NFKD", x or "").encode("ascii", "ignore").decode().lower()
        )

    return f(last) + "|" + f(first)[:1]


def load(kind: str, key: str) -> dict:
    p = RAW / kind / f"{key}.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ---- members and the list in force on a day
M = pd.read_csv(W / "in" / "members.csv", dtype=str).fillna("")
M["nkey"] = [nk(a, b) for a, b in zip(M["last"], M["first"], strict=True)]
M["ikey"] = [initial_key(a, b) for a, b in zip(M["last"], M["first"], strict=True)]
M["okey"] = M["organisation"].map({o: canon(o) for o in M["organisation"].unique()})
M["date"] = pd.to_datetime(M["captured"])
M["from"] = pd.to_datetime(
    M["heading"].str.extract(r"from (\d+ \w+ \d{4})")[0], format="%d %B %Y", errors="coerce"
)
M = M.rename(columns={"board": "committee"})


def in_force(com: str, t: pd.Timestamp) -> pd.DataFrame | None:
    """Rows of the list in force at t, or None when no list of that membership year was captured."""
    m = M[(M["committee"] == com) & (M["from"] <= t)]
    if not len(m):
        return None
    m = m[m["from"] == m["from"].max()]
    april = pd.Timestamp(year=t.year - (t.month < 4), month=4, day=1)
    if m["from"].iat[0] < april:
        return None
    d = sorted(set(m["date"]))
    use = max([x for x in d if x <= t], default=d[0])
    return m[m["date"] == use].drop_duplicates("nkey")


# ---- applications, rounds, fit
A = pd.read_parquet(W / "fit" / "in" / "apps.parquet").set_index("app")
keys = {
    a: [base_key(x) for x in inst] for a, inst in A["institutions"].items()
}  # the lead organization is first
names = {a: {initial_key(p["last"], p["first"]) for p in json.loads(s)} for a, s in A["people"].items()}
full = {a: {nk(p["last"], p["first"]) for p in json.loads(s)} for a, s in A["people"].items()}
Q = pd.read_csv(W / "in" / "rounds.csv", dtype=str)
Q["round"] = Q["meeting"] + Q["board"]
Q = Q.set_index("round")
P = pd.read_parquet(W / "fit" / "out" / "use_pairs_all.parquet").drop(columns="okey")
P["nkey"] = P["nkey"].str.replace("'", "")
P = P[P["app"].isin(A.index)]  # the fit run also scored a meeting that has no dated round
assert set(P["round"]) <= set(Q.index)
P = P.drop_duplicates(["app", "nkey"])  # a member listed under two spellings of an organization has two rows

# ---- the pool: awards of each board, with the meeting day, the investigator and the lead organization
R = pd.read_csv(W / "in" / "refs.csv", dtype=str)
# meetings with an outcome workbook, by board and year: a board with three in each year has every workbook
per_year = R.drop_duplicates(["board", "meeting"])
per_year = per_year[per_year["meeting"].str[:4].between("2017", "2021")]
per_year = per_year.groupby(["board", per_year["meeting"].str[:4]]).size().unstack(fill_value=0)
complete = set(per_year.index[(per_year >= 3).all(axis=1)])
R = R[R["reference"].str.startswith("MR/")].drop_duplicates(["board", "reference"])
R = R[R["meeting"] < Q["closing"].max()[:7]]  # later meetings cannot precede any closing date
meets = {(b, m): pd.Timestamp(d) for b, m, d in zip(Q["board"], Q["meeting"], Q["meets"], strict=True)}
pool_rows, not_fetched, not_award, incomplete = [], 0, 0, 0
for b, m, ref in zip(R["board"], R["meeting"], R["reference"], strict=True):
    f = RAW / "projects" / f"{ref.replace('/', '_')}.json"
    if not f.exists():
        not_fetched += 1
        continue
    pr = json.loads(f.read_text())
    if not pr or not pr.get("links"):
        not_award += 1
        continue
    lead, pi = (), None
    for lk in pr["links"]["link"]:
        key = lk["href"].rsplit("/", 1)[-1]
        if lk["rel"] == "LEAD_ORG":
            lead = base_key(load("organisations", key).get("name") or "")
        elif lk["rel"] == "PI_PER":
            pi = load("persons", key)
    if not lead or not pi:
        incomplete += 1
        continue
    # a meeting without a dated round is placed on the last day of its month, the latest it can have met
    when = meets.get((b, m), pd.Timestamp(m + "-01") + pd.offsets.MonthEnd(0))
    ik = initial_key(pi.get("surname") or "", pi.get("firstName") or "")
    pool_rows += [(b, ref, when, ik, k) for k in lead]
assert not_fetched == 0, f"{not_fetched} references not looked up: run mrc_gtr_fetch.py pool to the end first"
POOL = pd.DataFrame(pool_rows, columns=["committee", "reference", "when", "ikey", "okey"])
pool = {k: g for k, g in POOL.groupby("committee")}
R["when"] = [
    meets.get((b, m), pd.Timestamp(m + "-01") + pd.offsets.MonthEnd(0))
    for b, m in zip(R["board"], R["meeting"], strict=True)
]
held = R.drop_duplicates(["board", "meeting"])
first_meeting = held.groupby("board")["when"].min().to_dict()


def has(app: str, com: str, due: pd.Timestamp, okey: tuple, out: set, window: bool) -> bool:
    if not okey:
        return False
    g = pool[com]
    g = g[g["okey"].isin(okey) & (g["reference"] != app) & (g["when"] < due)]
    if window:
        g = g[g["when"] >= due - WINDOW]
    return bool((~g["ikey"].isin(out)).any())


rec, stale, no_list, few, own = [], set(), 0, 0, 0
for app, X in P.groupby("app"):
    rnd, com = X["round"].iat[0], X["committee"].iat[0]
    due, met = pd.Timestamp(Q.at[rnd, "closing"]), pd.Timestamp(Q.at[rnd, "meets"])
    here = in_force(com, met)
    if here is None:
        stale.add(rnd)
        no_list += 1
        continue
    X = X.merge(here[["nkey", "ikey", "okey"]], on="nkey")  # the members of the meeting
    assert not X["nkey"].duplicated().any()
    if X["self"].any() or (full[app] & set(here["nkey"])):
        own += 1
        continue
    X = X[X["sim"].notna()].sort_values("sim", ascending=False)
    if len(X) < 5:
        few += 1
        continue
    same_org = pd.Series([bool(set(keys[app][0]) & set(k)) for k in X["okey"]], index=X.index)
    el = X[~(same_org | X["co"])]
    if not len(el):
        continue
    out = names[app] | set(here["ikey"])
    t = el["okey"].iat[0]
    covered = due - WINDOW >= first_meeting[com]
    last = held.loc[(held["board"] == com) & (held["when"] < due), "when"].max()
    rec.append(
        {
            "app": app,
            "round": rnd,
            "committee": com,
            "complete_board": com in complete,
            "days_since_meeting": (due - last).days,
            "n_scored": len(X),
            "n_no_tie": len(el),
            "target_okey": "; ".join(t),
            "t_earlier": has(app, com, due, t, out, False),
            "r_earlier": float(np.mean([has(app, com, due, o, out, False) for o in el["okey"]])),
            "t_two": float(has(app, com, due, t, out, True)) if covered else np.nan,
            "r_two": float(np.mean([has(app, com, due, o, out, True) for o in el["okey"]]))
            if covered
            else np.nan,
        }
    )
D = pd.DataFrame(rec)
OUT = W / "out"
OUT.mkdir(exist_ok=True)
D.to_parquet(OUT / "opportunity_by_application.parquet", index=False)
T = D[D["t_two"].notna()]
L = [
    f"pool: applications at meetings before the last closing date {len(R)} | not in Gateway to Research "
    f"{not_award} | awards {len(POOL) + incomplete}, with an investigator and a lead organisation "
    f"{len(POOL)}",
    "meetings with an outcome workbook, by board and year: "
    + "; ".join(f"{b} " + " ".join(str(v) for v in per_year.loc[b]) for b in per_year.index)
    + f" ({' '.join(per_year.columns)}) | boards with three in every year: {sorted(complete)}",
    f"meetings with a published closing date {len(Q)} of {Q['board'].nunique()} boards, held "
    f"{Q['meets'].min()[:7]} to {Q['meets'].max()[:7]} | first outcome workbook of a board "
    f"{min(first_meeting.values()):%Y-%m} to {max(first_meeting.values()):%Y-%m}",
    f"applications scored {P['app'].nunique()} | meetings without a list of that year {len(stale)} "
    f"{sorted(stale)} with {no_list} applications | an applicant is a member {own} | fewer than five "
    f"scored members {few} | ranked "
    f"with a member with no fixed tie {len(D)}",
    f"scored members per ranked application: median {D['n_scored'].median():.0f} | target organisation "
    f"missing {(D['target_okey'] == '').sum()} | days from the board's last meeting to the closing date: "
    f"minimum {D['days_since_meeting'].min()}, median {D['days_since_meeting'].median():.0f}",
    f"every earlier meeting as the pool: n {len(D)} | most qualified member {D['t_earlier'].mean():.1%} | "
    f"random member with no fixed tie {D['r_earlier'].mean():.1%}",
]
for lab, d in (
    ("four boards", T),
    (f"boards with every workbook ({', '.join(sorted(complete))})", T[T["complete_board"]]),
    ("the other boards", T[~T["complete_board"]]),
):
    L.append(
        f"two-year pool, {lab}: n {len(d)} in {d['round'].nunique()} meetings from {d['round'].min()[:7]} | "
        f"most qualified member {d['t_two'].mean():.1%} | random member with no fixed tie "
        f"{d['r_two'].mean():.1%}"
    )
(OUT / "opportunity_summary.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
