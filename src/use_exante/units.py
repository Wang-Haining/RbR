"""Unit tables of the NIH test for use with both groups read from the rosters before the due date.

    uv run python -I src/use_exante/units.py

A unit is one application and one school of an outside institution (the institution itself where its award
records name fewer than two schools). Reads the member tables of build/use_members.py and
build/use_history.py (out/use_members), the award records by school (out/dept_rule/pi_dept.parquet) and the
unit table of the main test (out/open/strategic_B_past_school/units.parquet, build/strategic_full.py). For
funded applications with a co-PI at another institution it writes under out/use_exante:

main.parquet          the main test: standing reviewers of the meeting who held a standing seat in the year
                      before the due date (listed) against former standing reviewers absent from the meeting
                      (off-roster), fit from the papers of the five years before the meeting. The table is
                      built here from the member tables and must equal that of strategic_full.py row for row.
main_due_fit.parquet  the units and members of the main test, fit from the papers of the five years before
                      the due date.
due.parquet           both groups from the rosters before the due date: everyone with a standing seat on the
                      study section in the year before the due date (listed), whether or not they sat at the
                      meeting, against former standing reviewers with no listing in that year, a last
                      standing seat one to three years before the due date and one institution on their
                      roster lines of those three years (off-roster), at institutions with no one on the
                      rosters of that year. Fit, ties, institutions, schools and unit size are dated before
                      the due date. What happened at the meeting is carried for description only: the role
                      of the unit's highest-fit reviewer (best_where) and whether any reviewer of the unit
                      sat as a standing reviewer (any_standing). Listed units also carry what the rosters
                      showed about their highest-fit reviewer before the due date: whether the last standing
                      seat was at the study section's last meeting before the due date (on_latest), the days
                      from the first standing seat to the due date (tenure), and the reviewer's seats and
                      the study section's meetings in the year before the due date (seats_1y, meetings_1y).
pairs.parquet         every application and institution of these tables, the input of build/use_prior.py
units.log             the counts of each table
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import school_units as su  # noqa: E402
from paths import OUT, OUT_PAST  # noqa: E402

MEMBERS, UNITS = OUT / "use_members", OUT / "use_exante"
MAIN = OUT_PAST / "strategic_B_past_school" / "units.parquet"
BAND_EDGES, BAND_NAMES = [0, 3, 10, np.inf], ["1-3", "4-10", "11+"]
DAY = np.timedelta64(1, "D")
KNOWN = ("on_latest", "tenure", "seats_1y", "meetings_1y")  # of the highest-fit reviewer, before the due date
CHECKED = ["cid", "unit", "arm", "rank_eq", "n_prof", "hit", "hit_inst", "hit_lo", "um", "sch", "inst_size",
           "band", "size5", "pf5", "agenda", "code", "fy"]  # fmt: skip


class Sizes:
    """PIs with an award record in a unit over three fiscal years."""

    def __init__(self, pi_dept: Path) -> None:
        D = pd.read_parquet(pi_dept, columns=["pi_id", "fy", "cid", "school"])
        D = D[D["cid"] != ""]
        D["m"] = D["school"].map(su.AWARD_MASK).fillna(0).astype(np.int64)
        self.rec = {c: (v["fy"].values, v["pi_id"].values, v["m"].values) for c, v in D.groupby("cid")}
        self.fy_last, self.cache = int(D["fy"].max()), {}

    def count(self, cid: str, um: int, last_fy: int) -> int:
        key = (cid, um, last_fy)
        if key not in self.cache:
            v, n = self.rec.get(cid), 0
            if v is not None:
                w = (v[0] >= last_fy - 2) & (v[0] <= last_fy)
                if um and um != su.ALL:
                    w &= (v[2] & um) > 0
                n = len(np.unique(v[1][w]))
            self.cache[key] = n
        return self.cache[key]

    def around(self, cid: str, um: int, fy: int) -> int:
        """The fiscal year of the award, the one before and the one after, as strategic_full.py."""
        return self.count(cid, um, min(fy + 1, self.fy_last))

    def before(self, cid: str, um: int, day: np.datetime64) -> int:
        """The three fiscal years completed before day (a fiscal year ends on 30 September)."""
        d = pd.Timestamp(day)
        return self.count(cid, um, d.year if (d.month, d.day) >= (10, 1) else d.year - 1)


def load() -> dict:
    """The member tables, with the seat history joined to the members listed before the due date."""
    T = {k: pd.read_parquet(MEMBERS / f"{k}.parquet") for k in ("apps", "copis", "members_meeting")}
    A = T["apps"]
    A["due"] = A["due"].values.astype("datetime64[D]")
    A["outside"] = A["ext"].map(len) > 0
    H = pd.read_parquet(MEMBERS / "history.parquet")
    V = pd.read_parquet(MEMBERS / "members_due.parquet")
    V = V.merge(H, on=["project_num", "person"], how="left", validate="one_to_one")
    assert V.loc[V["vis"], "first_standing"].notna().all()
    T["members_due"] = V
    for k in ("members_meeting", "members_due"):
        T[k]["ord"] = np.arange(len(T[k]))
    T["sizes"] = Sizes(OUT / "dept_rule" / "pi_dept.parquet")
    return T


def by_school(M: pd.DataFrame, st: str, mk: str) -> pd.DataFrame:
    """uid, um and sch of each member, as by_school() of strategic_full.py: within an application the
    schools of an institution that share a part are one unit; a member with no known school is the unit
    `institution|?`."""
    cid = M["cid"].to_numpy(dtype=object)
    s, k, multi = M[st].to_numpy(), M[mk].to_numpy(np.int64), M["multi"].to_numpy()
    uid, um = cid.copy(), np.full(len(M), su.ALL, np.int64)
    sch = np.full(len(M), "one unit", object)
    unk = multi & (s < 2)
    uid[unk], um[unk], sch[unk] = [c + "|?" for c in cid[unk]], 0, "unknown"
    kn = np.flatnonzero(multi & (s >= 2))
    um[kn], sch[kn] = k[kn], "school"
    g = pd.DataFrame({"a": M["project_num"].to_numpy()[kn], "c": cid[kn], "k": k[kn], "i": kn})
    several = g.groupby(["a", "c"])["k"].transform("nunique") > 1
    for _, x in g[several].groupby(["a", "c"], sort=False):
        comp = su.components(set(x["k"]))
        um[x["i"].to_numpy()] = [next(q for q in comp if q & m) for m in x["k"]]
    names = {m: su.name(int(m)) for m in np.unique(um[kn])}
    uid[kn] = [f"{c}|{names[m]}" for c, m in zip(cid[kn], um[kn], strict=True)]
    return M.assign(uid=uid, um=um, sch=sch)


def ranks(M: pd.DataFrame, base: np.ndarray, sim: str = "sim") -> tuple:
    """1 + the number of base members of the same application with a higher fit; the number of scored base
    members of the application; and their third-highest fit. base marks the rows of the ranking pool."""
    app = M["project_num"].astype("category").cat.codes.to_numpy()
    v = M[sim].to_numpy(float)
    out, n, third = np.full(len(M), np.nan), np.zeros(len(M), int), np.full(len(M), np.nan)
    order = np.argsort(app, kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(app[order])) + 1):
        x = v[idx]
        pool = np.sort(x[base[idx] & ~np.isnan(x)])
        n[idx] = len(pool)
        if len(pool) >= 3:
            third[idx] = pool[-3]
        ok = ~np.isnan(x)
        out[idx[ok]] = 1 + len(pool) - np.searchsorted(pool, x[ok], side="right")
    return out, n, third


def build(M: pd.DataFrame, A: pd.DataFrame, C: pd.DataFrame, blocked: str, copi: tuple) -> pd.DataFrame:
    """Units from members. M: project_num, cid, multi, kind (on, unseen, on_other, past), focal, tied,
    rank_eq, n_prof, school columns st and mk, ord. blocked: the column of A listing the institutions that
    give no off-roster unit. copi: the school columns of the co-PIs in C."""
    M = M.merge(A[["project_num", "cid"]].rename(columns={"cid": "cid_app"}), on="project_num")
    M = M[(M["cid"] != "") & (M["cid"] != M["cid_app"])].sort_values("ord")
    M = by_school(M, "st", "mk")
    M = M[~M.groupby(["project_num", "cid"])["tied"].transform("any")]  # a tied member: no unit there
    g = M.groupby(["project_num", "uid"], sort=False)
    has_focal, has_on = (
        g["focal"].transform("any"),
        (M["kind"] == "on").groupby([M["project_num"], M["uid"]]).transform("any"),
    )
    all_unseen = (M["kind"] == "unseen").groupby([M["project_num"], M["uid"]]).transform("all")
    B = (
        A[["project_num", blocked]]
        .explode(blocked)
        .dropna()
        .rename(columns={blocked: "cid"})
        .assign(blk=True)
    )
    M = M.merge(B.drop_duplicates(), on=["project_num", "cid"], how="left")
    blk = M["blk"].fillna(False).to_numpy(bool)
    hf, ho, au = has_focal.to_numpy(), has_on.to_numpy(), all_unseen.to_numpy()
    unit = np.where(ho, "on", np.where(hf & au, "unseen", np.where(~hf & ~blk, "off", "")))
    M = M.assign(unit=unit)
    el = M[(M["unit"] != "") & ((M["unit"] != "on") | (M["kind"] == "on"))]
    arm = el.groupby(["project_num", "uid"])["kind"].agg(lambda s: "/".join(sorted(set(s)))).rename("arm")
    best = el.sort_values(["project_num", "uid", "rank_eq", "ord"], na_position="last", kind="stable")
    best = best.drop_duplicates(["project_num", "uid"]).rename(columns={"where": "best_where"})
    seat = (el["where"] == "standing").groupby([el["project_num"], el["uid"]]).any().rename("any_standing")
    keep = ["project_num", "cid", "unit", "rank_eq", "n_prof", "uid", "um", "sch", "multi", "sim", "sim3"]
    keep += [c for c in KNOWN if c in best.columns]  # of the unit's highest-fit reviewer
    U = (
        best[[*keep, "best_where"]]
        .merge(arm, on=["project_num", "uid"])
        .merge(seat, on=["project_num", "uid"])
    )
    U.loc[U["unit"] != "off", "arm"] = U["unit"]
    U = U.merge(A[["project_num", "seq", "agenda", "code", "fy", "due"]], on="project_num")
    U = U.sort_values(["seq", "uid"], kind="stable").reset_index(drop=True)
    co = {k: list(zip(v[copi[0]], v[copi[1]], strict=True)) for k, v in C.groupby(["project_num", "cid"])}
    hit_inst, hit, hit_lo = np.zeros(len(U), bool), np.zeros(len(U), bool), np.zeros(len(U), bool)
    for i, (pn, c, m, mu) in enumerate(zip(U["project_num"], U["cid"], U["um"], U["multi"], strict=True)):
        x = co.get((pn, c))
        if x is None:
            continue
        hit_inst[i] = True
        if not mu:
            hit[i] = hit_lo[i] = True
        elif not m:
            hit[i] = True
        else:
            hit[i] = any(s < 2 or (k & m) for s, k in x)
            hit_lo[i] = any(s >= 2 and (k & m) for s, k in x)
    return U.assign(hit_inst=hit_inst, hit=hit, hit_lo=hit_lo).drop(columns="multi")


def finish(U: pd.DataFrame, size: list) -> pd.DataFrame:
    """Unit size, fit band and the fifths of size and paper count, within the table as given."""
    U = U.assign(inst_size=size)
    band = pd.cut(U["rank_eq"], BAND_EDGES, labels=BAND_NAMES).astype(object)
    U["band"] = band.where(U["rank_eq"].notna(), "unscored").astype(str)
    U["size5"] = pd.qcut(U["inst_size"].rank(method="first"), 5, labels=False)
    U["pf5"] = pd.qcut(U["n_prof"].rank(method="first"), 5, labels=False)
    return U


def main_units(T: dict, due_fit: bool = False) -> pd.DataFrame:
    """The units of the main test; with due_fit, the same members with fit from the papers of the five years
    before the due date, ranked among the meeting's standing reviewers scored the same way."""
    A = T["apps"]
    A = A[A["in_test_e0"] & A["outside"]]
    M = T["members_meeting"]
    M = M[M["project_num"].isin(set(A["project_num"]))].assign(focal=lambda d: d["where"] == "focal")
    if due_fit:
        M = M.assign(sim=M["sim_due"], n_prof=M["n_prof_due"])
        M["rank_eq"], n, M["sim3"] = ranks(M, M["focal"].to_numpy())
        M = M[n >= 5]
        A = A[A["project_num"].isin(set(M["project_num"]))]
    else:
        again, _, M["sim3"] = ranks(M, M["focal"].to_numpy())
        same = (again == M["rank_eq"]) | (np.isnan(again) & M["rank_eq"].isna())
        assert same.all(), "a rank computed from the member table differs from the rank of the main test"
    U = build(M, A, T["copis"], "meeting_cids_any", ("st_md", "mk_md"))
    S = T["sizes"]
    return finish(U, [S.around(c, m, f) for c, m, f in zip(U["cid"], U["um"], U["fy"], strict=True)])


def due_units(T: dict) -> pd.DataFrame:
    """Units with both groups read from the rosters before the due date."""
    A = T["apps"]
    A = A[A["outside"]]
    M = T["members_due"]
    M = M[M["project_num"].isin(set(A["project_num"]))].merge(A[["project_num", "due"]], on="project_num")
    due = M["due"].to_numpy("datetime64[D]")
    seat = M["last_standing"].to_numpy("datetime64[D]")
    latest = M.groupby("project_num")["last_standing"].transform("max").to_numpy("datetime64[D]")
    M["on_latest"] = seat == latest
    M["tenure"] = (M["due"] - M["first_standing"]).dt.days  # missing for reviewers not listed in that year
    listed = M["vis"].to_numpy()
    recent = M["last_any"].to_numpy("datetime64[D]") >= (due - 365 * DAY)
    M = M[listed | (~recent & M["stable"].to_numpy())].copy()
    M["rank_eq"], n, M["sim3"] = ranks(M, M["vis"].to_numpy())
    M = M[n >= 5]
    # ties through a PI placed elsewhere than the reviewer's institution, as in the main test
    M["tied"] = M["inst_ror"] | M["co_else"] | M["name_else"] | M["g_else"]
    M["kind"], M["focal"] = np.where(M["vis"], "on", "past"), M["vis"]
    M["st"], M["mk"] = M["st_b"], M["mk_b"]  # schools from roster lines and award records before the due date
    A = A[A["project_num"].isin(set(M["project_num"]))].copy()
    U = build(M, A, T["copis"], "vis_cids_any", ("st_Tb", "mk_Tb"))
    S = T["sizes"]
    return finish(U, [S.before(c, m, d) for c, m, d in zip(U["cid"], U["um"], U["due"], strict=True)])


UNITS.mkdir(parents=True, exist_ok=True)
T = load()
A = T["apps"]
log = [
    f"applications {len(A)} | with a co-PI at another institution {int(A['outside'].sum())} | of them in "
    f"the main test before the roster condition {int((A['in_test'] & A['outside']).sum())}, with five "
    f"scored standing reviewers at the meeting {int((A['in_test_e0'] & A['outside']).sum())}"
]
U = main_units(T)
P = pd.read_parquet(MAIN).reset_index(drop=True)
same = len(U) == len(P) and (U["project_num"].values == P["project_num"].values).all()
same = same and (U["uid"].values == P["uid"].values).all()
bad = {}
if same:
    for c in CHECKED:
        x, y = U[c].values, P[c].values
        eq = (x == y) | (pd.isna(x) & pd.isna(y))
        if not eq.all():
            bad[c] = int((~eq).sum())
log.append(
    f"main: {len(U)} units from the member tables, {len(P)} in the table of strategic_full.py; same rows in "
    f"the same order {same}; columns that differ {bad or 'none'}"
)
assert same and not bad, log[-1]
tables = {"main": U, "main_due_fit": main_units(T, due_fit=True), "due": due_units(T)}
pairs = []
for k, U in tables.items():
    U.to_parquet(UNITS / f"{k}.parquet", index=False)
    top = U[U["band"] == "1-3"].groupby("unit")["hit"].agg(["size", "sum"])
    log.append(
        f"{k}: units {len(U)}, applications {U['project_num'].nunique()}, top band "
        + ", ".join(f"{u} {int(r['sum'])}/{int(r['size'])}" for u, r in top.iterrows())
    )
    pairs.append(U[["project_num", "cid"]])
pairs = pd.concat(pairs).drop_duplicates()
pairs.to_parquet(UNITS / "pairs.parquet", index=False)
log.append(f"pairs of application and institution {len(pairs)}")
(UNITS / "units.log").write_text("\n".join(log) + "\n")
print("\n".join(log))
