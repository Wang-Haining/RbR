"""Candidate team members by collaboration distance, for every reviewer of the split index (NIH).

    COI_SRC=<copy of src/> COI_WORK=<work folder of its own> COPI=B SUPP_OUT=<new folder> uv run python -I src/supplementary/named_reviewer/due_tiers.py

The panel-fit run knows, for each reviewer on the meeting roster and on the rosters before the due date, whether
the reviewer's unit holds a candidate team member (out/school_rule/units.parquet, section 5 of school_rule.py).
This script repeats that section and adds two narrower sets of candidates, as build/collab_distance.py defines
them on papers of at most 20 authors published before the application's due date: `d1`, a candidate who has
coauthored with a PI of the application, and `d2`, one who has done so or shares a coauthor with a PI (the
shared coauthor is not a PI of the application, the candidate or the reviewer).

It runs school_rule.py up to its section 5 and the set-up of build/collab_distance.py unchanged. COI_WORK must
be a work folder whose out/school_rule is a folder of its own, because the first sections of school_rule.py
write their tables there. Writes SUPP_OUT/tiers.parquet: project_num, person, kind, uid, tie, cand, d2, d1,
n_cand, n_cand_linked (candidates of the unit joined to an author record, the only ones whose papers can be
seen) and app_linked (a PI of the application is joined to one). Where app_linked is False or n_cand_linked
is 0, d1 and d2 are False because the distance could not be assessed. Stops unless uid, tie and cand equal
the stored units.parquet (STORED_UNITS).
"""

import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(os.environ["COI_SRC"])
DEST = Path(os.environ["SUPP_OUT"])
sys.path[:0] = [str(SRC), str(SRC / "build")]
MARK = "# ---------------------------------------------------------------- 5. units for the panel-fit run"
text = (SRC / "school_rule.py").read_text()
assert text.count(MARK) == 1
own = (Path(os.environ["COI_WORK"]) / "out" / "school_rule").resolve()
assert own != Path(os.environ["STORED_UNITS"]).resolve().parent, "out/school_rule must be a folder of its own"
ns = {"__file__": str(SRC / "school_rule.py"), "__name__": "setup"}
exec(compile(text.split(MARK)[0], str(SRC / "school_rule.py"), "exec"), ns)  # noqa: S102
dn = {"__file__": str(SRC / "build" / "collab_distance.py"), "__name__": "setup"}
exec((SRC / "build" / "collab_distance.py").read_text().split("A = pd.read_parquet(OC")[0], dn)  # noqa: S102
t0 = time.time()
MULTI, ALL, name, components = ns["MULTI"], ns["ALL"], ns["name"], ns["components"]
mday, ap_ag, ap_due, team, ai = ns["mday"], ns["ap_ag"], ns["ap_due"], ns["team"], ns["ai"]
rev_unit, cands_at, school_flags = ns["rev_unit"], ns["cands_at"], ns["school_flags"]
own_side, before, linked, aids_of, rev_aids, EMPTY = (
    dn[k] for k in ("own_side", "before", "linked", "aids_of", "rev_aids", "EMPTY")
)
IX = pd.read_parquet(
    ns["OUT"] / ("split" + ns["SFX"]) / "index.parquet", columns=["project_num", "person", "kind", "cid"]
)
GROUPS = IX.groupby("project_num", sort=False).indices
PER, KIND, CID = IX["person"].to_numpy(), IX["kind"].to_numpy(), IX["cid"].to_numpy()


def one(pn: str) -> list:
    rows = GROUPS[pn]
    day, agenda = mday[pn], ap_ag[pn]
    here = {}
    for m in team.get(pn, []):
        here.setdefault(m[0], []).append(m)
    pairs = {(PER[i], CID[i]) for i in rows if CID[i]}
    info = {(p, c): rev_unit(agenda, p, c, day) for p, c in pairs}
    comp = {}
    for c in {c for _, c in info if c in MULTI}:
        comp[c] = components({u[1] for (_, c2), u in info.items() if c2 == c and u[0] >= 2})
    due = np.datetime64(ap_due[pn], "D")
    own = [int(i) for i in ai.at[pn, "all_pi_ids"] if i is not None and not pd.isna(i)]
    app_l = any(p in linked for p in own)
    own_ids, own_nb = own_side(own, due)
    cc, dc, out = {}, {}, []
    for i in rows:
        person, kd, cid = PER[i], KIND[i], CID[i]
        if not cid:
            out.append((pn, person, kd, "", False, False, False, False, 0, 0, app_l))
            continue
        rs, rmk = info[person, cid]
        if cid not in MULTI:
            uid, um = cid, ALL
        elif rs >= 2:
            um = next(g for g in comp[cid] if g & rmk)
            uid = f"{cid}|{name(um)}"
        else:
            uid, um = f"{cid}|?{person}", 0
        tie = any(not (rs >= 2 and m[1] >= 2 and (rmk & m[2]) == 0) for m in here.get(cid, []))
        if cid not in cc:
            cc[cid] = cands_at(pn, cid)
        cand = cc[cid]
        hi = school_flags(rs, um, cand, cid, day)[1]
        d1 = d2 = False
        n_link = sum(int(c) in linked for c in cand[hi])
        if app_l and n_link:
            block = rev_aids.get(person, EMPTY)
            for c in cand[hi]:
                c = int(c)
                if c not in linked:
                    continue
                if c not in dc:
                    ca = aids_of.get(c, EMPTY)
                    first = bool(np.isin(ca, own_nb).any())
                    mid = EMPTY
                    if not first:
                        mid = np.intersect1d(own_nb, before(c, due), assume_unique=True)
                        mid = mid[~np.isin(mid, own_ids) & ~np.isin(mid, ca)]
                    dc[c] = (first, mid)
                first, mid = dc[c]
                if first:
                    d1 = d2 = True
                    break
                if not d2 and len(mid) and (~np.isin(mid, block)).any():
                    d2 = True
        out.append((pn, person, kd, uid, tie, bool(hi.any()), d2, d1, int(hi.sum()), n_link, app_l))
    return out


def chunk(pns: list) -> list:
    out = []
    for p in pns:
        out += one(p)
    return out


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    pns = list(GROUPS)
    if os.environ.get("COI_DRY"):
        pns = pns[-int(os.environ["COI_DRY"]) :]
    parts = [pns[i : i + 200] for i in range(0, len(pns), 200)]
    rows = []
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        for r in pool.imap_unordered(chunk, parts):
            rows += r
    T = pd.DataFrame(
        rows,
        columns=[
            "project_num",
            "person",
            "kind",
            "uid",
            "tie",
            "cand",
            "d2",
            "d1",
            "n_cand",
            "n_cand_linked",
            "app_linked",
        ],
    )
    print(f"rows {len(T)} [{time.time() - t0:.0f}s]", flush=True)
    U = pd.read_parquet(os.environ["STORED_UNITS"])
    keys = ["project_num", "person", "kind"]
    j = T.drop_duplicates(keys).merge(
        U.drop_duplicates(keys),
        on=keys,
        how="left" if os.environ.get("COI_DRY") else "outer",
        suffixes=("", "_stored"),
        indicator=True,
    )
    print("against the stored units:", j["_merge"].value_counts().to_dict(), flush=True)
    b = j[j["_merge"] == "both"]
    bad = {c: int((b[c] != b[c + "_stored"]).sum()) for c in ("uid", "tie", "cand")}
    print("rows that differ:", bad, flush=True)
    for kd, X in T[T["uid"] != ""].groupby("kind"):
        print(
            f"{kd}: rows on an institution {len(X)} | unit with a candidate {100 * X['cand'].mean():.2f}% |"
            f" within two hops {100 * X['d2'].mean():.2f}% | coauthor of a PI {100 * X['d1'].mean():.2f}%",
            flush=True,
        )
    assert not any(bad.values()), "the units differ from the stored ones"
    if not os.environ.get("COI_DRY"):
        assert (j["_merge"] == "both").all()
        T.to_parquet(DEST / "tiers.parquet", index=False)
        R = pd.read_parquet(
            os.environ["STORED_ROWS"], columns=["project_num", "person", "any_hi", "d1_hi", "d2_hi"]
        )
        m = T[T["kind"] == "meet"].merge(R, on=["project_num", "person"])
        print(
            f"meeting rows also in the stored opportunity rows {len(m)} | same flag: candidate"
            f" {100 * (m['cand'] == m['any_hi']).mean():.3f}%, within two hops"
            f" {100 * (m['d2'] == m['d2_hi']).mean():.3f}%, coauthor"
            f" {100 * (m['d1'] == m['d1_hi']).mean():.3f}%",
            flush=True,
        )
