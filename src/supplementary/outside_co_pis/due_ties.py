"""Ties of the reviewers on the earlier rosters, by PI, for the applications with an outside co-PI (NIH).

    uv run python -I src/supplementary/outside_co_pis/due_ties.py        # after ties.py; raw tables, 10 minutes, 60 GB

The set-up of build/exante_full_roster.py up to its loop, without the embeddings. A reviewer sat on the study section in the year before the
due date; a tie is a paper of at most 20 authors in the three years before that date or a shared multi-PI award whose period overlaps them.
Writes due_ties.parquet (one row per reviewer with a tie and per PI behind it) and due_seats.parquet with the flag `free` of that script.
Gate: ties of all PIs together, the applicant institution (school rule) and the PIs' names give the same flag."""

import os
import sys
from pathlib import Path

os.environ.update(COPI="B", UNIT="school", USE_PAST="1", USE_ALL="1")
SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC), str(SRC / "build")]
O = Path(os.environ.get("COI_WORK", SRC.parent / "work")) / "out" / "supplementary" / "outside_co_pis"
O.mkdir(parents=True, exist_ok=True)
# ruff: noqa: E741, F821  (F821: the names below come from the exec-loaded set-up)
__file__ = str(SRC / "build" / "exante_full_roster.py")
_t = Path(__file__).read_text()
for _a, _b in (
    ("OUTE.mkdir(parents=True, exist_ok=True)\n", ""),
    ('W, have, Aemb = cc.load_embeddings("specter2", w, a)\n', ""),
):
    assert _t.count(_a) == 1, _a
    _t = _t.replace(_a, _b)
assert _t.count("\nmain_t = tgt[") == 1
exec(_t.split("\nmain_t = tgt[")[0])
PI_OA = (
    pd.read_csv(INP / "pi_oa.csv", dtype=str).groupby("pi_id")["oa_id"].agg(set).to_dict()
)  # as in strategic_full.py
TM = pd.read_parquet(O / "team.parquet")
outs = set(TM.loc[TM["role"] == "outside", "project_num"])
Z = pd.read_parquet(OUTP / "exante_full_B_school" / "seats_at_due_date.parquet")
Z = Z[Z["project_num"].isin(outs)].reset_index(drop=True)
say(
    f"applications with an outside co-PI {len(outs)} | with an earlier roster {Z['project_num'].nunique()} | reviewers {len(Z)}"
)
role = {(p, int(i)): x for p, i, x in zip(TM["project_num"], TM["pi_id"], TM["role"], strict=True)}
team = TM.groupby("project_num")["pi_id"].agg(lambda s: [int(x) for x in s]).to_dict()
works_of, rows, flag = {}, [], []
for pn, person, cid in zip(Z["project_num"], Z["person"], Z["cid"], strict=True):
    ap = ai.loc[pn]
    due = np.datetime64(ap["due"], "D")
    lo3, due_ts = due - np.timedelta64(3 * 365 + 1, "D"), pd.Timestamp(due)
    v = by_person.get(person, empty)
    v = v[(wdate[v] >= lo3) & (wdate[v] < due)] if len(v) else empty
    v = v[wres[v] & (wn[v] > 0) & (wn[v] <= 20)] if len(v) else empty
    inst = cid != "" and cid == ap["cid"] and bool(TIE_D.get((pn, person), True))
    name = name_of.get(person) in ap["pi_names"]
    any_ = False
    for y in team[pn]:
        if y not in works_of:
            works_of[y] = np.unique(
                np.concatenate([by_aid.get(x, empty) for x in PI_OA.get(str(y), set())] + [empty])
            )
        paper = bool(len(v)) and bool(np.isin(v, works_of[y]).any())
        award = any(
            g != pn and s0 < due_ts and (pd.isna(e0) or e0 > due_ts - YEAR * 3)
            for x in rev_pi.get(person, ())
            for s0, e0, g in joint.get((x, y), ())
        )
        if paper or award:
            any_ = True
            rows.append((pn, person, y, role[(pn, y)], paper, award))
    flag.append((inst, name, any_))
F_ = pd.DataFrame(flag, columns=["inst", "name", "tie"])
Z = pd.concat([Z, F_], axis=1)
Z.to_parquet(O / "due_seats.parquet", index=False)
pd.DataFrame(rows, columns=["project_num", "person", "pi_id", "role", "paper", "award"]).to_parquet(
    O / "due_ties.parquet", index=False
)
mine = ~(Z["inst"] | Z["name"] | Z["tie"])
say(
    f"free there {int(Z['free'].sum())} | rebuilt here {int(mine.sum())} | differ {int((mine != Z['free']).sum())} | tied only through the registry identifier of the applicant institution {int((mine & ~Z['free']).sum())}"
)
say("done")
