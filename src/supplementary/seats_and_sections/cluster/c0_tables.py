"""Compact copies of the tables every later step reads, from the set-up of build/strategic_full.py (cluster; person keys).

apps.parquet      every funded application of the study: dates, study section, contact PI, applicant institution, co-PIs with institution
copis.parquet     every co-PI with the institution at the due date, and whether it is another than the applicant's
rosters.parquet   one row per person and meeting: study section, date, person, role, institution
pos.parquet       award records of contact PIs at an institution of the study: PI, institution, date, study section, project
joint.parquet     multi-PI awards with the institution of every PI at the start
rev_pi.parquet    roster person to NIH PI number
"""

# ruff: noqa: E402, E741, F821  (F821: names from the exec-loaded set-up)

import os
import sys
from pathlib import Path

os.environ.update(COPI="B", UNIT="school", USE_PAST="1", USE_ALL="1", USE_SYM="0")
SRC = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(SRC), str(SRC / "build")]
from paths import OUT

O = OUT / "supplementary" / "seats_and_sections" / "tables"
O.mkdir(parents=True, exist_ok=True)
__file__ = str(SRC / "build" / "strategic_full.py")
text = Path(__file__).read_text()
A_MARK = "# ---------------------------------------------------------------- A: loophole size"
B_MARK = "# ---------------------------------------------------------------- B: use"
WORKS = "\nrev_ids = cc.load_people(a)"
assert text.count(A_MARK) == text.count(B_MARK) == text.count(WORKS) == 1
exec(text.split(A_MARK)[0])
exec(text.split(B_MARK)[1].split(WORKS)[0])
a = a.drop_duplicates("project_num").reset_index(drop=True)
co = []
for t in a.itertuples():
    for i in t.all_pi_ids:
        if i is None or pd.isna(i) or int(i) == int(t.pi_id):
            continue
        c, known = ci.inst_at(int(i), np.datetime64(t.due))
        co.append((t.project_num, int(i), c, bool(known)))
C = pd.DataFrame(co, columns=["project_num", "pi_id", "cid", "known"])
C = C.merge(a[["project_num", "cid"]].rename(columns={"cid": "cid_app"}), on="project_num")
C["outside"] = (C["cid"] != "") & (C["cid"] != C["cid_app"])
C.to_parquet(O / "copis.parquet", index=False)
keep = [
    "project_num",
    "core",
    "activity",
    "award_type",
    "fy",
    "notice",
    "budget_start",
    "code",
    "agenda",
    "mdate",
    "cyc",
    "cyc_year",
    "due",
    "pi_id",
    "all_pi_ids",
    "cid",
    "org_state",
]
A_ = a[keep].copy()
A_["ext"] = [sorted(x) for x in a["ext"]]
A_["n_co"], A_["n_co_known"] = a["n_co"].values, a["n_co_known"].values
A_["in_use"] = A_["project_num"].isin(set(Bapps["project_num"]))
A_.to_parquet(O / "apps.parquet", index=False)
R_ = r[["code", "agenda", "date", "person", "last_first", "temp", "cid"]].copy()
R_.to_parquet(O / "rosters.parquet", index=False)
pos_ = pos[
    ["pi_id", "lf", "fy", "when", "cid", "srg", "activity", "award_type", "project_num", "n_pis"]
].copy()
pos_["srg_key"] = pos_["srg"].fillna("").str.replace(r"\s+", "", regex=True)
pos_.to_parquet(O / "pos.parquet", index=False)
rows = []
for pn, core, ids, s0, e in zip(
    _mp["project_num"],
    _mp["core"],
    _mp["all_pi_ids"],
    _mp["s0"],
    pd.to_datetime(_mp["end"], errors="coerce"),
    strict=True,
):
    if pd.isna(s0):
        continue
    d = np.datetime64(s0, "D")
    for i in sorted({int(x) for x in ids if x is not None and not pd.isna(x)}):
        rows.append((pn, core, s0, e, i, ci.org_at(i, d + np.timedelta64(60, "D"))))
pd.DataFrame(rows, columns=["project_num", "core", "start", "end", "pi_id", "cid"]).to_parquet(
    O / "joint.parquet", index=False
)
_rev.to_parquet(O / "rev_pi.parquet", index=False)
g = pd.read_csv(IN / "section_irg.csv")
g.to_parquet(O / "irg.parquet", index=False)
s = set(a["code"])
say(
    f"applications {len(A_)} | in the use sample {int(A_['in_use'].sum())} | co-PI rows {len(C)}, outside {int(C['outside'].sum())}, applications with one {C.loc[C['outside'], 'project_num'].nunique()}"
)
say(
    f"roster rows {len(R_)}, meetings {R_['agenda'].nunique()}, sections {R_['code'].nunique()}, {R_['date'].min().date()} to {R_['date'].max().date()} | standing rows {int((~R_['temp']).sum())}"
)
say(
    f"sections of applications {len(s)} | with a review group {len(s & set(g['code']))} | review groups {g.loc[g['code'].isin(s), 'irg'].nunique()} | applications in them {a['code'].isin(set(g['code'])).mean():.4f}"
)
say(
    f"award records at an institution {len(pos_)} | institutions {pos_['cid'].nunique()} | joint awards {len(set(x[0] for x in rows))} | roster persons with a PI number {_rev['person'].nunique()}"
)
print(
    pos_.groupby("fy")["activity"]
    .agg([("records", "size"), ("R01_R37", lambda v: int(v.isin(["R01", "R37"]).sum()))])
    .T.to_string()
)
