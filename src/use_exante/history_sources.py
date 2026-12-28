"""Compact tables behind the history measures: applications, award records, roster lines, multi-PI awards and project costs.

    EXPORTER=/path/to/exporter uv run python -I src/use_exante/history_sources.py        # reads the raw tables; 2 minutes, 4 GB

Uses the set-up of build/strategic_full.py, as records.py does. Writes to work/out/use_exante/records/history/ (person keys, never in results/):

applications.parquet  funded applications of the study: core project number, study section, due date, contact PI and the PI's institution
awards.parquet        new and renewal awards at an institution of the study: contact PI, schools, notice date, study section, activity code
seats.parquet         roster lines: study section, date, person, standing or temporary, NIH number of the PI where the person has one
joint.parquet         every PI of the multi-PI awards with the institution at the start
costs.parquet         ExPORTER project records, fiscal years 2010 to 2024, without subprojects: institution, project, schools, total cost
"""

import os
import sys
import zipfile
from pathlib import Path

os.environ.update(COPI="B", UNIT="school", USE_PAST="1", USE_ALL="1")
SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC), str(SRC / "build")]
from exporter_names import institution  # noqa: E402

WORK = Path(os.environ.get("COI_WORK", SRC.parent / "work"))
# ruff: noqa: F821  (the names below come from the exec-loaded set-up)
text = (SRC / "build" / "strategic_full.py").read_text()
A_MARK = "# ---------------------------------------------------------------- A: loophole size"
B_MARK = "# ---------------------------------------------------------------- B: use"
WORKS = "\nrev_ids = cc.load_people(a)"
assert text.count(A_MARK) == text.count(B_MARK) == text.count(WORKS) == 1
__file__ = str(SRC / "build" / "strategic_full.py")
exec(text.split(A_MARK)[0])
exec(text.split(B_MARK)[1].split(WORKS)[0])
H = WORK / "out" / "use_exante" / "records" / "history"
H.mkdir(parents=True, exist_ok=True)

apps = a.drop_duplicates("project_num")[["project_num", "core", "code", "due", "pi_id", "cid"]]
apps.to_parquet(H / "applications.parquet", index=False)

# schools named by the PI's award records at the institution in the fiscal year
schools = SC.records[SC.records["m"] > 0].groupby(["pi_id", "cid", "fy"])["m"]
schools = schools.agg(lambda s: int(np.bitwise_or.reduce(s.to_numpy()))).to_dict()
awards = pos[["project_num", "pi_id", "cid", "fy", "when", "activity"]].assign(
    code=pos["srg"].fillna("").str.replace(r"\s+", "", regex=True),
    schools=[schools.get(k, 0) for k in zip(pos["pi_id"], pos["cid"], pos["fy"], strict=True)],
)
awards.to_parquet(H / "awards.parquet", index=False)

pi_of = _rev.groupby("person")["pi_id"].agg(lambda s: sorted(set(s))).rename("pi_ids")
seats = r[["code", "date", "person", "temp"]].merge(pi_of, on="person", how="left")
seats.to_parquet(H / "seats.parquet", index=False)

rows = []
for core, ids, s0 in zip(_mp["core"], _mp["all_pi_ids"], _mp["s0"], strict=True):
    if pd.isna(s0):
        continue
    start = np.datetime64(s0, "D")
    for i in sorted({int(x) for x in ids if x is not None and not pd.isna(x)}):
        rows.append((core, s0, i, ci.org_at(i, start + np.timedelta64(60, "D"))))
joint = pd.DataFrame(rows, columns=["core", "start", "pi_id", "cid"])
joint.to_parquet(H / "joint.parquet", index=False)

NAMES = {
    "FY": "fy",
    "ORG_NAME": "org",
    "ORG_STATE": "state",
    "CORE_PROJECT_NUM": "core",
    "ED_INST_TYPE": "school",
    "SUBPROJECT_ID": "sub",
    "TOTAL_COST": "cost",
}
costs = []
for f in sorted(Path(os.environ["EXPORTER"]).glob("projects_*.zip")):
    z = zipfile.ZipFile(f)
    d = pd.read_csv(z.open(z.namelist()[0]), dtype=str, encoding="latin-1", usecols=list(NAMES))
    d = d.rename(columns=NAMES)
    d = d[d["sub"].isna()]
    key = (d["org"].fillna("") + ", " + d["state"].fillna("")).str.strip(", ")
    d = d.assign(
        cid=key.map(institution),
        fy=d["fy"].astype(int),
        core=d["core"].str.strip(),
        cost=pd.to_numeric(d["cost"], errors="coerce"),
        schools=d["school"].str.strip().str.upper().map(su.AWARD_MASK).fillna(0).astype("int64"),
    )
    costs.append(d.loc[d["cid"] != "", ["cid", "fy", "core", "schools", "cost"]])
costs = pd.concat(costs, ignore_index=True)
costs.to_parquet(H / "costs.parquet", index=False)
say(
    f"applications {len(apps)} | award records {len(awards)} | roster lines {len(seats)} | PIs of multi-PI awards {len(joint)} "
    f"| project records {len(costs)}, with a cost {costs['cost'].notna().mean():.4f}"
)
