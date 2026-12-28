"""Recruitment by study section, due date and institution, in three versions of the outcome.

    hits      applications with a co-PI at the institution (another institution than the applicant's)
    others    the same without co-PIs who ever held a standing seat on that study section
    school    the same without co-PIs known to be in another school than every reviewer the institution had there
Writes tables/seat_hits.parquet, tables/seat_cells.parquet and tables/seat_own.parquet."""

# ruff: noqa: F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import *

a = pd.read_parquet(
    TABLES / "apps.parquet", columns=["project_num", "code", "due", "cyc", "cyc_year", "cid", "ext", "core"]
)
a = a[a["cid"] != ""].copy()
C = pd.read_parquet(TABLES / "copis.parquet")
C = C[(C["cid_app"] != "") & C["outside"]]
hit = C[["project_num", "cid"]].drop_duplicates()
x = a[["project_num", "ext"]].explode("ext").dropna(subset=["ext"]).rename(columns={"ext": "cid"})
assert len(hit.merge(x, on=["project_num", "cid"])) == len(hit) == len(x), (
    len(hit),
    len(x),
)  # the outcome of the main comparison, institution by institution
rp = pd.read_parquet(TABLES / "rev_pi.parquet")
r = pd.read_parquet(TABLES / "rosters.parquet")
sat = (
    r[~r["temp"]][["code", "person"]]
    .drop_duplicates()
    .merge(rp, on="person")[["code", "pi_id"]]
    .drop_duplicates()
)
sat["sat"] = True
C = C.merge(a[["project_num", "code", "due"]], on="project_num").merge(sat, on=["code", "pi_id"], how="left")
C["sat"] = C["sat"].notna()
print(
    "co-PIs outside",
    len(C),
    "| who held a standing seat on the same section at some time",
    int(C["sat"].sum()),
)
H = (
    C.groupby(["project_num", "code", "due", "cid"])["sat"]
    .agg(any_other=lambda s: bool((~s).any()))
    .reset_index()
)
out = (
    H.groupby(["code", "due", "cid"])
    .agg(hits=("project_num", "size"), others=("any_other", "sum"))
    .reset_index()
)
out["d"] = out["due"]
out.to_parquet(TABLES / "seat_hits.parquet", index=False)
n = (
    a.groupby(["code", "due"])
    .agg(n=("project_num", "size"), n_out=("ext", lambda s: int((s.map(len) > 0).sum())))
    .reset_index()
)
n.to_parquet(TABLES / "seat_cells.parquet", index=False)
o = (
    a.assign(o=a["ext"].map(len) > 0)
    .groupby(["code", "due", "cid"])["o"]
    .agg(own="size", own_out="sum")
    .reset_index()
)
o.to_parquet(TABLES / "seat_own.parquet", index=False)
print(
    "applications",
    len(a),
    "with an outside co-PI",
    int((a["ext"].map(len) > 0).sum()),
    "| application-institution hits",
    len(H),
    "| without members of the section",
    int(H["any_other"].sum()),
)
