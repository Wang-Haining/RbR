"""Canonical institutions linking study-section rosters to RePORTER organizations through people who appear in
both.

A roster string (institution, city, state) is joined to a RePORTER organization string (org, state) when at
least three people listed under that roster string were contact PIs at that organization within a year of the
roster date (same surname, first given name and state), and those people are at least half of the roster
string's linked people. Institutions are the connected components of these joins. Strings without such a join
stay on their own and match nothing.

    uv run python -I src/build/canon_build.py ROSTERS_CSV PI_ORG_PARQUET OUT_JSON
"""

import json
import sys
from collections import defaultdict

import pandas as pd

ros_path, po_path, out_path = sys.argv[1:4]
r = pd.read_csv(ros_path, dtype=str).fillna("")
r = r[r["section"].isin(["CHAIRPERSON", "MEMBERS"])].copy()
r["rkey"] = (r["institution"] + ", " + r["city"] + ", " + r["state"]).str.replace(r"(, )+$", "", regex=True)
r["year"] = pd.to_datetime(r["date"]).dt.year
r["lf"] = r["last"].str.upper().str.strip() + "|" + r["first"].str.upper().str.split().str[0].fillna("")
po = pd.read_parquet(po_path)
po["akey"] = (po["org"].fillna("") + ", " + po["org_state"].fillna("")).str.strip(", ")
po["lf"] = (
    po["pi_last"].fillna("").str.upper().str.strip()
    + "|"
    + po["pi_first"].fillna("").str.upper().str.split().str[0].fillna("")
)
R = r[["lf", "state", "year", "rkey"]].drop_duplicates()
A = po[["lf", "org_state", "fy", "akey"]].rename(columns={"org_state": "state"}).drop_duplicates()
M = R.merge(A, on=["lf", "state"])
M = M[(M["year"] - M["fy"]).abs() <= 1].drop_duplicates(["lf", "rkey", "akey"])
tot = M.drop_duplicates(["lf", "rkey"]).groupby("rkey").size()
pp = M.groupby(["rkey", "akey"]).size().rename("people").reset_index()
pp["share"] = pp["people"] / pp["rkey"].map(tot)
E = pp[(pp["people"] >= 3) & (pp["share"] >= 0.5)]

parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for rk, ak in zip(E["rkey"], E["akey"], strict=False):
    parent[find("R:" + rk)] = find("A:" + ak)
comp = defaultdict(list)
for node in list(parent):
    comp[find(node)].append(node)
cid = {}
for i, (_root, nodes) in enumerate(sorted(comp.items(), key=lambda kv: -len(kv[1]))):
    for n in nodes:
        cid[n] = f"I{i:05d}"
with open(out_path, "w") as fh:
    json.dump(cid, fh)

seats = r[r["temp"] != "True"]
lk = seats["rkey"].map(lambda k: ("R:" + k) in cid)
print(
    f"roster strings {r['rkey'].nunique()} | joined {sum(1 for n in cid if n.startswith('R:'))} | standing "
    f"seats on a joined string {lk.mean():.3f}"
)
aw = po.drop_duplicates("project_num")
la = aw["akey"].map(lambda k: ("A:" + k) in cid)
print(
    f"organization strings {aw['akey'].nunique()} | joined {sum(1 for n in cid if n.startswith('A:'))} | "
    f"awards at a joined organization {la.mean():.3f}"
)
print(f"institutions {len(comp)} | edges {len(E)}")
big = sorted(comp.values(), key=len, reverse=True)[:12]
for nodes in big:
    print(len(nodes), " || ".join(sorted(n[2:] for n in nodes)[:8]))
for name in [
    "SOUTHWESTERN",
    "MASSACHUSETTS",
    "DUKE",
    "COLUMBIA UNIV",
    "MARYLAND",
    "VANDERBILT",
    "HARVARD",
    "PENNSYLVANIA",
]:
    nodes = [n for n in cid if name in n]
    groups = defaultdict(list)
    for n in nodes:
        groups[cid[n]].append(n)
    print(name, {k: sorted(v)[:5] for k, v in list(groups.items())[:5]})
