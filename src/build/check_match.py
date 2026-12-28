"""Check the name-and-institution reviewer match against an independent link.

    uv run python -I src/build/check_match.py

Reviewers who are also PIs of a study award (same last name and first name, same ROR institution) have a
RePORTER profile id, and an independent PI-to-OpenAlex table gives that profile an author id by a different
method. Agreement between the two is the share of such reviewers whose chosen author ids include the PI
table's id."""

import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import coi_common as cc  # noqa: E402

from paths import IN, OUT  # noqa: E402

ror = cc.load_ror()
r = cc.load_rosters(ror)
a = pd.read_parquet(
    IN / "awards.parquet", columns=["project_num", "org", "org_state", "all_pi_ids", "all_pi_names"]
).drop_duplicates("project_num")
org = (a["org"].fillna("") + ", " + a["org_state"].fillna("")).str.strip(", ")
a["org_ror"] = org.map(lambda k: ror.get(k, {}).get("id", ""))
rows = []
for ids, names, o in zip(a["all_pi_ids"], a["all_pi_names"], a["org_ror"], strict=False):
    for i, n in zip(ids, names, strict=False):
        if i is None or pd.isna(i) or not o:
            continue
        first, last = (n.split("|") + [""])[:2]
        rows.append((str(int(i)), f"{last.upper().strip()}|{(first.upper().split() or [''])[0]}", o))
pi = pd.DataFrame(rows, columns=["pi_id", "last_first", "ror"]).drop_duplicates()
rv = r[r["ror"] != ""][["person", "last_first", "ror"]].drop_duplicates()
link = rv.merge(pi, on=["last_first", "ror"]).drop_duplicates(["person", "pi_id"])
link = link[link.groupby("person")["pi_id"].transform("nunique") == 1]
po = pd.read_csv(IN / "pi_oa.csv", dtype=str).groupby("pi_id")["oa_id"].agg(set)
rm = pd.read_csv(OUT / "reviewer_match.csv", dtype=str)
mine = rm.groupby("person")["author_id"].agg(set)
best = rm[rm["rank"] == "1"].set_index("person")["author_id"]
link = link[link["pi_id"].isin(po.index)]
link["ref"] = link["pi_id"].map(po)
link["mine"] = link["person"].map(mine)
link["best"] = link["person"].map(best)
has = link["mine"].notna()
agree = link[has].apply(lambda x: bool(x["mine"] & x["ref"]), axis=1)
agree_best = link[has].apply(lambda x: x["best"] in x["ref"], axis=1)
s = [
    f"reviewers linked to exactly one study PI by name and institution: {len(link)}",
    f"  of these, matched by our rule: {int(has.sum())} ({100 * has.mean():.1f}%)",
    f"  our ids include the PI table's id: {int(agree.sum())} of {int(has.sum())} "
    f"({100 * agree.mean():.1f}%)",
    f"  our first-ranked id is the PI table's id: {int(agree_best.sum())} ({100 * agree_best.mean():.1f}%)",
]
link.assign(agree=agree).drop(columns=["mine", "ref"]).to_csv(OUT / "match_check.csv", index=False)
(OUT / "match_check.txt").write_text("\n".join(s) + "\n")
print("\n".join(s))
