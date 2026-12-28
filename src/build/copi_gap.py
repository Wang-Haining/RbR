"""Classify co-PI appearances whose institution app_inst.py could not set, and what evidence exists for
each.

    uv run python -I src/build/copi_gap.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import coi_common as cc  # noqa: E402

from paths import IN, OUT  # noqa: E402

CANON = json.loads((IN / "canon.json").read_text())
ror = cc.load_ror()
meetings = cc.load_meetings()
a = cc.load_awards(ror, meetings).drop_duplicates("project_num").copy()
a["akey"] = (a["org"].fillna("") + ", " + a["org_state"].fillna("")).str.strip(", ")
a["cid"] = a["akey"].map(lambda k: CANON.get("A:" + k, ""))
resub = a["project_num"].str.contains(r"-\d{2}A\d+$", regex=True)
renew = a["award_type"].astype(str).eq("2") | resub
a["due"] = pd.to_datetime(dict(year=a["cyc_year"], month=a["cyc"] + renew.astype(int), day=5))
po = pd.read_parquet(IN / "pi_org.parquet")
po["akey"] = (po["org"].fillna("") + ", " + po["org_state"].fillna("")).str.strip(", ")
po["cid"] = po["akey"].map(lambda k: CANON.get("A:" + k, ""))
po["when"] = pd.to_datetime(po["notice"], errors="coerce").fillna(
    pd.to_datetime((po["fy"] - 1).astype(str) + "-10-01")
)
po = po.sort_values("when")
allr = {k: (v["when"].values, v["cid"].values, v["akey"].values) for k, v in po.groupby("pi_id")}
links = pd.read_csv(IN / "pi_links_all.csv")
linked = set(links["pi_id"])
rows = []
for t in a.itertuples():
    ids = [i for i in t.all_pi_ids]
    names = list(t.all_pi_names) if t.all_pi_names is not None else [None] * len(ids)
    for i, nm in zip(ids, names, strict=False):
        if i is None or pd.isna(i) or int(i) == t.pi_id:
            continue
        i = int(i)
        due = np.datetime64(t.due)
        v = allr.get(i)
        cat, org, gap = "never_contact_PI", "", np.nan
        if v is not None:
            w, c, k = v
            win = (w < due) & (w >= due - np.timedelta64(5 * 365, "D"))
            if (win & (c != "")).any():
                cat = "known"
                org = k[win & (c != "")][-1]
            elif win.any():
                cat = "window_noncanonical"
                org = k[win][-1]
            else:
                d = (w - due).astype("timedelta64[D]").astype(int)
                j = np.argmin(np.abs(d))
                gap = d[j]
                org = k[j]
                cat = ("outside_after" if gap >= 0 else "outside_before") + (
                    "_canonical" if c[j] != "" else "_noncanonical"
                )
        rows.append(
            {
                "project_num": t.project_num,
                "due": t.due,
                "contact_pi": t.pi_id,
                "contact_org": t.akey,
                "contact_cid": t.cid,
                "copi_id": i,
                "copi_name": nm,
                "cat": cat,
                "nearest_org": org,
                "gap_days": gap,
                "oa_linked": i in linked,
            }
        )
D = pd.DataFrame(rows)
D.to_parquet(OUT / "copi_gap.parquet", index=False)
print("appearances", len(D), "| persons", D["copi_id"].nunique())
print(D["cat"].value_counts().to_string())
u = D[D["cat"] != "known"]
print(
    "\nunknown appearances",
    len(u),
    "| persons",
    u["copi_id"].nunique(),
    "| OA-linked appearances",
    int(u["oa_linked"].sum()),
    "persons",
    u.loc[u["oa_linked"], "copi_id"].nunique(),
)
print(u.groupby("cat")["oa_linked"].agg(["size", "mean"]).round(3).to_string())
print("\ngap (years) for outside:", (u["gap_days"].dropna() / 365).describe().round(2).to_string())
