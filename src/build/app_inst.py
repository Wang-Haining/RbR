"""The institutions of every PI on each application, as canonical institutions (in/canon.json).

    [COPI=B|A] uv run python -I src/build/app_inst.py

The applicant organization is the award's RePORTER organization. A co-PI's institution comes from
copi_inst.py: by default the organization of that person's latest RePORTER award as contact PI
(in/pi_org.parquet) dated before the application's due date and within five years of it; with COPI=B the
reviewed labels (main analysis), with COPI=A high-confidence labels only. The due date follows the receipt
cycle: the 5th of the cycle month for new applications, one month later for renewals and resubmissions.
Writes in/app_inst{SFX}.parquet: project_num, due, cid (applicant organization), pi_cids (applicant
organization and every co-PI institution on a canonical institution), n_co, n_co_known (on a canonical
institution), n_co_any (any institution), and out/app_inst_summary{SFX}.txt."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import coi_common as cc  # noqa: E402
import copi_inst as ci  # noqa: E402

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

rows = []
for t in a.itertuples():
    co = [int(i) for i in t.all_pi_ids if i is not None and not pd.isna(i) and int(i) != t.pi_id]
    orgs = [ci.inst_at(i, np.datetime64(t.due)) for i in co]
    cids = sorted({t.cid} - {""} | {o for o, _ in orgs if o})
    rows.append(
        {
            "project_num": t.project_num,
            "due": t.due,
            "cid": t.cid,
            "pi_cids": cids,
            "n_co": len(co),
            "n_co_known": sum(bool(o) for o, _ in orgs),
            "n_co_any": sum(k for _, k in orgs),
        }
    )
T = pd.DataFrame(rows)
T.to_parquet(IN / f"app_inst{ci.SFX}.parquet", index=False)
ext = T.apply(lambda x: len(set(x["pi_cids"]) - {x["cid"]}) > 0, axis=1)
lines = [
    f"applications {len(T)} | applicant organization on a canonical institution "
    f"{(T['cid'] != '').mean():.3f} | with co-PIs {(T['n_co'] > 0).sum()} | "
    f"co-PI appearances {T['n_co'].sum()} | with a known institution {T['n_co_known'].sum()} "
    f"({T['n_co_known'].sum() / T['n_co'].sum():.3f}) | "
    f"applications with a co-PI institution other than the applicant's {int(ext.sum())}",
    f"with any institution {T['n_co_any'].sum()} ({T['n_co_any'].sum() / T['n_co'].sum():.3f}) | "
    f"{ci.report()}"
    + (
        f" | label rows whose baseline differs from the rule here {ci.rule_mismatches()}"
        if ci.SET != "rule"
        else ""
    ),
]
print("\n".join(lines))
(OUT / f"app_inst_summary{ci.SFX}.txt").write_text("\n".join(lines) + "\n")
