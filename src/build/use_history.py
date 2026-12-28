"""Seat history before the due date for the reviewers of use_members.py: first standing seat and attendance.

    uv run python -I src/build/use_history.py

Reads the rosters as strategic_full.py does and the applications and members written by use_members.py. For
each application and each person with a standing seat on its study section in the year before the due date
T, writes use_members/history.parquet:

first_standing              the person's first standing seat on the study section
seats_1y, meetings_1y       the person's standing seats, and the study section's meetings, in [T - 365 d, T)
seats_term, meetings_term   the same from the person's first standing seat to T

Nothing dated T or later is read."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import coi_common as cc  # noqa: E402

from paths import OUT as WORK_OUT  # noqa: E402

M = WORK_OUT / "use_members"
r = cc.load_rosters(cc.load_ror())
r["day"] = r["date"].values.astype("datetime64[D]")
std = {k: np.sort(v.values) for k, v in r[~r["temp"]].groupby(["code", "person"])["day"]}
# one meeting per agenda of the study section
meet = {k: np.sort(v.values) for k, v in r.drop_duplicates(["code", "agenda"]).groupby("code")["day"]}
A = pd.read_parquet(M / "apps.parquet", columns=["project_num", "code", "due"])
D = pd.read_parquet(M / "members_due.parquet", columns=["project_num", "person", "vis"])
D = D[D["vis"]].merge(A, on="project_num", validate="many_to_one")
YEAR = np.timedelta64(365, "D")
rows = []
T = D["due"].values.astype("datetime64[D]")
for pn, p, code, due in zip(D["project_num"], D["person"], D["code"], T, strict=True):
    s, m = std[(code, p)], meet[code]
    s = s[s < due]
    first = s[0]
    rows.append(
        (
            pn,
            p,
            first,
            int((s >= due - YEAR).sum()),
            int(((m >= due - YEAR) & (m < due)).sum()),
            len(s),
            int(((m >= first) & (m < due)).sum()),
        )
    )
H = pd.DataFrame(
    rows,
    columns=[
        "project_num",
        "person",
        "first_standing",
        "seats_1y",
        "meetings_1y",
        "seats_term",
        "meetings_term",
    ],
)
assert (H["seats_1y"] >= 1).all() and (H["seats_1y"] <= H["meetings_1y"]).all(), "a listed person has a seat"
assert (H["seats_term"] <= H["meetings_term"]).all()
H.to_parquet(M / "history.parquet", index=False)
share = H["seats_1y"] / H["meetings_1y"]
years = (T - H["first_standing"].values.astype("datetime64[D]")).astype(int) / 365.25
q1, q2, q3 = np.quantile(years, [0.25, 0.5, 0.75])
print(
    f"rows {len(H)} | applications {H['project_num'].nunique()} | meetings in the year before, median "
    f"{H['meetings_1y'].median():.0f} | seats over meetings in that year, mean {share.mean():.3f}, below 1 "
    f"for {(share < 1).mean():.3f} | years since the first standing seat, median {q2:.2f}, quartiles "
    f"{q1:.2f} to {q3:.2f}",
    flush=True,
)
