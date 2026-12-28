"""The standing reviewers whose first (or last) seat makes each gain (loss) of an institution. Writes tables/seat_people.parquet."""

# ruff: noqa: B905, F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import *

E = pd.read_parquet(TABLES / "seat_events.parquet")
r = pd.read_parquet(TABLES / "rosters.parquet")
st = r[~r["temp"]].copy()
known = (
    st[st["cid"] != ""]
    .groupby(["code", "person"])["cid"]
    .agg(lambda s: s.iloc[0] if s.nunique() == 1 else "")
)
b = st["cid"] == ""
st.loc[b, "cid"] = [known.get(k, "") for k in zip(st.loc[b, "code"], st.loc[b, "person"])]
E["d"] = np.where(E["kind"] == "entry", E["b"], E["e"])
E["d"] = pd.to_datetime(E["d"])
st["d"] = pd.to_datetime(st["date"])
P = E[["ev", "kind", "code", "cid", "d", "first", "last"]].merge(
    st[["code", "cid", "d", "person"]].drop_duplicates(), on=["code", "cid", "d"], how="left"
)
assert P["person"].notna().all()
P.to_parquet(TABLES / "seat_people.parquet", index=False)
n = P.groupby("ev").size()
print(
    "events",
    E.shape[0],
    "members",
    len(P),
    "| events with one member",
    round(float((n == 1).mean()), 3),
    "| distinct members",
    P["person"].nunique(),
)
