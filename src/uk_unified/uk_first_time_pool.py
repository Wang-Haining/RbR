"""BBSRC first-time members (strict rule, top fit band): how many of their institutions' highest-ranked members were
already named in an archived copy of the public pool of experts on or before the application deadline.

    uv run python -I src/uk_unified/uk_first_time_pool.py <uk_seen_unseen.py> <units.parquet> <uk_use_unified.py> <pool.csv> <out.csv>
"""

import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

mod, units, src, pool, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5]
ns_mod: dict = {"__name__": "uk_first_time_pool"}
exec(compile(mod.read_text().split('if __name__ == "__main__":')[0], str(mod), "exec"), ns_mod)
U = pd.read_parquet(units)
D = U[
    (U["comparison"] == "meeting")
    & U["arm"].isin(["listed", "new"])
    & ~U["ex_name"]
    & ~U["ex_any"]
    & (U["funder"] == "BBSRC")
].copy()
S = ns_mod["unseen_only"](D, ns_mod["tables"](src)).copy()
T = S[S.groupby("app")["arm"].transform(lambda s: (s == "listed").any() and (s == "new").any())]
N = T[(T["band"] == "1-3") & (T["arm"] == "new")].copy()


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' -]", " ", s.lower())).strip()


P = pd.read_csv(pool, dtype=str).fillna("")
P["k"] = [
    norm(la).replace("'", "") + "|" + (norm(fi).split(" ") or [""])[0].replace("'", "")
    for fi, la in zip(P["first"], P["last"], strict=True)
]
first = pd.to_datetime(P["captured"]).groupby(P["k"]).min()
on = pd.Series(
    [k in first.index and first[k] <= d for k, d in zip(N["best"], N["due"], strict=True)], index=N.index
)
pd.DataFrame(
    [dict(funder="BBSRC", units=len(N), events=int(N["coi"].sum()), named_in_pool_before_deadline=int(on.sum()),
          events_named=int(N.loc[on, "coi"].sum()))]
).to_csv(out, index=False)  # fmt: skip
