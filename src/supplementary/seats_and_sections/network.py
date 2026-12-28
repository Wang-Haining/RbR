"""Collaboration measures of every institution in a table of units.

Institutions as printed on the papers at the time. The bylines name no school, so these measures are by institution. Two windows: the five years
before the due date T (1) and the five years ending three years before T (2).

    uv run python -I src/supplementary/seats_and_sections/network.py UNITS OUT     # names of tables in TABLES; UNITS from section_units.py
    uv run python -I src/supplementary/seats_and_sections/network.py               # the institutions of the main comparison

The main comparison takes its measures from src/use_exante/history_measures.py."""

# ruff: noqa: E731, F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import *

Y1 = np.timedelta64(365, "D")
day = lambda s: s.to_numpy().astype("datetime64[D]")
K = (
    pd.concat(
        [
            M.compared(pd.read_parquet(OUT / "use_exante" / f))
            for f in ("records/due_all_funded.parquet", "due.parquet")
        ]
    )[["project_num", "cid"]]
    .drop_duplicates()
    .reset_index(drop=True)
)
ARG = sys.argv[1:]
if ARG:
    K = (
        pd.read_parquet(TABLES / ARG[0], columns=["project_num", "cid"])
        .drop_duplicates()
        .reset_index(drop=True)
    )
a = (
    pd.read_parquet(TABLES / "apps.parquet", columns=["project_num", "core", "due", "pi_id", "cid"])
    .rename(columns={"cid": "own"})
    .drop_duplicates("project_num")
)
K = K.merge(a, on="project_num", how="left", validate="many_to_one")
K["T"] = day(K["due"])
K["Y"] = K["due"].dt.year
n = len(K)
ror = set(pd.read_parquet(TABLES / "ror_cid.parquet")["cid"])
K["no_ror"] = ~K["cid"].isin(ror)
K["own_no_ror"] = ~K["own"].isin(ror)

c = pd.read_parquet(TABLES / "feat_contact.parquet")
K = K.merge(c, on=["project_num", "cid"], how="left")
for v in ("papers1", "authors1", "papers2", "authors2", "papers_ever"):
    K[v] = K[v].fillna(0).astype(int)
K["years_since_paper"] = (K["due"] - pd.to_datetime(K["last_paper"])).dt.days / 365.25
linked = set(pd.read_parquet(TABLES / "pi_first.parquet", columns=["pi_id"])["pi_id"].unique())
K["linked"] = K["pi_id"].isin(linked)
s = pd.read_parquet(TABLES / "feat_shared2.parquet")
K = K.merge(s, on=["project_num", "cid"], how="left")
# papers of the two institutions by calendar year: the five years before T's year, and the five years ending three years earlier
years = pd.DataFrame({"Y": range(2013, 2026)})


def windows(t, keys, year="yr"):
    out = None
    for w, (lo, hi) in {"1": (5, 1), "2": (8, 4)}.items():
        x = pd.concat(
            [
                t[(t[year] >= y - lo) & (t[year] <= y - hi)]
                .groupby(keys, as_index=False)["n"]
                .sum()
                .assign(Y=y)
                for y in years["Y"]
            ]
        ).rename(columns={"n": "n" + w})
        out = x if out is None else out.merge(x, on=[*keys, "Y"], how="outer")
    return out.fillna(0)


p = pd.read_parquet(TABLES / "inst_pairs_year.parquet")
p = p[p["cid1"].isin(set(K["own"]))]
K = K.merge(
    windows(p, ["cid1", "cid2"]).rename(columns={"cid1": "own", "cid2": "cid", "n1": "j1", "n2": "j2"}),
    on=["own", "cid", "Y"],
    how="left",
)
q = windows(pd.read_parquet(TABLES / "inst_papers.parquet"), ["cid"], "y")
K = K.merge(q.rename(columns={"n1": "b1", "n2": "b2"}), on=["cid", "Y"], how="left").merge(
    q.rename(columns={"cid": "own", "n1": "a1", "n2": "a2"}), on=["own", "Y"], how="left"
)
K["key"] = K["core"].str.extract(
    r"([A-Z]{2}[0-9]{6})", expand=False
)  # papers that acknowledge the application's own project are taken out
c_ = pd.read_parquet(TABLES / "core_pairs_year.parquet")
c_ = c_[c_["key"].isin(set(K["key"]))]
K = K.merge(
    windows(c_, ["key", "cid1", "cid2"]).rename(
        columns={"cid1": "own", "cid2": "cid", "n1": "o1", "n2": "o2"}
    ),
    on=["key", "own", "cid", "Y"],
    how="left",
)
for v in ("s1", "s2", "j1", "j2", "o1", "o2", "a1", "a2", "b1", "b2"):
    K[v] = K[v].fillna(0).astype(int)
for w in ("1", "2"):
    K["j" + w] = (K["j" + w] - K["o" + w]).clip(lower=0)
for w in ("1", "2"):
    K["strength" + w] = np.where(
        K["j" + w] > 0, K["j" + w] / np.sqrt((K["a" + w] * K["b" + w]).clip(lower=1)), 0.0
    )

# joint multi-PI projects: of the two institutions, and of the contact PI with an investigator at the institution
j = pd.read_parquet(TABLES / "joint.parquet")
j = j[j["cid"] != ""].copy()
j["s"] = day(j["start"])
j = j.dropna(subset=["start"])
first = j.groupby("core")["s"].min()  # a project counts from its first record with several investigators
x = j[["core", "cid", "pi_id"]].drop_duplicates()
x["s"] = x["core"].map(first)
ci = x[["core", "cid", "s"]].drop_duplicates()
pair = ci.merge(ci, on=["core", "s"], suffixes=("_a", "_b"))
pair = pair[pair["cid_a"] != pair["cid_b"]]
z = K[["project_num", "core", "own", "cid", "T"]].merge(
    pair.rename(columns={"core": "jc", "cid_a": "own", "cid_b": "cid"}), on=["own", "cid"], how="inner"
)
z = z[z["jc"] != z["core"]]
t, sd = z["T"].to_numpy().astype("datetime64[D]"), z["s"].to_numpy().astype("datetime64[D]")
z["w1"], z["w2"] = (sd < t) & (sd >= t - 5 * Y1), (sd < t - 3 * Y1) & (sd >= t - 8 * Y1)
g = (
    z.groupby(["project_num", "cid"])[["w1", "w2"]]
    .sum()
    .rename(columns={"w1": "proj1", "w2": "proj2"})
    .reset_index()
)
K = K.merge(g, on=["project_num", "cid"], how="left")
own = x.merge(x, on=["core", "s"], suffixes=("_a", "_b"))
own = own[own["pi_id_a"] != own["pi_id_b"]]
z = K[["project_num", "core", "pi_id", "cid", "T"]].merge(
    own.rename(columns={"core": "jc", "pi_id_a": "pi_id", "cid_b": "cid"})[
        ["jc", "pi_id", "cid", "s"]
    ].drop_duplicates(),
    on=["pi_id", "cid"],
    how="inner",
)
z = z[z["jc"] != z["core"]]
t, sd = z["T"].to_numpy().astype("datetime64[D]"), z["s"].to_numpy().astype("datetime64[D]")
z["w1"], z["w2"] = (sd < t) & (sd >= t - 5 * Y1), (sd < t - 3 * Y1) & (sd >= t - 8 * Y1)
g = (
    z.groupby(["project_num", "cid"])[["w1", "w2"]]
    .sum()
    .rename(columns={"w1": "pi_proj1", "w2": "pi_proj2"})
    .reset_index()
)
K = K.merge(g, on=["project_num", "cid"], how="left")
for v in ("proj1", "proj2", "pi_proj1", "pi_proj2"):
    K[v] = K[v].fillna(0).astype(int)
assert len(K) == n
K.drop(
    columns=["due", "T", "Y", "core", "key", "pi_id", "own", "last_paper", "first_paper", "o1", "o2"]
).to_parquet(TABLES / (ARG[1] if ARG else "network.parquet"), index=False)
one = K.drop_duplicates("project_num")
print(
    "application and institution pairs",
    n,
    "| candidate institution without a ROR id",
    round(100 * K["no_ror"].mean(), 2),
    "% | applicant institution without",
    round(100 * one["own_no_ror"].mean(), 2),
    "% | contact PI linked",
    round(100 * one["linked"].mean(), 2),
    "% of",
    len(one),
)
print(
    (K[["papers1", "papers2", "s1", "s2", "j1", "j2", "proj1", "proj2", "pi_proj1", "pi_proj2"]] > 0)
    .mean()
    .round(4)
    .to_string()
)
