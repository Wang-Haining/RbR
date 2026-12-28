"""Earlier funding strength, field expertise and collaboration network of every institution in the test by earlier rosters, before the due date T.

    uv run python -I src/use_exante/history_measures.py        # after history_sources.py, history_papers.py and section_groups.py; 4 minutes

One row per application and institution, or school of a university that has several: the units of due.parquet that the test compares. Funding and
field measures count a school's own records, collaboration measures those of the institution. An institution without a record has zero, and so has
every institution of an application whose contact PI has no linked OpenAlex author in the first three collaboration measures.

Funding   projects            distinct projects in the three complete fiscal years before T, subprojects left out
          cost                their total cost in those years, millions of nominal dollars
          growth              log projects minus log projects in the three fiscal years before those
Field     section_pis         PIs of new and renewal awards reviewed by the study section, five years before T, the contact PI left out
          group_pis           the same over all study sections of the review group
          nearest             R01 and R37 awards held there among the 200 of the five years before T closest in text to the application (SPECTER2)
Network   pi_wrote            the contact PI has a paper with an author there, five years before T
          pi_papers           such papers
          pi_shared           coauthors of the contact PI who also wrote with somebody there on other papers, five calendar years before T's year
          joint_papers        papers with authors at the applicant institution and there, the same years
          joint_strength      joint papers over the geometric mean of the two institutions' papers, x 100
          joint_projects      multi-PI projects with PIs at both that began in the five years before T
          no_ror              no ROR id, so its papers cannot be found

Awards can tie for the last of the 200 places. Rounding then decides, so a rebuild on another machine can count another award in a few applications.

_others: PIs with a standing seat on the study section in the three years before T left out. _r01: R01 and R37 awards only. nearest_terms: the 200
awards closest by NIH project terms (RCDC). _early: the window that ends three years before T.

Writes to work/out/use_exante/records/:
history_counts.parquet  the measures as counted
history.parquet         what history.py reads: the test's outcome, group, fit band, fifths and study section, and the measures as they enter the model,
                        log(1 + x) except pi_wrote, joint_strength and no_ror, as deviations from the mean of the application"""

# ruff: noqa: E731

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import KEEP_IN, RESULTS, STORED, WORK, M, su  # noqa: E402

H, YEAR, NEAREST = KEEP_IN / "history", np.timedelta64(365, "D"), 200
day = lambda s: s.to_numpy().astype("datetime64[D]")
U = M.compared(pd.read_parquet(STORED / "due.parquet"))
K = U[["project_num", "cid", "um"]].drop_duplicates().reset_index(drop=True)
assert len(K) == len(U)
apps = pd.read_parquet(H / "applications.parquet").set_index("project_num")
K["code"], K["pi"], K["own"] = (K["project_num"].map(apps[c]) for c in ("code", "pi_id", "cid"))
K["T"] = day(K["project_num"].map(apps["due"]))
group = pd.read_csv(RESULTS / "section_groups.csv").set_index("section")["group"]
several = su.Schools(pd.read_parquet(WORK / "out" / "dept_rule" / "pi_dept.parquet")).multi
by_school = lambda c, um: c in several and um and um != su.ALL

# ---- funding: projects and cost of the three complete fiscal years, and of the three before
costs = pd.read_parquet(H / "costs.parquet")
costs["core"] = costs["core"].astype("category").cat.codes
book = {
    c: [v[k].to_numpy() for k in ("fy", "schools", "core", "cost")]
    for c, v in costs.fillna({"cost": 0}).groupby("cid")
}
t = pd.DatetimeIndex(K["T"])
K["last_fy"] = np.where(t.month >= 10, t.year, t.year - 1)
Q = K[["cid", "um", "last_fy"]].drop_duplicates()
out = []
for c, um, last in Q.itertuples(index=False):
    if c not in book:
        out.append((0, 0.0, 0))
        continue
    fy, schools, core, cost = book[c]
    ok = (schools & um) > 0 if by_school(c, um) else np.ones(len(fy), bool)
    w1, w0 = (ok & (fy >= last - a) & (fy <= last - b) for a, b in ((2, 0), (5, 3)))
    out.append((len(np.unique(core[w1])), float(cost[w1].sum()) / 1e6, len(np.unique(core[w0]))))
Q[["projects", "cost", "projects_early"]] = out
K = K.merge(Q, on=["cid", "um", "last_fy"], how="left", validate="many_to_one")

# ---- field: PIs of new and renewal awards through the section and through its review group
awards = pd.read_parquet(H / "awards.parquet")
awards["d"], awards["group"] = day(awards["when"]), awards["code"].map(group)
awards["r01"] = awards["activity"].isin(["R01", "R37"])
seats = pd.read_parquet(H / "seats.parquet", columns=["code", "date", "temp", "pi_ids"])
seats = seats[~seats["temp"]].dropna(subset=["pi_ids"]).explode("pi_ids")
seats = {c: (day(v["date"]), v["pi_ids"].to_numpy()) for c, v in seats.groupby("code")}


def members(code: str, T: np.datetime64) -> set:
    """NIH numbers of the PIs with a standing seat on the section in the three years before T."""
    if code not in seats:
        return set()
    d, pi = seats[code]
    return set(pi[(d < T) & (d >= T - 3 * YEAR)].tolist())


def pis(table: pd.DataFrame, window: tuple, r01: bool = False) -> dict:
    x = table[(table["d"] >= window[0]) & (table["d"] < window[1])]
    x = x[x["r01"]] if r01 else x
    return {c: (v["pi_id"].to_numpy(), v["schools"].to_numpy()) for c, v in x.groupby("cid")}


def count(there: dict, c: str, um: int, pi: int) -> set:
    if c not in there:
        return set()
    who, schools = there[c]
    ok = (who != pi) & ((schools & um) > 0 if by_school(c, um) else True)
    return set(who[ok].tolist())


known = awards.dropna(subset=["group"])
by_section, by_group = dict(tuple(known.groupby("code"))), dict(tuple(known.groupby("group")))
FIELD = [f"{a}_{b}" for a in ("section", "group") for b in ("pis", "pis_others", "pis_r01", "pis_r01_early")]
F = {n: np.zeros(len(K), int) for n in FIELD}
for (code, T), ix in K.groupby(["code", "T"]).indices.items():
    T = np.datetime64(T, "D")
    own = members(code, T)
    for table, name in ((by_section.get(code), "section"), (by_group.get(group[code]), "group")):
        if table is None:
            continue
        last, early = (T - 5 * YEAR, T), (T - 8 * YEAR, T - 3 * YEAR)
        there = pis(table, last), pis(table, last, r01=True), pis(table, early, r01=True)
        for i in ix:
            k = [K.at[i, x] for x in ("cid", "um", "pi")]
            who, r01, r01_early = (count(x, *k) for x in there)
            F[f"{name}_pis"][i], F[f"{name}_pis_others"][i] = len(who), len(who - own)
            F[f"{name}_pis_r01"][i], F[f"{name}_pis_r01_early"][i] = len(r01), len(r01_early)
K = K.assign(**F)

# ---- field: the earlier awards closest in text, and how many of them are held there
pool = awards[awards["r01"]].drop_duplicates("project_num").reset_index(drop=True)
pool["core"] = pool["project_num"].str.extract(r"([A-Z]\d\d[A-Z]{2}\d{6})", expand=False)


def nearest(E, at: dict, early: bool = False) -> tuple:
    """E: unit vectors, a dense array or a sparse matrix; at: the row of E of every award and application."""
    n, others = np.zeros(len(K), int), np.zeros(len(K), int)
    row = pool["project_num"].map(at).fillna(-1).astype(int).to_numpy()
    d, cid, pi, schools, core = (pool[c].to_numpy() for c in ("d", "cid", "pi_id", "schools", "core"))
    d = d.astype("datetime64[D]")
    for T, ix in K.groupby("T").indices.items():
        T = np.datetime64(T, "D")
        lo, hi = (T - 8 * YEAR, T - 3 * YEAR) if early else (T - 5 * YEAR, T)
        near = np.flatnonzero((d >= lo) & (d < hi) & (row >= 0))
        k = K.iloc[ix]
        ids = [p for p in k["project_num"].unique() if p in at]
        sim = E[[at[p] for p in ids]] @ E[row[near]].T
        sim = np.asarray(sim.todense()) if hasattr(sim, "todense") else sim
        units = k.groupby("project_num").indices
        for s, p in zip(sim, ids, strict=True):
            s = s.copy()
            s[core[near] == apps.at[p, "core"]] = -9
            top = near[np.argpartition(-s, min(NEAREST, len(s) - 1))[:NEAREST]]
            own = members(apps.at[p, "code"], T)
            free = np.array([q not in own for q in pi[top]])
            for i in units[p]:
                c, um = k["cid"].iat[i], k["um"].iat[i]
                there = cid[top] == c
                if by_school(c, um):
                    there &= (schools[top] & um) > 0
                n[ix[i]], others[ix[i]] = there.sum(), (there & free).sum()
    return n, others


t = pq.read_table(WORK / "emb" / "specter2" / "apps.parquet", columns=["id", "embedding"])
E = np.stack(t.column("embedding").to_numpy(zero_copy_only=False)).astype(np.float32)
E -= E.mean(0)
E /= np.linalg.norm(E, axis=1, keepdims=True)
K["nearest"], K["nearest_others"] = nearest(E, {p: i for i, p in enumerate(t.column("id").to_pylist())})
terms = pd.read_parquet(WORK / "in" / "rcdc_terms.parquet", columns=["project_num", "pref_terms"])
terms = terms[terms["project_num"].isin(set(pool["project_num"]) | set(K["project_num"]))]
terms = terms[terms["pref_terms"].map(lambda v: isinstance(v, str) and v != "")].drop_duplicates(
    "project_num"
)
split = lambda s: [x.strip() for x in s.split(";") if x.strip()]
W = TfidfVectorizer(
    tokenizer=split, token_pattern=None, min_df=5, max_df=0.2, sublinear_tf=True, dtype=np.float32
)
W = W.fit_transform(terms["pref_terms"]).tocsr()
at = {p: i for i, p in enumerate(terms["project_num"])}
K["nearest_terms"], K["nearest_terms_early"] = nearest(W, at)[0], nearest(W, at, early=True)[0]

# ---- network: papers and coauthors
K["year"] = pd.DatetimeIndex(K["T"]).year
K["key"] = K["project_num"].map(apps["core"]).str.extract(r"([A-Z]{2}[0-9]{6})", expand=False)
K["no_ror"] = ~K["cid"].isin(set(pd.read_parquet(H / "ror.parquet")["cid"]))


def windows(table: pd.DataFrame, keys: list) -> pd.DataFrame:
    """Papers in the five calendar years before the year (n1) and in the five that end three years earlier (n2)."""
    parts = []
    for y in sorted(K["year"].unique()):
        x = table[table["yr"].between(y - 8, y - 1)]
        n1, n2 = x["n"].where(x["yr"] >= y - 5, 0), x["n"].where(x["yr"] <= y - 4, 0)
        parts.append(x[keys].assign(n1=n1, n2=n2).groupby(keys, as_index=False).sum().assign(year=y))
    return pd.concat(parts, ignore_index=True)


for name, new in (
    ("pi_papers", {"papers1": "pi_papers", "papers2": "pi_papers_early"}),
    ("shared", {"s1": "pi_shared", "s2": "pi_shared_early"}),
):
    K = K.merge(
        pd.read_parquet(H / f"{name}.parquet").rename(columns=new), on=["project_num", "cid"], how="left"
    )
pairs = pd.read_parquet(H / "pairs.parquet")
pairs = windows(pairs[pairs["cid1"].isin(set(K["own"]))], ["cid1", "cid2"])
K = K.merge(
    pairs.rename(columns={"cid1": "own", "cid2": "cid", "n1": "j1", "n2": "j2"}),
    on=["own", "cid", "year"],
    how="left",
)
papers = windows(pd.read_parquet(H / "papers.parquet"), ["cid"])
K = K.merge(papers.rename(columns={"n1": "b1", "n2": "b2"}), on=["cid", "year"], how="left")
K = K.merge(papers.rename(columns={"cid": "own", "n1": "a1", "n2": "a2"}), on=["own", "year"], how="left")
own = pd.read_parquet(H / "pairs_own.parquet")
own = windows(own[own["key"].isin(set(K["key"]))], ["key", "cid1", "cid2"])
own = own.rename(columns={"cid1": "own", "cid2": "cid", "n1": "o1", "n2": "o2"})
K = K.merge(own, on=["key", "own", "cid", "year"], how="left")
counted = [
    "pi_papers",
    "pi_papers_early",
    "pi_shared",
    "pi_shared_early",
    *(f"{a}{w}" for a in "jabo" for w in "12"),
]
K[counted] = K[counted].fillna(0).astype(int)
for w, late in (("1", ""), ("2", "_early")):
    joint = (K[f"j{w}"] - K[f"o{w}"]).clip(lower=0)
    size = np.sqrt((K[f"a{w}"] * K[f"b{w}"]).clip(lower=1))
    K[f"joint_papers{late}"], K[f"joint_strength{late}"] = joint, 100 * np.where(joint > 0, joint / size, 0.0)

# ---- network: multi-PI projects with PIs at both institutions
J = pd.read_parquet(H / "joint.parquet")
J = J[J["cid"] != ""].dropna(subset=["start"])
first = pd.Series(day(J["start"]), index=J["core"]).groupby(level=0).min()
J = J[["core", "cid"]].drop_duplicates()
J = J.merge(J, on="core", suffixes=("_a", "_b")).query("cid_a != cid_b")
z = K[["project_num", "own", "cid", "um", "T"]].merge(J, left_on=["own", "cid"], right_on=["cid_a", "cid_b"])
z = z[z["core"] != z["project_num"].map(apps["core"])]
began, T = day(z["core"].map(first)), day(z["T"])
z["joint_projects"] = (began < T) & (began >= T - 5 * YEAR)
z["joint_projects_early"] = (began < T - 3 * YEAR) & (began >= T - 8 * YEAR)
z = z.groupby(["project_num", "cid", "um"], as_index=False)[["joint_projects", "joint_projects_early"]].sum()
K = K.merge(z, on=["project_num", "cid", "um"], how="left", validate="one_to_one")
K[["joint_projects", "joint_projects_early"]] = (
    K[["joint_projects", "joint_projects_early"]].fillna(0).astype(int)
)

FUNDING = ["projects", "cost", "projects_early"]
FIELD += ["nearest", "nearest_others", "nearest_terms", "nearest_terms_early"]
NETWORK = ["pi_papers", "pi_shared", "joint_papers", "joint_strength", "joint_projects"]
NETWORK += [f"{v}_early" for v in NETWORK]
C = U.merge(
    K[["project_num", "cid", "um", *FUNDING, *FIELD, *NETWORK, "no_ror"]],
    on=["project_num", "cid", "um"],
    how="left",
    validate="one_to_one",
)
assert len(C) == len(U) and C[[*FUNDING, *FIELD, *NETWORK, "no_ror"]].notna().all().all()
C[["project_num", "cid", "um", *FUNDING, *FIELD, *NETWORK, "no_ror"]].to_parquet(
    KEEP_IN / "history_counts.parquet", index=False
)

X = C[["project_num"]].copy()
for v in [*FUNDING, *FIELD, *NETWORK]:
    X[v] = C[v] if v.startswith("joint_strength") else np.log1p(C[v])
X["growth"] = X["projects"] - X["projects_early"]
X["pi_wrote"], X["pi_wrote_early"], X["no_ror"] = C["pi_papers"] > 0, C["pi_papers_early"] > 0, C["no_ror"]
v = [c for c in X if c != "project_num"]
X[v] = X[v].astype(float)
X[v] -= X.groupby("project_num")[v].transform("mean")
test = ["project_num", "code", "unit", "band", "size5", "pf5", "hit"]
pd.concat([C[test], X[v]], axis=1).to_parquet(KEEP_IN / "history.parquet", index=False)
print(
    f"units {len(C)} | applications {C['project_num'].nunique()} | study sections {C['code'].nunique()} | without a ROR id {C['no_ror'].mean():.4f}"
)
print(C[[*FUNDING, *FIELD, *NETWORK]].agg(["mean", "median"]).T.round(3).to_string())
