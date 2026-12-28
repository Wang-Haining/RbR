"""One table of institutions for the actual study section and its most similar other sections, with one outcome per application and institution.

    uv run python -I src/supplementary/seats_and_sections/section_units.py 1      # then 2 and 3: the second and third most similar section

Reviewers of either roster enter by the rules of the main comparison: listed (a standing seat in the year before the due date) or former (last
standing seat one to three years before, one institution, no role since). Both rosters are scored, ranked, screened for ties and split into schools
by the same functions; an institution with a tied reviewer on either roster is removed from both. Writes tables/section_units_<k>.parquet.

    group   A only        someone listed on the actual section, no one from the institution in any role on the other section in that year
            N only        the reverse
            both          listed on both
            A former      former on the actual section and absent from both rosters in that year
            N former      the reverse
            both former   former on both
            mixed         listed on one, present on the other in another role or through another school"""

# ruff: noqa: B905, E731, F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import *
from shared import UN

k = int(sys.argv[1])
D1 = np.timedelta64(1, "D")
day = lambda s: s.to_numpy().astype("datetime64[D]")
T = UN["load"]()
A0 = T["apps"]
A0 = A0[["project_num", "seq", "code", "due", "cid", "ext", "vis_cids_any"]].rename(
    columns={"cid": "cid_app"}
)
multi = set(T["members_due"].loc[T["members_due"]["multi"], "cid"].unique()) | set(
    T["copis"].loc[T["copis"]["multi"], "cid"].unique()
)
f = lambda s: pd.concat(
    [pd.read_parquet(x) for x in sorted((TABLES / "c5_neighbor").glob(f"{s}_*.parquet"))], ignore_index=True
)
N = f("apps")
N = N[(N["nb"] == k) & (N["usable"] >= k)]
N = N.drop_duplicates("project_num")
mem = f("members")
mem = mem[mem["nb"] == k]
A = A0.merge(
    N[["project_num", "code2", "cosine", "n_own", "n_nb", "vis_cids_any"]].rename(
        columns={"vis_cids_any": "vis2"}
    ),
    on="project_num",
)


def side(M_, tag):
    M_ = M_[M_["project_num"].isin(set(A["project_num"]))].merge(A[["project_num", "due"]], on="project_num")
    due = day(M_["due"])
    listed = M_["vis"].to_numpy(bool)
    recent = day(M_["last_any"]) >= due - 365 * D1
    M_ = M_[listed | (~recent & M_["stable"].to_numpy(bool))].copy()
    M_["rank_eq"], n, M_["sim3"] = UN["ranks"](M_, M_["vis"].to_numpy(bool))
    M_ = M_[n >= 5].copy()
    s = M_[M_["vis"].astype(bool) & M_["sim"].notna()]
    M_["tied"] = M_["inst_ror"] | M_["co_else"] | M_["name_else"] | M_["g_else"]
    tenth = s.groupby("project_num")["sim"].agg(lambda v: np.sort(v.to_numpy())[::-1][min(9, len(v) - 1)])
    third = s.groupby("project_num")["sim"].agg(lambda v: np.sort(v.to_numpy())[::-1][2])
    size = M_[M_["vis"].astype(bool)].groupby("project_num").size()
    return M_[
        ["project_num", "person", "vis", "cid", "st_b", "mk_b", "sim", "n_prof", "rank_eq", "tied"]
    ].assign(side=tag), pd.DataFrame({"third" + tag: third, "tenth" + tag: tenth, "listed" + tag: size})


Ma, qa = side(T["members_due"].drop(columns=[c for c in ("due",) if c in T["members_due"].columns]), "A")
Mn, qn = side(mem, "N")
ok = set(Ma["project_num"]) & set(Mn["project_num"])
X = pd.concat([Ma, Mn], ignore_index=True)
X = X[X["project_num"].isin(ok)]
A = A[A["project_num"].isin(ok)].merge(qa.join(qn, how="inner").reset_index(), on="project_num")
both = X.drop_duplicates(["project_num", "side", "person"])
p = both[both["vis"].astype(bool)].groupby(["project_num", "person"])["side"].nunique()
A = A.merge(
    (p == 2).groupby("project_num").sum().rename("people_both").reset_index(), on="project_num", how="left"
)
X = X.merge(A[["project_num", "cid_app"]], on="project_num")
X = X[(X["cid"] != "") & (X["cid"] != X["cid_app"])]
X["multi"] = X["cid"].isin(multi)
X["st"], X["mk"] = X["st_b"].astype(int), X["mk_b"].astype(np.int64)
X = UN["by_school"](X.reset_index(drop=True), "st", "mk")
X = X[~X.groupby(["project_num", "cid"])["tied"].transform("any")]
pres = {}
for tag, col in (("A", "vis_cids_any"), ("N", "vis2")):
    pres[tag] = set(map(tuple, A[["project_num", col]].explode(col).dropna().to_numpy()))
best = X.sort_values(
    ["project_num", "uid", "side", "vis", "rank_eq", "person"],
    ascending=[True, True, True, False, True, True],
    na_position="last",
    kind="stable",
).drop_duplicates(["project_num", "uid", "side"])
w = best.set_index(["project_num", "uid", "side"])[["vis", "sim", "n_prof", "rank_eq"]].unstack("side")
w.columns = [f"{a}{b}" for a, b in w.columns]
U = X.drop_duplicates(["project_num", "uid"])[["project_num", "uid", "cid", "um", "multi"]].merge(
    w.reset_index(), on=["project_num", "uid"]
)
keys = list(zip(U["project_num"], U["cid"]))
for tag in "AN":
    U["present" + tag] = [q in pres[tag] for q in keys]
    U["on" + tag] = U["vis" + tag].eq(True)
    U["off" + tag] = U["vis" + tag].eq(False) & ~U["present" + tag]
g = np.select(
    [
        U["onA"] & U["onN"],
        U["onA"] & ~U["presentN"],
        U["onN"] & ~U["presentA"],
        U["onA"] | U["onN"],
        U["offA"] & U["offN"],
        U["offA"] & ~U["presentN"],
        U["offN"] & ~U["presentA"],
    ],
    ["both", "A only", "N only", "mixed", "both former", "A former", "N former"],
    "",
)
U["group"] = g
U = U[U["group"] != ""].copy()
U["cross"] = ((U["group"] == "A only") & U["visN"].eq(False)) | (
    (U["group"] == "N only") & U["visA"].eq(False)
)
band = lambda r: np.where(pd.isna(r), "unscored", np.where(r <= 3, "1-3", np.where(r <= 10, "4-10", "11+")))
useN = U["group"].isin(["N only", "N former"]).to_numpy()
U["rank"] = np.where(useN, U["rank_eqN"], U["rank_eqA"])
U["fit"] = np.where(useN, U["simN"], U["simA"])
U["papers"] = np.where(useN, U["n_profN"], U["n_profA"])
U["band"] = band(U["rank"])
U["bandN"] = band(U["rank_eqN"])
U["fit_best"] = U[["simA", "simN"]].max(axis=1)
C = T["copis"]
co = {q: list(zip(v["st_Tb"], v["mk_Tb"])) for q, v in C.groupby(["project_num", "cid"])}
hit = np.zeros(len(U), bool)
hi = np.zeros(len(U), bool)
for i, (pn, c, m, mu) in enumerate(zip(U["project_num"], U["cid"], U["um"], U["multi"])):
    x = co.get((pn, c))
    if x is None:
        continue
    hi[i] = True
    hit[i] = True if (not mu or not m) else any(s < 2 or (int(q) & int(m)) for s, q in x)
U["hit"], U["hit_inst"] = hit, hi
U = U.merge(
    A[
        [
            "project_num",
            "code",
            "code2",
            "cosine",
            "due",
            "thirdA",
            "tenthA",
            "thirdN",
            "tenthN",
            "listedA",
            "listedN",
            "people_both",
            "ext",
        ]
    ],
    on="project_num",
)
U["outside"] = U["ext"].map(len) > 0
U["support"] = U["thirdN"] >= U["tenthA"]
last = lambda d: d.year if (d.month, d.day) >= (10, 1) else d.year - 1
S = T["sizes"]
U["inst_size"] = [S.before(c, m, d) for c, m, d in zip(U["cid"], U["um"], U["due"])]
U.drop(columns=["ext", "visA", "visN", "onA", "onN", "offA", "offN"]).to_parquet(
    TABLES / f"section_units_{k}.parquet", index=False
)
o = U.drop_duplicates("project_num")
print(
    "neighbor",
    k,
    "| applications",
    len(o),
    "with an outside co-PI",
    int(o["outside"].sum()),
    "| with support",
    round(float(o["support"].mean()), 3),
    "| units",
    len(U),
)
print(U["group"].value_counts().to_string())
# the split of the actual side must agree with the main comparison where both tables hold the unit
B = pd.read_parquet(OUT / "use_exante/records/due_all_funded.parquet")[
    ["project_num", "cid", "um", "unit", "band", "hit"]
]
z = U[["project_num", "cid", "um", "group", "band", "hit"]].merge(
    B, on=["project_num", "cid", "um"], suffixes=("", "_b")
)
a_ = z["group"].isin(["A only"])
print(
    "units also in test B",
    len(z),
    "| 'A only' that B calls listed",
    float((z.loc[a_, "unit"] == "on").mean()),
    "| same band",
    float((z.loc[a_, "band"] == z.loc[a_, "band_b"]).mean()),
    "| 'A former' that B calls former",
    float((z.loc[z["group"] == "A former", "unit"] == "off").mean()),
    "| outcome equal",
    float((z["hit"] == z["hit_b"]).mean()),
)
