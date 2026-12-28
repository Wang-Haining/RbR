"""A reviewer named in advance (NIH): the joint share "unit holds a candidate and the named reviewer is removed
from the panel of the three highest-fit reviewers" under the three ways of naming, with paired differences.

    uv run python -I src/supplementary/named_reviewer/named_variants.py POOLS SECTIONS LONG OUT_DIR [--draws 5000] [--seed 42]

POOLS is pools_by_application.parquet of named_pools.py, SECTIONS gives each application's study section and
LONG is named_full_long.csv of named_full.py. The applications, the study sections and the resamples are those
of named_full.py (same seed, same order of draws); every share this script recomputes is compared with LONG
before anything is written. Naming: `same half` (the half of each reviewer's papers that also seats the
panel), `other half` and `all papers`. Under each naming the reviewers that can be named are the same set
(no fixed tie on the standing rosters of the year before the due date, a score on the half that seats the
panel) restricted to those with a score on the naming measure; `random` is the mean over every such reviewer.

Writes named_variants_long.csv (the joint share and the share given a candidate, by naming, rank, layer and
pool), named_variants_paired.csv (rank contrasts inside each naming, the standing pool minus the standing and
temporary pool for the same named reviewers, and same half minus each other naming) and
named_variants_random.csv (the reviewer named at random under each naming, unrounded).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
for name in ("pools", "sections", "long", "out"):
    p.add_argument(name, type=Path)
p.add_argument("--draws", type=int, default=5000)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
LAYERS = ("any", "d2", "d1")
NAMING = {"due": "same half", "due_b": "other half", "due_all": "all papers"}
RANKS = {"1": "1", "2": "2", "3": "3", "top3": "top3", "all": "random"}
POOLS = {"standing": "", "standing and temporary": "_t"}

A = pd.read_parquet(a.pools)
head = A.drop_duplicates("project_num").set_index("project_num")
fields = list(A.columns[A.columns.get_loc("exist") :])
P = pd.DataFrame(index=head.index)
P["adv"] = (head["bf"] - head["rmean"]) / head["n_valid"]
P["adv_t"] = (head["bft"] - head["rmean_t"]) / head["n_valid"]
P["section"] = (
    pd.read_parquet(a.sections, columns=["project_num", "code"])
    .drop_duplicates("project_num")
    .set_index("project_num")["code"]
    .reindex(P.index)
)
Q = {}
for naming in NAMING:
    R = A[(A["roster"] == naming) & (A["layer"] == "")].set_index(["project_num", "rank"])[fields]
    tabs = {r: R.xs(r, level="rank").reindex(P.index) for r in ("1", "2", "3", "all")}
    tabs["top3"] = tabs["1"] + tabs["2"] + tabs["3"]
    for rank, Tb in tabs.items():
        M = Tb.div(Tb["feas"].where(Tb["feas"] > 0), axis=0)
        Q[f"{naming}|{rank}|one"] = M["feas"]
        for L in LAYERS:
            Q[f"{naming}|{rank}|c_{L}"] = M[f"c_{L}"]
            for t in POOLS.values():
                Q[f"{naming}|{rank}|c_removed{t}_{L}"] = M[f"c_removed{t}_{L}"]
P = pd.concat([P, pd.DataFrame(Q, index=P.index)], axis=1)
usable = (head["n_due_valid"] > 0) & P["due|top3|one"].notna() & P["adv"].notna() & P["adv_t"].notna()
Z = P[usable]
assert Z["section"].notna().all()
S = Z.select_dtypes("number").fillna(0.0).groupby(Z["section"], sort=True).sum()
G = len(S)
rng = np.random.default_rng(a.seed)
C = np.zeros((a.draws, G))
for i in range(0, a.draws, 128):
    for j, r in enumerate(rng.integers(0, G, size=(min(128, a.draws - i), G))):
        C[i + j] = np.bincount(r, minlength=G)
B = pd.DataFrame(C @ S.to_numpy(), columns=S.columns)
tot = S.sum()


def share(num: str, den: str) -> tuple:
    lo, hi = np.percentile(100 * B[num] / B[den], [2.5, 97.5])
    return 100 * tot[num] / tot[den], lo, hi


rows = []
for naming, nlab in NAMING.items():
    for rank, rlab in RANKS.items():
        for L in LAYERS:
            for pool, t in POOLS.items():
                pre = f"{naming}|{rank}|"
                for measure, num, den in (
                    ("candidate and removed from the panel", pre + f"c_removed{t}_{L}", pre + "one"),
                    ("removed from the panel, given a candidate", pre + f"c_removed{t}_{L}", pre + f"c_{L}"),
                ):
                    e, lo, hi = share(num, den)
                    rows.append(
                        dict(
                            naming=nlab,
                            rank=rlab,
                            layer=L,
                            pool=pool,
                            measure=measure,
                            estimate=e,
                            lower=lo,
                            upper=hi,
                            unit=(
                                "% of named reviewers"
                                if den.endswith("one")
                                else "% of named reviewers with a candidate"
                            ),
                        )
                    )
out = pd.DataFrame(rows).assign(n=len(Z), n_sections=G, draws=a.draws, seed=a.seed)

# every recomputed share equals the stored table of named_full.py
ref = pd.read_csv(a.long, keep_default_na=False)
ref = ref[ref["measure"].isin(["5 and removed from the panel", "5 given 1"])].copy()
ref["measure"] = ref["measure"].map(
    {
        "5 and removed from the panel": "candidate and removed from the panel",
        "5 given 1": "removed from the panel, given a candidate",
    }
)
ref["rank"] = ref["rank"].astype(str)
key = ["naming", "rank", "layer", "pool", "measure"]
m = out.merge(
    ref[[*key, "estimate", "lower", "upper", "n", "n_sections"]],
    on=key,
    suffixes=("", "_ref"),
    validate="1:1",
)
assert len(m) == len(out) == len(ref), (len(m), len(out), len(ref))
gap = max(float((m[c] - m[c + "_ref"].astype(float)).abs().max()) for c in ("estimate", "lower", "upper"))
assert (
    gap < 1e-9
    and (m["n"] == m["n_ref"].astype(int)).all()
    and (m["n_sections"] == m["n_sections_ref"].astype(int)).all()
), gap
print(
    f"{len(m)} shares equal the stored table: largest difference {gap:.2e}; applications {len(Z)}, study"
    f" sections {G}"
)

pairs = []


def pair(label: str, naming: str, layer: str, pool: str, left: tuple, right: tuple, unit: str) -> None:
    lv, rv = 100 * tot[left[0]] / tot[left[1]], 100 * tot[right[0]] / tot[right[1]]
    lo, hi = np.percentile(100 * (B[left[0]] / B[left[1]] - B[right[0]] / B[right[1]]), [2.5, 97.5])
    rlo, rhi = np.percentile((B[left[0]] / B[left[1]]) / (B[right[0]] / B[right[1]]), [2.5, 97.5])
    pairs.append(
        dict(
            contrast=label,
            naming=naming,
            layer=layer,
            pool=pool,
            left=lv,
            right=rv,
            difference=lv - rv,
            lower=lo,
            upper=hi,
            unit=unit,
            ratio=lv / rv,
            ratio_lower=rlo,
            ratio_upper=rhi,
            n=len(Z),
            n_sections=G,
        )
    )


for naming, nlab in NAMING.items():
    for L in LAYERS:
        for pool, t in POOLS.items():
            f = f"c_removed{t}_{L}"
            for x, y, label in (
                ("top3", "all", "top three minus random"),
                ("1", "all", "first minus random"),
                ("1", "3", "first minus third"),
                ("1", "2", "first minus second"),
            ):
                pair(
                    f"{label}: candidate and removed",
                    nlab,
                    L,
                    pool,
                    (f"{naming}|{x}|{f}", f"{naming}|{x}|one"),
                    (f"{naming}|{y}|{f}", f"{naming}|{y}|one"),
                    "points of named reviewers",
                )
        for x in ("1", "2", "3", "top3"):
            pair(
                f"standing minus standing and temporary, named {RANKS[x]}: candidate and removed",
                nlab,
                L,
                "both",
                (f"{naming}|{x}|c_removed_{L}", f"{naming}|{x}|one"),
                (f"{naming}|{x}|c_removed_t_{L}", f"{naming}|{x}|one"),
                "points of named reviewers",
            )
for other in ("due_b", "due_all"):
    for L in LAYERS:
        for pool, t in POOLS.items():
            for x in ("1", "2", "3", "top3"):
                f = f"c_removed{t}_{L}"
                pair(
                    f"named {RANKS[x]}, same half minus {NAMING[other]}: candidate and removed",
                    "same half and " + NAMING[other],
                    L,
                    pool,
                    (f"due|{x}|{f}", f"due|{x}|one"),
                    (f"{other}|{x}|{f}", f"{other}|{x}|one"),
                    "points of named reviewers",
                )
paired = pd.DataFrame(pairs).assign(draws=a.draws, seed=a.seed)

rnd = out[(out["rank"] == "random") & (out["measure"] == "candidate and removed from the panel")][
    ["naming", "layer", "pool", "estimate", "lower", "upper"]
].copy()
ev = head.loc[usable]
rnd["evaluations"] = rnd["naming"].map(
    {
        "same half": int(ev["n_due_valid"].sum()),
        "other half": int(ev["n_due_b"].sum()),
        "all papers": int(ev["n_due_all"].sum()),
    }
)

a.out.mkdir(parents=True, exist_ok=True)
out.to_csv(a.out / "named_variants_long.csv", index=False)
paired.to_csv(a.out / "named_variants_paired.csv", index=False)
rnd.to_csv(a.out / "named_variants_random.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 2000)
pd.set_option("display.max_colwidth", 90)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(rnd.to_string(index=False))
w = out[out["measure"] == "candidate and removed from the panel"].pivot_table(
    index=["pool", "layer", "naming"], columns="rank", values=["estimate", "lower", "upper"], sort=False
)
print(w.round(2).to_string())
print(
    paired[
        [
            "contrast",
            "naming",
            "layer",
            "pool",
            "left",
            "right",
            "difference",
            "lower",
            "upper",
            "ratio",
            "ratio_lower",
            "ratio_upper",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
