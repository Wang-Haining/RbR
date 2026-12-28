"""A reviewer named in advance (NIH, panels of three): every step, both reviewer pools, three candidate layers.

    uv run python -I src/supplementary/named_reviewer/named_full.py POOLS SECTIONS OUT_DIR [--draws 5000] [--seed 42]

POOLS is pools_by_application.parquet of named_pools.py; SECTIONS gives each application's study section.

Named reviewer: on the standing rosters of the year before the due date, the reviewers with no fixed tie are
ordered by fit; ranks 1, 2 and 3 are named in turn, `top3` gives the three equal weight and `random` names one
of them at random. The choice is made once and held; the meeting pool is then either the standing reviewers
or the standing and temporary reviewers. Naming scores: `same half` (the half of each reviewer's papers that
also seats the panel of the three highest-fit reviewers; the loss is measured on the other half), `other half`
and `all papers` (events only: under these the half that values the loss also helps to name).

Unit of a row: a named reviewer is one rank in one evaluation (a split of the papers and a direction). An
evaluation enters when the meeting has at least five scored standing reviewers, four of them with no fixed tie,
and the roster before the due date has at least five scored reviewers and one with no fixed tie. A named
reviewer enters when the rank exists and the panel can still be seated after the reviewer's unit leaves.
Each application's value is the mean over its named reviewers; a share is the mean of those values over
applications (the denominator column gives their number, or the summed share of the step before for a
conditional share). A unit not joined to the award records, or a distance that cannot be assessed, counts as
no candidate, which makes the narrower layers lower bounds; the states table gives their size.

Cost: summed loss over the summed fit advantage of the panel before the move, in the same pool (panel fit minus
the mean fit of that pool). `cost, zero without a candidate` is over all applications; `cost given a
candidate` divides by the advantage of the named reviewers whose unit holds one. Loss and advantage per
application are also given in fit-score units (x 1,000). Intervals: study sections resampled, one set of
draws for all rows, so that a difference is taken inside each draw.
Writes named_full_long.csv, named_full_paired.csv, named_full_states.csv and named_full_counts.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
for name in ("pools", "sections", "out"):
    p.add_argument(name, type=Path)
p.add_argument("--draws", type=int, default=5000)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
LAYERS = {
    "any": "candidates of the main analysis",
    "d2": "within two steps of a PI",
    "d1": "coauthor of a PI",
}
NAMING = {"due": "same half", "due_b": "other half", "due_all": "all papers"}
RANKS = {"1": "1", "2": "2", "3": "3", "top3": "top3", "all": "random"}
POOLS = {"standing": "", "standing and temporary": "_t"}
A = pd.read_parquet(a.pools)
head = A.drop_duplicates("project_num").set_index("project_num")
fields = list(A.columns[A.columns.get_loc("exist") :])
P = pd.DataFrame(index=head.index)
P["n"] = 1.0
P["adv"] = (head["bf"] - head["rmean"]) / head["n_valid"]
P["adv_t"] = (head["bft"] - head["rmean_t"]) / head["n_valid"]
P["adv_t_standing_mean"] = (head["bft"] - head["rmean"]) / head["n_valid"]
P["section"] = (
    pd.read_parquet(a.sections, columns=["project_num", "code"])
    .drop_duplicates("project_num")
    .set_index("project_num")["code"]
    .reindex(P.index)
)
Q, spec, counts = {}, [], []


def add(
    naming: str, rank: str, layer: str, pool: str, measure: str, num: str, den: str, unit: str, den_label: str
) -> None:
    spec.append((NAMING[naming], RANKS[rank], layer, pool, measure, num, den, unit, den_label))


for naming in NAMING:
    R = A[(A["roster"] == naming) & (A["layer"] == "")].set_index(["project_num", "rank"])[fields]
    tabs = {r: R.xs(r, level="rank").reindex(P.index) for r in ("1", "2", "3", "all")}
    tabs["top3"] = tabs["1"] + tabs["2"] + tabs["3"]
    for rank, Tb in tabs.items():
        M = Tb.div(Tb["feas"].where(Tb["feas"] > 0), axis=0)
        pre = f"{naming}|{rank}|"
        for c in fields:
            Q[pre + c] = M[c]
        Q[pre + "one"] = M["feas"]
        counts.append(
            {
                "naming": NAMING[naming],
                "rank": RANKS[rank],
                "named_reviewers_ranked": Tb["exist"].sum(),
                "panel_can_be_seated_without_the_unit": Tb["feas"].sum(),
                "also_with_temporary_reviewers_in_the_pool": Tb["feas_t"].sum(),
                "applications_with_one": int((Tb["feas"] > 0).sum()),
            }
        )
        apps = "applications with a named reviewer"
        for pool, t in POOLS.items():
            adv = "adv" + t
            k = (naming, rank, "", pool)
            if not t:
                add(
                    *k,
                    "unit joined to the award records",
                    pre + "joined",
                    pre + "one",
                    "% of named reviewers",
                    apps,
                )
                add(*k, "listed at the meeting", pre + "attend", pre + "one", "% of named reviewers", apps)
                add(
                    *k,
                    "listed at the meeting as a temporary reviewer",
                    pre + "tmp_seat",
                    pre + "one",
                    "% of named reviewers",
                    apps,
                )
            add(
                *k,
                "scored reviewer of the pool",
                pre + "in_pool" + t,
                pre + "one",
                "% of named reviewers",
                apps,
            )
            add(*k, "on the panel of three", pre + "in_panel" + t, pre + "one", "% of named reviewers", apps)
            add(
                *k,
                "on the panel and in the unit that leaves",
                pre + "removed" + t,
                pre + "one",
                "% of named reviewers",
                apps,
            )
            add(
                *k,
                "scored reviewer of the pool, given listed",
                pre + "in_pool" + t,
                pre + "attend",
                "% of those listed",
                "named reviewers listed at the meeting",
            )
            add(
                *k,
                "on the panel of three, given listed",
                pre + "in_panel" + t,
                pre + "attend",
                "% of those listed",
                "named reviewers listed at the meeting",
            )
            add(
                *k,
                "on the panel of three, given a scored reviewer of the pool",
                pre + "in_panel" + t,
                pre + "in_pool" + t,
                "% of those in the pool",
                "named reviewers scored in the pool",
            )
            if naming == "due":
                add(
                    *k,
                    "cost if every unit could be added",
                    pre + "loss" + t,
                    adv,
                    "% of fit advantage",
                    "summed fit advantage, all applications",
                )
            for L in LAYERS:
                k = (naming, rank, L, pool)
                c, ca = pre + f"c_{L}", pre + f"c_attend_{L}"
                cp, cq, cr = pre + f"c_pool{t}_{L}", pre + f"c_panel{t}_{L}", pre + f"c_removed{t}_{L}"
                if not t:
                    add(*k, "1 unit holds a candidate", c, pre + "one", "% of named reviewers", apps)
                    add(*k, "2 and listed at the meeting", ca, pre + "one", "% of named reviewers", apps)
                    add(*k, "2 given 1", ca, c, "% of the step before", "named reviewers with a candidate")
                add(*k, "3 and a scored reviewer of the pool", cp, pre + "one", "% of named reviewers", apps)
                add(*k, "4 and on the panel of three", cq, pre + "one", "% of named reviewers", apps)
                add(*k, "5 and removed from the panel", cr, pre + "one", "% of named reviewers", apps)
                add(*k, "3 given 2", cp, ca, "% of the step before", "with a candidate and listed")
                add(*k, "4 given 3", cq, cp, "% of the step before", "with a candidate and in the pool")
                add(*k, "4 given 2", cq, ca, "% of those listed", "with a candidate and listed")
                add(*k, "5 given 4", cr, cq, "% of the step before", "with a candidate and on the panel")
                add(
                    *k,
                    "5 given 1",
                    cr,
                    c,
                    "% of named reviewers with a candidate",
                    "named reviewers with a candidate",
                )
                if naming != "due":
                    continue
                Q[pre + f"c_adv{t}_{L}"] = M[f"c_{L}"] * P[adv]
                Q[pre + f"c_loss{t}_{L}|k"] = 1000 * M[f"c_loss{t}_{L}"]
                Q[adv + "|k"] = 1000 * P[adv]
                add(
                    *k,
                    "cost, zero without a candidate",
                    pre + f"c_loss{t}_{L}",
                    adv,
                    "% of fit advantage",
                    "summed fit advantage, all applications",
                )
                add(
                    *k,
                    "cost given a candidate",
                    pre + f"c_loss{t}_{L}",
                    pre + f"c_adv{t}_{L}",
                    "% of fit advantage",
                    "summed fit advantage, named reviewers with a candidate",
                )
                add(
                    *k,
                    "cost where the named reviewer is removed",
                    pre + f"c_direct{t}_{L}",
                    adv,
                    "% of fit advantage",
                    "summed fit advantage, all applications",
                )
                add(
                    *k,
                    "loss per application, zero without a candidate",
                    pre + f"c_loss{t}_{L}|k",
                    "n",
                    "fit score x 1,000",
                    "applications",
                )
                add(*k, "fit advantage per application", adv + "|k", "n", "fit score x 1,000", "applications")
                if t:
                    add(
                        *k,
                        "cost, zero without a candidate, over the standing pool's mean",
                        pre + f"c_loss{t}_{L}",
                        "adv_t_standing_mean",
                        "% of fit advantage",
                        "summed wide-panel fit minus the standing pool's mean",
                    )

P = pd.concat([P, pd.DataFrame(Q, index=P.index)], axis=1)
usable = (head["n_due_valid"] > 0) & P["due|top3|one"].notna() & P["adv"].notna() & P["adv_t"].notna()
Z = P[usable]
assert Z["section"].notna().all()
num = Z.select_dtypes("number").fillna(0.0)
S = num.groupby(Z["section"], sort=True).sum()
G = len(S)
rng = np.random.default_rng(a.seed)
C = np.zeros((a.draws, G))
for i in range(0, a.draws, 128):
    for j, r in enumerate(rng.integers(0, G, size=(min(128, a.draws - i), G))):
        C[i + j] = np.bincount(r, minlength=G)
B = pd.DataFrame(C @ S.to_numpy(), columns=S.columns)
tot = S.sum()
rows = []
for naming, rank, layer, pool, measure, n_, d_, unit, den_label in spec:
    if tot[d_] <= 0:
        continue
    scale = 1.0 if unit.startswith("fit score") else 100.0
    with np.errstate(divide="ignore", invalid="ignore"):
        lo, hi = np.nanpercentile(scale * B[n_] / B[d_], [2.5, 97.5])
    rows.append(
        dict(
            naming=naming,
            rank=rank,
            layer=layer,
            layer_label=LAYERS.get(layer, ""),
            pool=pool,
            measure=measure,
            estimate=scale * tot[n_] / tot[d_],
            lower=lo,
            upper=hi,
            unit=unit,
            numerator=tot[n_],
            denominator=tot[d_],
            denominator_is=den_label,
            n=len(Z),
            n_sections=G,
        )
    )
out = pd.DataFrame(rows).assign(draws=a.draws, seed=a.seed)

pairs = []


def pair(label: str, layer: str, pool: str, left: tuple, right: tuple, unit: str) -> None:
    """left, right: (numerator column, denominator column); the difference is taken inside each draw."""
    scale = 1.0 if unit.startswith("fit score") else 100.0
    lv, rv = scale * tot[left[0]] / tot[left[1]], scale * tot[right[0]] / tot[right[1]]
    lo, hi = np.percentile(scale * (B[left[0]] / B[left[1]] - B[right[0]] / B[right[1]]), [2.5, 97.5])
    pairs.append(
        dict(
            contrast=label,
            layer=layer,
            pool=pool,
            left=lv,
            right=rv,
            difference=lv - rv,
            lower=lo,
            upper=hi,
            unit=unit,
            n=len(Z),
            n_sections=G,
        )
    )


for L in LAYERS:
    for pool, t in POOLS.items():
        adv = "adv" + t
        for x, y, label in (
            ("1", "3", "first minus third"),
            ("top3", "all", "top three minus random"),
            ("1", "all", "first minus random"),
            ("1", "2", "first minus second"),
        ):
            pair(
                f"{label}: cost, zero without a candidate",
                L,
                pool,
                (f"due|{x}|c_loss{t}_{L}", adv),
                (f"due|{y}|c_loss{t}_{L}", adv),
                "points of the fit advantage",
            )
            pair(
                f"{label}: cost given a candidate",
                L,
                pool,
                (f"due|{x}|c_loss{t}_{L}", f"due|{x}|c_adv{t}_{L}"),
                (f"due|{y}|c_loss{t}_{L}", f"due|{y}|c_adv{t}_{L}"),
                "points of the fit advantage",
            )
            pair(
                f"{label}: candidate and removed",
                L,
                pool,
                (f"due|{x}|c_removed{t}_{L}", f"due|{x}|one"),
                (f"due|{y}|c_removed{t}_{L}", f"due|{y}|one"),
                "points of named reviewers",
            )
    for x in ("1", "top3"):
        pair(
            f"standing minus standing and temporary, named {RANKS[x]}: candidate and removed",
            L,
            "both",
            (f"due|{x}|c_removed_{L}", f"due|{x}|one"),
            (f"due|{x}|c_removed_t_{L}", f"due|{x}|one"),
            "points of named reviewers",
        )
        pair(
            f"standing minus standing and temporary, named {RANKS[x]}: loss per application",
            L,
            "both",
            (f"due|{x}|c_loss_{L}|k", "n"),
            (f"due|{x}|c_loss_t_{L}|k", "n"),
            "fit score x 1,000",
        )
        pair(
            f"standing minus standing and temporary, named {RANKS[x]}: cost, zero without a candidate",
            L,
            "both",
            (f"due|{x}|c_loss_{L}", "adv"),
            (f"due|{x}|c_loss_t_{L}", "adv_t"),
            "points of the fit advantage, each pool on its own base",
        )
for x in ("1", "2", "3"):
    for other in ("due_b", "due_all"):
        pair(
            f"named {x}, same half minus {NAMING[other]}: on the panel of three, given listed",
            "",
            "standing",
            (f"due|{x}|in_panel", f"due|{x}|attend"),
            (f"{other}|{x}|in_panel", f"{other}|{x}|attend"),
            "points of those listed",
        )
paired = pd.DataFrame(pairs).assign(draws=a.draws, seed=a.seed)

st = []
for rank in RANKS:
    pre = f"due|{rank}|"
    v = {k: float(tot[pre + k] / tot[pre + "one"]) for k in ("joined", "assess", "c_any", "c_d2", "c_d1")}
    st.append(
        {
            "rank": RANKS[rank],
            "unit not joined to the award records": 100 * (1 - v["joined"]),
            "joined, no candidate in the unit": 100 * (v["joined"] - v["c_any"]),
            "candidate, distance cannot be assessed": 100 * (v["c_any"] - v["assess"]),
            "assessed, none within two steps": 100 * (v["assess"] - v["c_d2"]),
            "within two steps, not a coauthor": 100 * (v["c_d2"] - v["c_d1"]),
            "coauthor of a PI": 100 * v["c_d1"],
        }
    )
states = pd.DataFrame(st)
cnt = pd.DataFrame(counts)
ev = head.loc[usable]
flow = pd.DataFrame(
    [
        ("applications in the run", len(head)),
        ("with a panel of three from the standing pool in some evaluation", int((head["n_valid"] > 0).sum())),
        ("and a usable roster before the due date (the applications of every row)", int(usable.sum())),
        ("study sections", G),
        ("evaluations with a panel", int(ev["n_valid"].sum())),
        ("evaluations with a usable roster before the due date", int(ev["n_due_valid"].sum())),
        ("of those, with three reviewers to name", int(ev["n_due3"].sum())),
        ("evaluations named on the other half", int(ev["n_due_b"].sum())),
        ("evaluations named on all papers", int(ev["n_due_all"].sum())),
        ("reviewers on both rosters (application by person)", int(ev["both_rosters"].sum())),
        ("of those, with identical scores on both", int(ev["same_scores"].sum())),
    ],
    columns=["step", "count"],
)
a.out.mkdir(parents=True, exist_ok=True)
out.to_csv(a.out / "named_full_long.csv", index=False)
paired.to_csv(a.out / "named_full_paired.csv", index=False)
states.to_csv(a.out / "named_full_states.csv", index=False)
cnt.to_csv(a.out / "named_full_counts.csv", index=False)
flow.to_csv(a.out / "named_full_flow.csv", index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 3000)
pd.set_option("display.max_colwidth", 80)
print(flow.to_string(index=False))
print(cnt.to_string(index=False))
print(states.round(2).to_string(index=False))
print(
    paired[["contrast", "layer", "pool", "left", "right", "difference", "lower", "upper", "unit"]]
    .round(3)
    .to_string(index=False)
)
print(
    out[["naming", "rank", "layer", "pool", "measure", "estimate", "lower", "upper", "unit", "denominator"]]
    .round(3)
    .to_string(index=False)
)
