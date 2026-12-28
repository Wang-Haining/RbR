"""Recruitment from institutions recently listed on the actual study section against those listed on its most similar other section.

    uv run python -I src/supplementary/seats_and_sections/section_estimate.py [K ...]     # sections to use; several are stacked with equal weight within the application
                                                                                      # (default 1), then without the middle step and the restricted samples

One table per application, one outcome per institution. Linear probability model with application effects; dummies for the group of the institution
(section_units.py) by its rank on the roster that defines the group; covariates in three steps. Two contrasts at each rank band and over all ranks:
    listed on the actual section only  minus  listed on the other section only
    (listed minus former, actual)      minus  (listed minus former, other)
Intervals: 2,000 resamples of review groups (lo, hi) and of study sections; t intervals with two-way clustering by review group and institution.
Writes section_counts[_K].csv, section_match[_K].csv and section_estimates[_K].csv."""

# ruff: noqa: F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from section_lib import *

KS = [int(x) for x in sys.argv[1:]] or [1]
TAG = "" if KS == [1] else "_" + "".join(map(str, KS))
U = table(KS)

sign = {
    "listed on the actual section only minus listed on the other only": {"A only": 1, "N only": -1},
    "listed minus former, actual section": {"A only": 1, "A former": -1},
    "listed minus former, other section": {"N only": 1, "N former": -1},
    "difference of the two listed minus former gaps": {
        "A only": 1,
        "A former": -1,
        "N only": -1,
        "N former": 1,
    },
}
S = {
    "applications with an outside co-PI": U["outside"],
    "all eligible applications": pd.Series(True, index=U.index),
}
rows, cnt = [], []
for name, m in S.items():
    for sup in (True, False):
        for extra in (
            "",
            "without sections grouped by topic alone",
            "without institutions formerly on the other roster",
            "field measures without the members of either section",
        ):
            if extra and not extra.startswith("field") and (not sup or KS != [1]):
                continue
            D = U[m & (U["support"] | (not sup))]
            if extra.startswith("without sections"):
                D = D[D["code"].map(info["how"]) != "topic"]
            if extra.startswith("without inst"):
                D = D[~D["cross"]]
            lab = {
                "sample": name,
                "support": "three best on the other roster fit at least as well as the tenth on the actual one"
                if sup
                else "none",
                "restriction": extra,
                "applications": D["project_num"].nunique(),
                "sections": D["code"].nunique(),
                "lineage_groups": D["g"].nunique(),
            }
            if not extra:
                t = (
                    D.groupby(["group", "band"])
                    .agg(units=("hit", "size"), recruited=("hit", "sum"), fit=("fit", "mean"))
                    .reset_index()
                )
                cnt.append(t.assign(sample=name, support=sup, per_1000=1000 * t["recruited"] / t["units"]))
            for covs in ("all",) if extra else ("none", "fit", "all") if KS == [1] else ("none", "all"):
                F = fit(D, covs, field=FIELD_X if extra.startswith("field") else FIELD)
                av = {
                    b: float(sum(F["n"].get((g, b), 0) for g in ("A only", "N only")))
                    for b in [*B3, "unscored"]
                }
                tot = sum(av.values())
                for cname, c in sign.items():
                    for b in ("1-3", "4-10", "11+", "all ranks"):
                        combo = (
                            {(g, b): float(q) for g, q in c.items()}
                            if b != "all ranks"
                            else {(g, x): q * av[x] / tot for g, q in c.items() for x in av}
                        )
                        rows.append(
                            lab
                            | {
                                "covariates": {
                                    "none": "application effects only",
                                    "fit": "and fit, size, papers",
                                    "all": "and strength, field, network",
                                }[covs],
                                "contrast": cname,
                                "ranks": b,
                            }
                            | lin(F, combo)
                        )
R = pd.DataFrame(rows)
R.to_csv(RESULTS / f"section_estimates{TAG}.csv", index=False)
C = pd.concat(cnt)
C.to_csv(RESULTS / f"section_counts{TAG}.csv", index=False)
o = U.drop_duplicates("key")
q = U.assign(
    a=U["group"].isin(["A only", "both"]) | ((U["group"] == "mixed") & U["rank_eqA"].notna()),
    n=U["group"].isin(["N only", "both"]),
)
T = []
for name, m in S.items():
    for sup in (True, False):
        z = o[m.loc[o.index] & (o["support"] | (not sup))]
        h = U[U["key"].isin(set(z["key"])) & (U["band"] == "1-3")]
        T.append(
            {
                "sample": name,
                "support": sup,
                "applications": len(z),
                "topic_similarity_median": z["cosine"].median(),
                "topic_similarity_q1": z["cosine"].quantile(0.25),
                "topic_similarity_q3": z["cosine"].quantile(0.75),
                "listed_members_actual": z["listedA"].median(),
                "listed_members_other": z["listedN"].median(),
                "share_of_actual_members_on_both": float((z["people_both"].fillna(0) / z["listedA"]).mean()),
                "fit_of_third_best_actual": z["thirdA"].mean(),
                "fit_of_third_best_other": z["thirdN"].mean(),
                "fit_of_tenth_actual": z["tenthA"].mean(),
                "institutions_A_only": int((U["key"].isin(set(z["key"])) & (U["group"] == "A only")).sum()),
                "institutions_N_only": int((U["key"].isin(set(z["key"])) & (U["group"] == "N only")).sum()),
                "institutions_on_both": int(
                    (U["key"].isin(set(z["key"])) & U["group"].isin(["both", "mixed"])).sum()
                ),
            }
        )
pd.DataFrame(T).to_csv(RESULTS / f"section_match{TAG}.csv", index=False)
print(pd.DataFrame(T).round(3).T.to_string())
c = C[C["group"].isin(["A only", "N only", "A former", "N former", "both", "mixed"]) & (C["support"])]
print(
    c.pivot_table(
        index=["sample", "group"], columns="band", values=["units", "recruited"], aggfunc="sum"
    ).to_string()
)
r = R[(R["ranks"].isin(["1-3", "all ranks"])) & R["contrast"].str.contains("only minus|difference of")]
print(
    r.assign(
        sample=r["sample"].str[:12],
        contrast=r["contrast"].str[:14],
        covariates=r["covariates"].str[:24],
        support=r["support"].str[:5],
        restriction=r["restriction"].str[:22],
    )[
        [
            "sample",
            "support",
            "restriction",
            "covariates",
            "contrast",
            "ranks",
            "per_1000",
            "lo",
            "hi",
            "section_lo",
            "section_hi",
            "two_way_lo",
            "two_way_hi",
        ]
    ]
    .round(2)
    .to_string()
)
