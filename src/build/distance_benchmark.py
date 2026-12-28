"""The random reviewer beside the three groups of candidates in Extended Data Fig. 5a (NIH).

    uv run python -I src/build/distance_benchmark.py OUT_DIR LOOPHOLE CSV [--draws 5000] [--seed 42]

OUT_DIR holds school_rule/rows.parquet and school_rule_patch/new_reviewer_flags.parquet; LOOPHOLE is
loophole_by_application.parquet, which names the study section of each application.

The reviewers of an application are its scored standing reviewers without a fixed tie under the school rule, the
best-matched one included. A reviewer counts when the reviewer's unit holds a candidate of the group: any candidate,
one within two coauthorship links of the application's PIs (d2), or one who had coauthored with a PI (d1).

    best_matched   share of applications whose best-matched reviewer counts
    random         a reviewer drawn at random: the share of the application's reviewers who count, averaged over
                   applications with equal weight, as `one reviewer at random` in opportunity_rank.py
    random_other   the same average with the best-matched reviewer left out, as distance_school.py

Intervals: study sections resampled, one set of draws for all rows, so a difference is taken inside each draw.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
for name in ("out_dir", "loophole", "csv"):
    p.add_argument(name, type=Path)
p.add_argument("--draws", type=int, default=5000)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
KEY = ["project_num", "person"]
GROUPS = {"any_hi": "any candidate", "d2_hi": "within two coauthorship links", "d1_hi": "prior coauthor"}
flags = list(GROUPS)

rows = pd.read_parquet(a.out_dir / "school_rule/rows.parquet", columns=[*KEY, "target", *flags])
freed = pd.read_parquet(a.out_dir / "school_rule_patch/new_reviewer_flags.parquet")
# reviewers the school rule frees; those at a co-PI's institution are already among the rows, with the same flags
both = freed.merge(rows, on=KEY, suffixes=("", "_row"))
assert all((both[c] == both[c + "_row"]).all() for c in flags)
pool = pd.concat([rows, freed[[*KEY, *flags]].assign(target=False)]).drop_duplicates(KEY)
# the best-matched reviewer: a freed reviewer who fits better than the one of the institution rule takes the place
top = freed[freed["above"]].sort_values("sim_specter2", ascending=False).drop_duplicates("project_num")
best = pool["target"].to_numpy(dtype=bool) & ~pool["project_num"].isin(top["project_num"]).to_numpy()
best |= pd.MultiIndex.from_frame(pool[KEY]).isin(pd.MultiIndex.from_frame(top[KEY]))
pool[flags] = pool[flags].astype(float)

app = pool.groupby("project_num")
share = {
    "best_matched": pool[best].set_index("project_num")[flags],
    "random": app[flags].mean(),
    "random_other": pool[~best].groupby("project_num")[flags].mean(),
}
assert share["best_matched"].index.is_unique
assert set(share["best_matched"].index) == set(share["random"].index)
section = pd.read_parquet(a.loophole, columns=["project_num", "code"]).set_index("project_num")["code"]
assert set(section.index) == set(share["random"].index), "the applications are the ranked ones"

codes = np.sort(section.unique())
rng = np.random.default_rng(a.seed)
draws = rng.multinomial(len(codes), np.full(len(codes), 1 / len(codes)), size=a.draws).astype(float)
est, boot = {}, {}
for k, S in share.items():
    by = S.groupby(section.reindex(S.index))
    total, n = (
        by.sum().reindex(codes).fillna(0).to_numpy(),
        by.size().reindex(codes).fillna(0).to_numpy(float),
    )
    est[k] = 100 * S.mean()
    boot[k] = pd.DataFrame(100 * (draws @ total) / (draws @ n)[:, None], columns=flags)


def limits(b: pd.Series) -> list:
    return np.percentile(b, [2.5, 97.5]).tolist()


out = []
for c, label in GROUPS.items():
    r = {"group": label}
    for k in share:
        r[k], (r[k + "_lo"], r[k + "_hi"]) = est[k][c], limits(boot[k][c])
    r["difference"] = est["best_matched"][c] - est["random"][c]
    r["difference_lo"], r["difference_hi"] = limits(boot["best_matched"][c] - boot["random"][c])
    r |= {
        "applications": len(share["random"]),
        "applications_with_another_reviewer": len(share["random_other"]),
    }
    r |= {"reviewer_application_pairs": len(pool), "pairs_that_count": int(pool[c].sum())}
    r |= {"study_sections": len(codes), "draws": a.draws, "seed": a.seed}
    out.append(r)
T = pd.DataFrame(out)
a.csv.parent.mkdir(parents=True, exist_ok=True)
T.to_csv(a.csv, index=False)
print(T.round(3).T.to_string(header=False))
