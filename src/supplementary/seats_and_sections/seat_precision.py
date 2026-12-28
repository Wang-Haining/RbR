"""The smallest change the comparison can detect, from the recruitment of both periods together.

The variance adds the Poisson variance of every section, due date and institution cell with the weight the cell has in the estimate, so an
application used in several changes is counted once with its total weight. Writes seat_precision.csv."""

# ruff: noqa: B007, B023, B905, E731, E741, F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import *

E = pd.read_parquet(TABLES / "seat_events.parquet")
C = pd.read_parquet(TABLES / "seat_controls.parquet")
N, O, H = (pd.read_parquet(TABLES / f"seat_{k}.parquet") for k in ("cells", "own", "hits"))
for d in (N, O, H):
    d["d"] = d["due"].to_numpy().astype("datetime64[D]")
n_ = {k: v for k, v in zip(zip(N["code"], N["d"]), N["n"])}
own = {k: v for k, v in zip(zip(O["code"], O["d"], O["cid"]), O["own"])}
hit = {k: v for k, v in zip(zip(H["code"], H["d"], H["cid"]), H["hits"])}
dues = {c: np.sort(v.to_numpy()) for c, v in N.groupby("code")["d"]}
ctl = C.groupby("ev")["cid"].agg(list).to_dict()


def rows_of(z):
    dd = dues[z.code]
    f, a, b, l = (np.datetime64(v, "D") for v in (z.first, z.pre_end, z.post_start, z.last))
    return dd[(dd >= f) & (dd <= a)], dd[(dd >= b) & (dd <= l)]


rows = []
for kind in ("entry", "exit"):
    for name, X in (
        ("all events", E[E["kind"] == kind]),
        ("no other role in the window", E[(E["kind"] == kind) & E["clean_role"]]),
    ):
        coef, W, tn, th, cn, ch = {}, 0.0, 0, 0, 0, 0
        per = []
        for z in X.itertuples():
            p0, p1 = rows_of(z)
            cs = ctl[z.ev]
            q = lambda i, dd: np.array([n_[(z.code, d)] - own.get((z.code, d, i), 0) for d in dd], float)
            a0, a1 = q(z.cid, p0), q(z.cid, p1)
            n0, n1 = a0.sum(), a1.sum()
            if n0 == 0 or n1 == 0:
                continue
            w = n0 * n1 / (n0 + n1)
            W += w
            per.append((z, w))
            tn += n0 + n1
            th += sum(hit.get((z.code, d, z.cid), 0) for d in np.r_[p0, p1])
            for dd, tot, sg in ((p0, n0, -1), (p1, n1, 1)):
                t = q(z.cid, dd)
                for d, m in zip(dd, t):
                    coef[(z.code, d, z.cid)] = coef.get((z.code, d, z.cid), 0) + sg * w * 1 / tot
                Q = np.array([q(j, dd) for j in cs])
                S = Q.sum(0)
                for b, j in enumerate(cs):
                    for e_, d in enumerate(dd):
                        if S[e_] > 0:
                            coef[(z.code, d, j)] = (
                                coef.get((z.code, d, j), 0) - sg * w * (t[e_] / tot) / S[e_]
                            )
                cn += Q.sum()
                ch += sum(hit.get((z.code, d, j), 0) for j in cs for d in dd)
        pt, pc = th / tn, ch / cn
        pbar = (th + ch) / (tn + cn)
        var = (
            sum(v * v * max(n_[(c, d)] - own.get((c, d, i), 0), 0) for (c, d, i), v in coef.items())
            * pt
            / W**2
        )
        se = 1000 * np.sqrt(var)
        rows.append(
            {
                "change": kind,
                "events": name,
                "n_events": len(per),
                "sections": X["code"].nunique(),
                "lineage_groups": X["g"].nunique(),
                "institutions": X["cid"].nunique(),
                "eligible_applications_changing": int(tn),
                "recruitments_changing_pooled": int(th),
                "pooled_rate_per_1000": 1000 * pt,
                "eligible_applications_comparison": int(cn),
                "recruitments_comparison_pooled": int(ch),
                "pooled_rate_comparison_per_1000": 1000 * pc,
                "standard_error_per_1000": se,
                "smallest_change_seen_with_80%_power": 2.80 * se,
                "as_%_of_the_pooled_rate": 100 * 2.80 * se / (1000 * pt),
            }
        )
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "seat_precision.csv", index=False)
print(R.T.to_string())
