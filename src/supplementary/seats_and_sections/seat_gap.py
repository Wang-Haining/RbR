"""The gap between the institution and its matched institutions before the change and after it, each with its own interval.

Three samples: all changes; changes where nobody from the institution had been on the section's rosters in any other role in the window (before the
seat for a gain, after it for a loss); and the rest, where somebody had, mostly as a temporary reviewer. Same changes, matched institutions and
weights as seat_estimate.py, whose row tables it reads. Relative rate = rate of the institution / rate of its matched institutions. 2,000 resamples
of review groups. Writes seat_gap.csv."""

# ruff: noqa: B023, E731, E741, F403, F405

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seat_lib import *

NAMES = [
    "co-PI at the institution",
    "co-PI at the institution, not a member of the section",
    "paper of the contact PI with the institution in the year before",
]
ids = sorted(E["g"].unique())
W = weights(len(ids))
out = []
for n, name in enumerate(NAMES):
    x = pd.read_parquet(
        TABLES / f"seat_rows_{n}.parquet", columns=["ev", "row", "side", "round", "t", "y", "c", "cy"]
    )
    R = per_event(x)
    clean = META["clean_role"].reindex(R.index).to_numpy(bool)
    for kind, sample, lab in (
        (k, s, l)
        for k, l in (
            ("entry", ("before the seat", "after the seat begins")),
            ("exit", ("while the seat is held", "after it lapses")),
        )
        for s in ("all events", "no other role in the window", "another role in the window")
    ):
        r = R[
            (R["kind"] == kind)
            & (
                np.ones(len(R), bool)
                if sample == "all events"
                else clean
                if sample.startswith("no")
                else ~clean
            )
        ]
        g = pd.Categorical(r["g"], categories=ids).codes
        w = r["w"].to_numpy()
        s = lambda v: np.bincount(g, weights=w * v.to_numpy(), minlength=len(ids))
        d = np.bincount(g, weights=w, minlength=len(ids))
        for side, h, c, m in ((lab[0], "h0", "x0", "n0"), (lab[1], "h1", "x1", "n1")):
            a, b = s(r[h] / r[m]), s(r[c] / r[m])
            A_, B_, D_ = a.sum(), b.sum(), d.sum()
            ga, gb, gd = W @ a, W @ b, W @ d
            lo, hi = interval((ga - gb) / gd)
            q = interval(ga / gb)
            out.append(
                {
                    "change": kind,
                    "outcome": name,
                    "sample": sample,
                    "period": side,
                    "events": len(r),
                    "applications": int(r[m].sum()),
                    "with_outcome": int(r[h].sum()),
                    "institution_per_1000": 1000 * A_ / D_,
                    "comparisons_per_1000": 1000 * B_ / D_,
                    "gap_per_1000": 1000 * (A_ - B_) / D_,
                    "lo": 1000 * lo,
                    "hi": 1000 * hi,
                    "relative_rate": A_ / B_,
                    "rr_lo": q[0],
                    "rr_hi": q[1],
                }
            )
R = pd.DataFrame(out)
R.to_csv(RESULTS / "seat_gap.csv", index=False)
print(R.assign(outcome=R["outcome"].str[:46]).round(2).to_string())
