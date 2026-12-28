"""What the NIH use test detects in repeated samples: planted recruitment, new samples, the full inference.

    uv run python -I src/planted_power.py --world A --plant move --tag A_move
    bash src/local/planted_power.sh        # the check against lpm and every run reported

The model, the estimate per 1,000 applications and the interval are those of the main use test
(src/build/strategic_full.py, function lpm): a linear probability model with application fixed effects, a 95%
percentile interval over resamples of study sections, and the coefficient of listed top-band institutions
multiplied by the mean number of such institutions per application. Reads data/nih/strategic/units.parquet.

One replicate is a new sample, a new placement and the full inference:
  1. sample     258 study sections are drawn with replacement; a section drawn twice enters as two clusters.
  2. background world A keeps each drawn application's observed outcomes. World B keeps each application's
                number of institutions hosting a team member and redraws which institutions host them from a
                model without any term for listed status (rate proportional to band x size x paper count).
                World F is the sample as observed, with one fixed set of resampling weights (the design of
                src/planted_signal.py, kept for comparison). World P draws applications, not sections, with
                replacement and keeps their outcomes. It is used only for the spread of the estimate: copies
                of one application fall in the same section, which an interval that resamples sections reads
                as dependence, so no interval statistics are reported for it.
  3. planting   for a share q of the applications in the sample, a team member is placed at a listed
                top-band institution that hosted none; if the application already had an institution hosting
                one, one of them is vacated (--plant move, as in planted_signal.py). The planted applications
                at a lower share are a subset of those at a higher share. --plant add vacates nothing,
                --plant bernoulli plants each application with probability q, and --plant sections fills
                whole study sections, taken in random order.
  4. inference  the model is refitted and the interval recomputed from --inner resamples of the replicate's
                own clusters.
The null. In world A the population being sampled is the observed sample, whose coefficient for listed
top-band institutions, beta0, is known. Subtracting beta0 from the outcome of every listed top-band
institution gives a population in which that coefficient is exactly zero and everything else (other
coefficients, dependence within study sections, the distribution of the residuals) is as observed. The model
is linear in the outcome, so the coefficient of every sample and of every resample then falls by exactly
beta0. The rows labelled "exact null" are therefore the replicates with 1000 * n13 * beta0 subtracted from
the estimate and from both interval limits (function summarise); planting acts on the observed 0/1 outcomes
before the subtraction and the width of the interval is unchanged. World B has no such term by construction,
but its rates multiply while the model adds, so the value the model returns there on average without
planting (computed exactly, not simulated) is subtracted in the same way.

Detection is a 95% interval whose lower limit is above zero. Without planting the summary gives both the share
of intervals with the lower limit above zero and the share that exclude zero on either side.

Writes results/nih/strategic/planted_power/<tag>_summary.csv, <tag>_thresholds.csv and <tag>_meta.json, and
the replicates (one row per replicate and share) to work/out/planted_power/<tag>_replicates.parquet. Beside
the replicates, <tag>_lower_limits.npy holds the lower limit at every level from 0.05% to 4% (LEVELS; the
same numpy.percentile call as the 2.5% limit of the interval), rows in the order of the replicate table.
--sub NAME puts all of these in the subfolder NAME of the two folders.

--stream K draws the samples, the placements and the inner resampling weights from streams of the same seed
that are independent of those of stream 0, the default (numpy SeedSequence with spawn key K). --shares gives
the shares of applications in percent (default: SHARES). The placements are nested and neither the samples
nor the inner weights depend on the list of shares, so a share that two lists have in common gives the same
replicates. src/planted_power_calibrate.py uses both to find the level of the lower limit at which the test,
without planting, detects in 2.5% of samples.

--validate N writes nothing: for N replicates it expands the replicate into an explicit table of
application-institution rows at every share and refits it with the function `lpm` of
src/build/strategic_full.py, then prints the largest difference from this script's estimate and interval."""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, RESULTS, ROOT, WORK  # noqa: E402

SHARES = (0.0, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03)
RES = RESULTS / "nih" / "strategic" / "planted_power"
REPS = WORK / "out" / "planted_power"
LEVELS = np.arange(1, 81) / 20  # percent: 0.05, 0.10, ..., 4.00; LEVELS[49] is 2.5
_T = pd.read_csv(RESULTS / "nih" / "strategic" / "use_test.csv").set_index("term")
STORED = tuple(
    _T.loc["excess top-3 hits per 1,000 applications", ["beta_per_1000", "lo", "hi"]].astype(float)
)

ap = argparse.ArgumentParser()
ap.add_argument("--world", choices=["A", "B", "F", "P"], default="A")
ap.add_argument("--plant", choices=["move", "add", "bernoulli", "sections"], default="move")
ap.add_argument("--reps", type=int, default=2000)
ap.add_argument("--inner", type=int, default=2000)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--tag", default=None)
ap.add_argument("--validate", type=int, default=0)
ap.add_argument("--stream", type=int, default=0)
ap.add_argument("--shares", default=None, help="percent of applications, comma separated")
ap.add_argument("--sub", default=None, help="subfolder of the results and replicates folders")
a = ap.parse_args()
if a.shares:
    SHARES = tuple(float(x) / 100 for x in a.shares.split(","))
if a.sub:
    RES, REPS = RES / a.sub, REPS / a.sub
KEY = (a.stream,) if a.stream else ()  # spawn key of the random streams; none for stream 0
TAG = a.tag or f"world{a.world}_{a.plant}_inner{a.inner}"
t_start = time.time()

# --- the model sample and the design, as in lpm; integer codes in the order of the sorted labels, the order
# in which lpm gives its resampling weights
SRC = DATA / "nih" / "strategic" / "units.parquet"
M = pd.read_parquet(SRC)
M = M[M.groupby("project_num")["unit"].transform(lambda s: (s != "off").any() and (s == "off").any())]
U = pd.DataFrame(
    {
        "app": M["project_num"].astype("category").cat.codes.values.astype(np.int32),
        "section": M["code"].astype("category").cat.codes.values.astype(np.int32),
        "unit": M["unit"].astype(str).values,
        "band": M["band"].astype(str).values,
        "size5": M["size5"].values.astype(np.int8),
        "pf5": M["pf5"].values.astype(np.int8),
        "hit": M["hit"].values.astype(np.int8),
    }
)
names, cols = [], []
for b in ["1-3", "4-10", "11+", "unscored"]:
    for u in ["on", "unseen"]:
        names.append(f"{u}:{b}")
        cols.append(((U["unit"] == u) & (U["band"] == b)).astype(float).values)
for b in ["4-10", "11+", "unscored"]:
    names.append(f"band:{b}")
    cols.append((U["band"] == b).astype(float).values)
for j in range(1, 5):
    names.append(f"size5:{j}")
    cols.append((U["size5"] == j).astype(float).values)
    names.append(f"pf5:{j}")
    cols.append((U["pf5"] == j).astype(float).values)
X = np.column_stack(cols)
app = U["app"].values
cnt = np.bincount(app)
Xd = X - (np.apply_along_axis(lambda c: np.bincount(app, weights=c), 0, X) / cnt[:, None])[app]
keep = Xd.std(0) > 0
Xd, names = Xd[:, keep], [n for n, k in zip(names, keep, strict=True) if k]
P, I13 = Xd.shape[1], names.index("on:1-3")
sec = U["section"].values
S, NAPP = int(sec.max()) + 1, len(cnt)
y0 = U["hit"].astype(float).values
top = ((U["unit"] == "on") & (U["band"] == "1-3")).values
off13 = ((U["unit"] == "off") & (U["band"] == "1-3")).values
XX = np.zeros((S, P, P))
np.add.at(XX, sec, Xd[:, :, None] * Xd[:, None, :])
# X is centred within applications, so the centred outcome is not needed: sum(Xd * (y - mean)) = sum(Xd * y)
Xy0 = np.zeros((S, P))
np.add.at(Xy0, sec, Xd * y0[:, None])
XX_app, Xy_app = np.zeros((NAPP, P, P)), np.zeros((NAPP, P))  # the same sums by application, for world P
np.add.at(XX_app, app, Xd[:, :, None] * Xd[:, None, :])
np.add.at(Xy_app, app, Xd * y0[:, None])
n13_app = np.bincount(app, weights=top.astype(float), minlength=NAPP)
RC = np.finfo(float).eps * P  # the cut-off numpy.linalg.lstsq uses with rcond=None


def solve_row(A: np.ndarray) -> np.ndarray:
    """Row I13 of the pseudo-inverse of each matrix in A (the last two axes)."""
    return np.linalg.pinv(A, rcond=RC, hermitian=True)[..., I13, :]


app_sec = pd.Series(sec).groupby(app).first().values  # section of each application
assert (pd.Series(sec).groupby(app).nunique() == 1).all(), "applications must nest in study sections"


def groups(key: np.ndarray, n: int) -> dict:
    """Positions of each value 0..n-1 of key."""
    o = np.argsort(key, kind="stable")
    return dict(enumerate(np.split(o, np.cumsum(np.bincount(key, minlength=n))[:-1])))


rows_of, apps_of = groups(app, NAPP), groups(app_sec, S)
napp_s = np.bincount(app_sec, minlength=S).astype(float)
n13_s = np.bincount(sec, weights=top.astype(float), minlength=S)
N13 = n13_s.sum() / NAPP
top_rows = {k: v[top[v]] for k, v in rows_of.items()}
hit_rows0 = {k: v[y0[v] == 1] for k, v in rows_of.items()}

# --- gate: the engine on the sample as observed must give the stored estimate and interval
g0 = solve_row(XX.sum(0))
beta0 = float(g0 @ Xy0.sum(0))
W42 = np.random.default_rng(42).multinomial(S, np.full(S, 1 / S), size=2000).astype(float)
bb42 = np.einsum("bp,bp->b", solve_row(np.tensordot(W42, XX, 1)), W42 @ Xy0)
got = (1000 * beta0 * N13, 1000 * np.percentile(bb42, 2.5) * N13, 1000 * np.percentile(bb42, 97.5) * N13)
assert np.allclose(got, STORED, atol=1e-8), (got, STORED)
print(
    f"gate passed: {got[0]:.6f} ({got[1]:.6f} to {got[2]:.6f}) per 1,000 applications, as stored", flush=True
)

# --- world B: a rate for each institution of an application that ignores listed status
cell = U[["band", "size5", "pf5"]].astype(str).agg("|".join, axis=1)
Z = pd.get_dummies(U[["band", "size5", "pf5"]].astype(str), drop_first=True).astype(float)
Z.insert(0, "const", 1.0)
zc = Z.assign(hit=y0, n=1.0).groupby(cell).agg({**{c: "first" for c in Z.columns}, "hit": "sum", "n": "sum"})
Zc, hc, nc = zc[Z.columns].values, zc["hit"].values, zc["n"].values
gam = np.zeros(Zc.shape[1])
gam[0] = np.log(hc.sum() / nc.sum())
for _ in range(
    50
):  # Poisson log-linear model of hits on band, size fifth and paper-count fifth, by Newton steps
    mu = nc * np.exp(Zc @ gam)
    step = np.linalg.solve(Zc.T @ (mu[:, None] * Zc), Zc.T @ (hc - mu))
    gam += step
    if np.abs(step).max() < 1e-10:
        break
rate = np.exp(Z.values @ gam)
h_app = np.bincount(app, weights=y0, minlength=NAPP).astype(int)
hit_apps = np.flatnonzero(h_app > 0)
prob_of = {k: rate[rows_of[k]] / rate[rows_of[k]].sum() for k in hit_apps}
# what the model of the main test returns on average in world B before any planting: the redrawn outcomes have
# no term for listed status, but their rates multiply while the model adds, so the value need not be zero
Ey = np.zeros(len(U))
for k in hit_apps:
    pk = prob_of[k]
    assert h_app[k] in (1, 2)
    Ey[rows_of[k]] = (
        pk if h_app[k] == 1 else pk + pk * ((pk / (1 - pk)).sum() - pk / (1 - pk))
    )  # inclusion in 2 draws
betaB = float(g0 @ (Xd * Ey[:, None]).sum(0))
print(f"world B: model value without planting {1000 * betaB * N13:.3f} per 1,000 applications", flush=True)

# separate streams, so that runs share what they have in common: the samples and the inner resampling weights
# are the same in every run of worlds A and B, and the planting variants differ only in the planting
rng_s, rng_b, rng_i = (
    np.random.default_rng(np.random.SeedSequence([a.seed, j], spawn_key=KEY)) for j in (0, 1, 3)
)
rng_p = np.random.default_rng(
    np.random.SeedSequence(
        [a.seed, 2, ["move", "add", "bernoulli", "sections"].index(a.plant)], spawn_key=KEY
    )
)
V_fixed = W42[: a.inner] if a.world == "F" else None
if a.world == "F" and a.inner != 2000:
    V_fixed = np.random.default_rng(42).multinomial(S, np.full(S, 1 / S), size=a.inner).astype(float)
rec, lows, NONE = [], [], np.array([], dtype=int)
if a.validate:  # the model function of the analysis repository, unchanged
    import ast

    tree = ast.parse((ROOT / "src" / "build" / "strategic_full.py").read_text())
    ns = {"np": np, "pd": pd, "DRY": False}
    exec(
        compile(
            ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "lpm"], []),
            "lpm",
            "exec",
        ),
        ns,
    )
    worst = np.zeros(3)
    a.reps, a.inner = a.validate, 2000
for r in range(a.reps):
    # 1. sample: clusters cs (a section drawn twice is two clusters)
    if a.world == "P":  # applications drawn with replacement; the clusters are the sections that received any
        ca = rng_s.multinomial(NAPP, np.full(NAPP, 1 / NAPP))
        XXr, Xyr = np.zeros((S, P, P)), np.zeros((S, P))
        np.add.at(XXr, app_sec, ca[:, None, None] * XX_app)
        np.add.at(Xyr, app_sec, ca[:, None] * Xy_app)
        napp_sr = np.bincount(app_sec, weights=ca, minlength=S)
        n13_sr = np.bincount(app_sec, weights=ca * n13_app, minlength=S)
        c = (napp_sr > 0).astype(int)
        cs = np.flatnonzero(c)
        ac_app = np.repeat(np.arange(NAPP), ca)  # application of each application copy
        ac_clu = np.cumsum(c)[app_sec[ac_app]] - 1  # its cluster
    else:
        XXr, Xyr, napp_sr, n13_sr = XX, Xy0, napp_s, n13_s
        c = np.ones(S, dtype=int) if a.world == "F" else rng_s.multinomial(S, np.full(S, 1 / S))
        cs = np.repeat(np.arange(S), c)
        ac_app = np.concatenate([apps_of[s] for s in cs])
        ac_clu = np.concatenate([np.full(len(apps_of[s]), i) for i, s in enumerate(cs)])
    C = len(cs)
    napp_r, n13_r = napp_sr[cs].sum(), n13_sr[cs].sum() / napp_sr[cs].sum()
    # 2. background
    Xyc = Xyr[cs].copy()
    bg = {}  # application copy -> rows hosting a team member, when redrawn
    if a.world == "B":
        Xyc[:] = 0.0
        for i in np.flatnonzero(h_app[ac_app] > 0):
            k = ac_app[i]
            rr = rng_b.choice(rows_of[k], size=h_app[k], replace=False, p=prob_of[k])
            bg[i] = rr
            Xyc[ac_clu[i]] += Xd[rr].sum(0)
    # 3. planting, in one random order shared by all shares
    if a.plant == "sections":  # planted applications fill whole clusters, clusters in random order
        order = np.lexsort((rng_p.random(len(ac_app)), rng_p.permutation(C)[ac_clu]))
    else:
        order = rng_p.permutation(len(ac_app))
    ks = [int(round(q * napp_r)) for q in SHARES]
    if a.plant == "bernoulli":  # each application plants with probability q; counts nested across shares
        u = np.sort(rng_p.random(int(napp_r)))
        ks = [int(np.searchsorted(u, q)) for q in SHARES]
    kmax = ks[-1]
    dX, dclu, d_on, d_off, moves = [], [], [], [], []
    for i in order:
        if len(dX) == kmax:
            break
        k = ac_app[i]
        hits = bg.get(i, NONE) if a.world == "B" else hit_rows0[k]
        free = np.setdiff1d(top_rows[k], hits, assume_unique=True)
        if not len(free):
            continue
        new = rng_p.choice(free)
        v = Xd[new].copy()
        on_gone = off_gone = 0
        old = -1
        if len(hits) and a.plant != "add":
            old = rng_p.choice(hits)
            v -= Xd[old]
            on_gone, off_gone = int(top[old]), int(off13[old])
        moves.append((i, new, old))
        dX.append(v)
        dclu.append(ac_clu[i])
        d_on.append(on_gone)
        d_off.append(off_gone)
    dX, dclu = np.array(dX).reshape(-1, P), np.array(dclu, dtype=int)
    d_on, d_off = np.cumsum([0, *d_on]), np.cumsum([0, *d_off])
    # 4. inference: point estimate and the interval from resamples of the replicate's clusters
    g = solve_row(np.tensordot(c.astype(float), XXr, 1))
    V = V_fixed if a.world == "F" else rng_i.multinomial(C, np.full(C, 1 / C), size=a.inner).astype(float)
    if a.validate:  # the weights lpm will draw for a table with C clusters
        V = np.random.default_rng(42).multinomial(C, np.full(C, 1 / C), size=2000).astype(float)
    Wi = np.zeros((a.inner, S))
    np.add.at(Wi.T, cs, V.T)
    G = solve_row(np.tensordot(Wi, XXr, 1))
    done = 0
    for q, kq in zip(SHARES, ks, strict=True):
        kq = min(kq, len(dX))
        np.add.at(Xyc, dclu[done:kq], dX[done:kq])
        done = kq
        est = float(g @ Xyc.sum(0))
        eb = ((G @ Xyc.T) * V).sum(1)
        lo, hi = np.percentile(eb, [2.5, 97.5])
        f = 1000 * n13_r
        lows.append(f * np.percentile(eb, LEVELS))
        rec.append(
            (
                r,
                q,
                napp_r,
                n13_r,
                kq,
                kq - d_on[kq],
                d_on[kq],
                d_off[kq],
                f * est,
                f * lo,
                f * hi,
                f * eb.std(ddof=1),
                f * float(g @ dX[:kq].sum(0)),
                f * (betaB if a.world == "B" else beta0),
                len(np.unique(dclu[:kq])),
                C,
            )
        )
        if a.validate:
            yk = {
                i: set((bg.get(i, NONE) if a.world == "B" else hit_rows0[ac_app[i]]).tolist())
                for i in range(len(ac_app))
            }
            for i, new, old in moves[:kq]:
                yk[i].add(int(new))
                yk[i].discard(int(old))
            rows = np.concatenate([rows_of[k] for k in ac_app])
            copy = np.repeat(np.arange(len(ac_app)), [len(rows_of[k]) for k in ac_app])
            hit = np.fromiter(
                (rw in yk[i] for i, rw in zip(copy, rows, strict=True)), dtype=np.int8, count=len(rows)
            )
            T = pd.DataFrame(
                {
                    "project_num": [f"a{i:05d}" for i in copy],
                    "code": [f"c{ac_clu[i]:04d}" for i in copy],
                    "unit": U["unit"].values[rows],
                    "band": U["band"].values[rows],
                    "size5": U["size5"].values[rows],
                    "pf5": U["pf5"].values[rows],
                    "hit": hit,
                }
            )
            L = ns["lpm"](T).set_index("term").loc["excess top-3 hits per 1,000 applications"]
            d = np.abs([L["beta_per_1000"] - f * est, L["lo"] - f * lo, L["hi"] - f * hi])
            worst = np.maximum(worst, d)
            print(
                f"replicate {r} share {100 * q:.2f}%: rows {len(T)}, applications "
                f"{T['project_num'].nunique()}, clusters {T['code'].nunique()}, hits {int(hit.sum())} | lpm "
                f"{L['beta_per_1000']:.6f} ({L['lo']:.6f} to {L['hi']:.6f}) | difference {d.max():.2e}",
                flush=True,
            )
    if r in (0, 9, 99) or (r + 1) % 500 == 0:
        print(f"replicate {r + 1}/{a.reps}  {time.time() - t_start:.0f} s", flush=True)

if a.validate:
    print(
        f"world {a.world}, planting {a.plant}: largest difference from lpm over {a.validate} replicates and "
        f"{len(SHARES)} shares: estimate {worst[0]:.2e}, lower limit {worst[1]:.2e}, upper limit "
        f"{worst[2]:.2e} (per 1,000 applications)"
    )
    sys.exit(0)
R = pd.DataFrame(
    rec,
    columns=[
        "rep",
        "share",
        "applications",
        "n13",
        "planted",
        "net_new_listed",
        "vacated_listed_top",
        "vacated_off_top",
        "est",
        "lo",
        "hi",
        "se_boot",
        "planted_part_of_est",
        "background_population",
        "clusters_planted",
        "clusters",
    ],
)
R["true_new_per_1000"] = 1000 * R["net_new_listed"] / R["applications"]
R["planted_per_1000"] = 1000 * R["planted"] / R["applications"]
RES.mkdir(parents=True, exist_ok=True)
REPS.mkdir(parents=True, exist_ok=True)
R.to_parquet(REPS / f"{TAG}_replicates.parquet", index=False)
np.save(REPS / f"{TAG}_lower_limits.npy", np.array(lows))


def summarise(R: pd.DataFrame, null: bool) -> pd.DataFrame:
    """Per share: what was planted, bias, spread, coverage and rejection, with Monte Carlo standard errors."""
    shift = R["background_population"] if null else 0.0
    est, lo, hi = R["est"] - shift, R["lo"] - shift, R["hi"] - shift
    truth = R["true_new_per_1000"] + (0.0 if null else R["background_population"])
    D = pd.DataFrame(
        {
            "share": R["share"],
            "planted": R["planted"],
            "net": R["net_new_listed"],
            "tp": R["planted_per_1000"],
            "tn": R["true_new_per_1000"],
            "pshare": 100 * R["planted"] / R["applications"],
            "clu": R["clusters_planted"],
            "est": est,
            "err": est - truth,
            "se": R["se_boot"],
            "half": (hi - lo) / 2,
            "cover": (lo <= truth) & (truth <= hi),
            "above": lo > 0,
            "below": hi < 0,
        }
    )
    out = []
    for q, d in D.groupby("share"):
        n = len(d)

        def mc(p, n=n):
            return np.sqrt(p * (1 - p) / n)

        pa, pb, pc = d["above"].mean(), d["below"].mean(), d["cover"].mean()
        out.append(
            {
                "share_%": 100 * q,
                "replicates": n,
                "planted_mean": d["planted"].mean(),
                "planted_share_%_mean": d["pshare"].mean(),
                "clusters_planted_mean": d["clu"].mean(),
                "net_new_listed_mean": d["net"].mean(),
                "planted_per_1000": d["tp"].mean(),
                "true_new_per_1000": d["tn"].mean(),
                "estimate_mean": d["est"].mean(),
                "bias": d["err"].mean(),
                "bias_mc_se": d["err"].std(ddof=1) / np.sqrt(n),
                "empirical_sd": d["est"].std(ddof=1),
                "se_boot_mean": d["se"].mean(),
                "interval_half_width_mean": d["half"].mean(),
                "coverage_%": 100 * pc,
                "coverage_mc_se": 100 * mc(pc),
                "lower_bound_above_zero_%": 100 * pa,
                "above_mc_se": 100 * mc(pa),
                "interval_excludes_zero_%": 100 * (pa + pb),
                "excludes_mc_se": 100 * mc(pa + pb),
            }
        )
    return pd.DataFrame(out)


def threshold(above: np.ndarray, x: np.ndarray, level: float) -> float:
    """The planted amount at which the share of intervals above zero reaches `level`, by linear interpolation.
    above, x: replicates by shares."""
    p, v = above.mean(0), x.mean(0)
    if p.max() < level:
        return np.nan
    j = int(np.argmax(p >= level))
    return (
        float(v[j])
        if j == 0
        else float(v[j - 1] + (level - p[j - 1]) / (p[j] - p[j - 1]) * (v[j] - v[j - 1]))
    )


parts, thr = [], []
LAB = {
    ("A", False): "sections resampled, outcomes as observed",
    ("A", True): "sections resampled, observed excess removed (exact null)",
    ("B", False): "sections resampled, outcomes redrawn without listed status",
    ("B", True): "sections resampled, outcomes redrawn, model value removed (exact null)",
    ("F", False): "sample as observed, placement only",
    ("P", False): "applications resampled, outcomes as observed",
    ("P", True): "applications resampled, observed excess removed (exact null)",
}
for null in (False,) if a.world == "F" else (False, True):
    s = summarise(R, null)
    s.insert(0, "background", LAB[(a.world, null)])
    parts.append(s)
    if a.world == "P":
        s[
            [
                "se_boot_mean",
                "interval_half_width_mean",
                "coverage_%",
                "coverage_mc_se",
                "lower_bound_above_zero_%",
                "above_mc_se",
                "interval_excludes_zero_%",
                "excludes_mc_se",
            ]
        ] = np.nan
    if a.world in "AB" and a.reps >= 100 and len(SHARES) > 1:
        brng = np.random.default_rng(a.seed)
        Rw = R.assign(
            above=(R["lo"] - (R["background_population"] if null else 0.0)) > 0, pct=100 * R["share"]
        )
        ab = Rw.pivot(index="rep", columns="share", values="above").values.astype(float)
        for level in (0.8, 0.9):
            for x, lab in (
                ("pct", "% of applications"),
                ("true_new_per_1000", "new listed institutions per 1,000 applications"),
            ):
                xv = Rw.pivot(index="rep", columns="share", values=x).values
                pt = threshold(ab, xv, level)
                bs = [threshold(ab[i], xv[i], level) for i in brng.integers(len(ab), size=(1000, len(ab)))]
                blo, bhi = np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
                print(
                    f"[{s['background'].iloc[0]}] planted amount with the lower limit above zero in "
                    f"{level:.0%} of samples: {pt:.2f} {lab} (Monte Carlo 95% {blo:.2f} to {bhi:.2f})"
                )
                thr.append(
                    {
                        "background": s["background"].iloc[0],
                        "level": level,
                        "unit": lab,
                        "value": pt,
                        "mc_lo": blo,
                        "mc_hi": bhi,
                    }
                )
T = pd.concat(parts, ignore_index=True)
T.to_csv(RES / f"{TAG}_summary.csv", index=False)
if thr:
    pd.DataFrame(thr).to_csv(RES / f"{TAG}_thresholds.csv", index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
print(T.round(2).to_string(index=False))
meta = {
    "tag": TAG,
    "world": a.world,
    "plant": a.plant,
    "replicates": a.reps,
    "inner_resamples": a.inner,
    "seed": a.seed,
    "stream": a.stream,
    "shares": SHARES,
    "input_md5": hashlib.md5(SRC.read_bytes()).hexdigest(),
    "script_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
    "python": sys.version.split()[0],
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "machine": platform.machine(),
    "seconds": round(time.time() - t_start, 1),
    "applications": NAPP,
    "sections": S,
    "parameters": P,
    "n13": N13,
}
(RES / f"{TAG}_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
print(json.dumps(meta))
