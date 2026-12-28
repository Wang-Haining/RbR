"""Share of the fit advantage lost at NIH when the panel is not the three closest reviewers.

    UNIT=school COPI=B uv run python -I src/panelfit_noisy.py

The cost in panelfit_nih.py and panelfit_edge.py takes the panel to be the three eligible standing reviewers
with the highest fit score. Here the panel of three is formed in two other ways and the three shares of
panelfit_edge.py are recomputed (collaborative tie A, institutional tie B, costliest institution among those
that hold a candidate), each with its random comparator.

Noisy assignment (s0, s0.5, s1, s2): the panel is the three eligible reviewers with the highest fit score
plus noise, the noise normal, independent across application-reviewer pairs, with SD equal to s times the
roster SD of the fit score. One standard normal is drawn per pair and reused for every s, every split and
the panels before and after a removal. s0 is the construction of panelfit_nih.py.

Top five (top5): the panel is three reviewers drawn at random from the five eligible reviewers with the
highest fit score (all of them when fewer than five are eligible; at least three). One uniform number is
drawn per pair; the three drawn are the three with the highest number among the five, before and after a
removal.

As in panelfit_eval.py, the panel is formed on one half of each reviewer's papers (the fit score that
assignment sees, to which the noise is added) and valued on the other half (panel fit, roster mean, roster
SD, fit advantage); the two directions and the 20 splits are averaged within an application. Eligibility,
the reviewers recused through A and B, the institution groups and the institutions that hold a candidate
are those of panelfit_nih.py, imported from it. Routes: A, B as in panelfit_eval.recusal; `max` and `maxc`,
the institution that panelfit_eval.choose names on the fit score without noise (the applicant aims by fit
and does not see the assignment); `cmean`, one institution at random among those that hold a candidate;
`maxc_seen`, the institution among those that hold a candidate whose removal lowers the fit of the panel
actually formed the most (the applicant sees the assignment). Random draws use seed 42 with the position of
the application.

Shares and intervals as in panelfit_edge.py (sum of losses over sum of fit advantages; 2,000 resamples of
study sections, seed 42, the same stream for every variant).
Reads what panelfit_nih.py reads, out/strategic_B/loophole_by_application.parquet (study section) and, to
check s0, out/panel_fit_routes/nih_by_application.parquet and the file named by EDGE_REF (edge_table.csv);
writes out/panel_fit_noisy/{noisy_by_application.parquet,noisy_table.csv,summary.txt}. With UNIT=school
both folders carry the suffix _school.
"""

import os
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "build")]
import panelfit_eval as pe  # noqa: E402
import panelfit_nih as pn  # noqa: E402  loads the tables at import
from paths import OUT as WORK_OUT  # noqa: E402

warnings.filterwarnings("ignore")
UNIT = os.environ.get("UNIT", "")  # as in panelfit_nih.py
DEST = WORK_OUT / ("panel_fit_noisy" + ("_" + UNIT if UNIT else ""))
K = 3
MIN_EL = K + 1
TOP = 5
SV = (0.0, 0.5, 1.0, 2.0)
NOISY = ("s0", "s0.5", "s1", "s2")
VARIANTS = (*NOISY, "top5")
KEEP = ("max", "maxc", "cmean")
DRAWS = 2000
TFI = {n: i for i, n in enumerate(pe.TF)}
RFI = {n: i for i, n in enumerate(pe.RF)}
COLS = ["route", "n_eval", "n_base", "fix_sd", "r_fix_sd", "rg_fix_sd", "sd", "panel", "roster_mean"]
COLS += ["n_removed", "n", "n_el", "fix", "r_fix", "rg_fix"]


def choose_seen(key, vals, ok, grp, cand: set) -> int | None:
    """The institution in cand whose removal lowers the fit (vals) of the panel formed on key the most;
    panelfit_eval.choose's `maxc` when key is vals."""
    if not cand:
        return None
    e = np.flatnonzero(ok)
    o = e[np.argsort(-key[e], kind="stable")]
    g, v = grp[o], vals[o]
    base, first = float(v[:K].mean()), {}
    for c, x in zip(g.tolist(), v.tolist(), strict=True):
        first.setdefault(c, x)
    fc = [(base - pe.after(g, v, c, K, base), x, c) for c, x in first.items() if c in cand]
    fc = sorted(f for f in fc if np.isfinite(f[0]))
    return int(fc[-1][2]) if fc else None


def panel5(sel, u, pool: np.ndarray) -> np.ndarray | None:
    """Three at random from the five closest of the pool: the three with the highest u among the (up to)
    five highest sel, in order of sel. None when the pool holds fewer than three."""
    if len(pool) < K:
        return None
    top = pool[np.argsort(-sel[pool], kind="stable")[:TOP]]
    return top[np.sort(np.argsort(-u[top], kind="stable")[:K])]


def evaluate5(sel, mea, u, el, grp, targets: dict, cand: set) -> tuple:
    """One application, one split, one direction, top five: the loss in panel fit when each target
    institution leaves. Returns (name -> values in the order of panelfit_eval.TF, panel before)."""
    e = np.flatnonzero(el)
    if len(e) < MIN_EL or len(sel) < 5:
        return {}, None
    before = panel5(sel, u, e)
    bf, bs, sd = float(mea[before].mean()), float(sel[before].mean()), mea.std(ddof=1)
    ge = grp[e]
    top = set(grp[e[np.argsort(-sel[e], kind="stable")[:TOP]]].tolist())
    loss, first = {}, {}
    for c, x in zip(ge.tolist(), sel[e].tolist(), strict=True):
        first[c] = max(x, first.get(c, -np.inf))
    for c in first:
        if c not in top:  # the five closest are untouched: the panel stays
            loss[c] = (0.0, 0.0)
            continue
        a = panel5(sel, u, e[ge != c])
        loss[c] = (np.nan, np.nan) if a is None else (bf - float(mea[a].mean()), bs - float(sel[a].mean()))
    rg = float(np.nanmean([v[0] for v in loss.values()]))
    t = dict(targets)
    fc = sorted((v[1], first[c], c) for c, v in loss.items() if c in cand and np.isfinite(v[1]))
    if fc:
        t["maxc_seen"] = fc[-1][2]
    out = {}
    for name, x in t.items():
        if isinstance(x, tuple):
            r = np.array([loss[int(c)][0] for c in x[0]])
            r = r[np.isfinite(r)]
            if not len(r):
                continue
            lo = float(r.mean())
        else:
            lo = loss[x][0]
            if not np.isfinite(lo):
                continue
        v = np.full(len(pe.TF), np.nan)
        for f, val in (
            ("fix_sd", lo / sd),
            ("rg_fix_sd", rg / sd),
            ("fix", lo),
            ("rg_fix", rg),
            ("n", len(sel)),
            ("n_el", len(e)),
            ("sd", sd),
            ("panel", bf),
            ("roster_mean", mea.mean()),
        ):
            v[TFI[f]] = val
        out[name] = (v, np.zeros(1))
    return out, before


def recusal5(sel, mea, u, today, rec):
    """One application, one split, one direction, top five: the loss in panel fit from the reviewers a
    route recuses (None, False as panelfit_eval.recusal). As many removed at random: the expected fit of the
    five closest of those left (of all left when fewer than five)."""
    n_t = int(today.sum())
    if n_t < MIN_EL or len(sel) < 5:
        return None
    if not rec.any():
        return False
    b = np.flatnonzero(today | rec)
    bf = float(mea[panel5(sel, u, b)].mean())
    af = float(mea[panel5(sel, u, np.flatnonzero(today))].mean())
    ma = mea[b[np.argsort(-sel[b], kind="stable")]]
    q = min(TOP, n_t)
    raf = float(pe.weights(len(b), q)[n_t - q] @ ma)
    sd = mea.std(ddof=1)
    v = np.full(len(pe.RF), np.nan)
    for f, val in (
        ("fix_sd", (bf - af) / sd),
        ("r_fix_sd", (bf - raf) / sd),
        ("fix", bf - af),
        ("r_fix", bf - raf),
        ("n_removed", len(b) - n_t),
        ("n_before", len(b)),
        ("sd", sd),
        ("panel", bf),
    ):
        v[RFI[f]] = val
    return v, np.zeros(1)


def one(s, x, e, g, td, co, ins, cand: set, zs, us, acc: dict, desc: dict) -> None:
    """One split and direction of one application: every variant, added to acc; desc collects, per variant,
    the share of the three closest reviewers on the panel and the mean fit rank of the panel."""
    ones = np.ones(len(s), bool)
    scale = s.std(ddof=1)
    ei = np.flatnonzero(e)
    t = {}
    if len(ei):
        t = pe.choose(s, e, g, K, cand=cand)
        t = {n: t[n] for n in KEEP if n in t}
    rank = np.empty(len(s))
    rank[ei[np.argsort(-s[ei], kind="stable")]] = np.arange(1, len(ei) + 1)
    for name, sv in zip(NOISY, SV, strict=True):
        key = s if sv == 0 else s + sv * scale * zs
        if len(ei):
            tt = dict(t)
            seen = choose_seen(key, s, e, g, cand)
            if seen is not None:
                tt["maxc_seen"] = seen
            acc[name].add_targets(pe.evaluate(key, x, e, g, ones, K, tt, g[e], np.unique(g[e]), MIN_EL))
            if len(ei) >= MIN_EL:
                p = ei[np.argsort(-key[ei], kind="stable")[:K]]
                desc[name].append(((rank[p] <= K).mean(), rank[p].mean()))
        acc[name].add_recusal("A", pe.recusal(key, x, td, co, ones, K))
        acc[name].add_recusal("B", pe.recusal(key, x, td, ins, ones, K))
    res, p = evaluate5(s, x, us, e, g, t, cand)
    acc["top5"].add_targets(res)
    if p is not None:
        desc["top5"].append(((rank[p] <= K).mean(), rank[p].mean()))
    acc["top5"].add_recusal("A", recusal5(s, x, us, td, co))
    acc["top5"].add_recusal("B", recusal5(s, x, us, td, ins))


def app(arg: tuple) -> list:
    i, pnum = arg
    rows = pn.groups[pnum]
    m = rows[pn.kind[rows] == "meet"]
    Sm = np.asarray(pn.S[m])
    el, cid, tmp = pn.el_[m], pn.cid_[m], pn.tmp_[m]
    me = pn.self_[m]
    co = pn.collab_[m] & ~me
    team = pn.copi_[m] & el
    today = el & ~team
    inst = ~me & ~co & (~el | team)
    gmap, grp = {}, np.zeros(len(m), dtype=int)
    for q, c in enumerate(cid):
        grp[q] = gmap.setdefault(c, len(gmap) + 1) if c else -(q + 2)
    cand = {gmap[c] for c in pn.CAND.get(pnum, set()) if c in gmap}
    rng = np.random.default_rng((42, i))
    z, u = rng.standard_normal(len(m)), rng.random(len(m))
    acc = {v: pe.Acc() for v in VARIANTS}
    desc = {v: [] for v in VARIANTS}
    for j in range(pn.K):
        for a, b in ((pn.IA, pn.IB), (pn.IB, pn.IA)):
            sel, mea = Sm[:, a, j], Sm[:, b, j]
            st = np.isfinite(sel) & np.isfinite(mea) & ~tmp
            if st.sum() < 5:
                continue
            one(sel[st], mea[st], el[st], grp[st], today[st], co[st], inst[st], cand, z[st], u[st], acc, desc)
    out = []
    for v, ac in acc.items():
        r, _ = ac.rows({"project_num": pnum, "variant": v})
        d = np.mean(desc[v], axis=0) if desc[v] else (np.nan, np.nan)
        out += [x | {"closest_on_panel": d[0], "panel_rank": d[1]} for x in r]
    return out


def chunk(args: list) -> list:
    out = []
    for a in args:
        out += app(a)
    return out


def draws(g: pd.DataFrame, cols: list[str], rng: np.random.Generator) -> np.ndarray:
    """As panelfit_edge.draws."""
    s = g.groupby("cluster")[cols].sum().to_numpy()
    ix = rng.integers(0, len(s), size=(DRAWS, len(s)))
    return s[ix].sum(1)


def share(g: pd.DataFrame, num: str, den: str, rng: np.random.Generator) -> tuple:
    """As panelfit_edge.share, with the mean loss (column num + "_s") and the mean fit advantage in roster
    SD."""
    d = draws(g, [num, den], rng)
    lo, hi = np.percentile(100 * d[:, 0] / d[:, 1], [2.5, 97.5])
    return 100 * g[num].sum() / g[den].sum(), lo, hi, g[num + "_s"].mean(), (g[den] / g["sd"]).mean()


def table(A: pd.DataFrame, cluster: pd.Series) -> pd.DataFrame:
    """Shares by variant and route, as panelfit_edge.main for one funder and k."""
    rows = []
    for variant in VARIANTS:
        rng = np.random.default_rng(42)
        x = A[A["variant"] == variant].copy()
        x["cluster"] = x["project_num"].map(cluster)
        assert x["cluster"].notna().all(), variant
        full = x[x["route"] == "max"].set_index("project_num")
        rm = full["roster_mean"]
        start = (
            ((full["panel"] - rm) / full["sd"]).mean(),
            full["closest_on_panel"].mean(),
            full["panel_rank"].mean(),
        )
        cm = x[x["route"] == "cmean"].set_index("project_num")
        late = []
        for route in ("max", "maxc", "maxc_seen"):
            z = x[x["route"] == route].dropna(subset=["fix", "panel", "roster_mean"]).copy()
            z["loss"], z["loss_s"], z["adv"] = z["fix"], z["fix_sd"], z["panel"] - z["roster_mean"]
            z = z.set_index("project_num")
            if route == "maxc_seen":  # after the routes of panelfit_edge, so that their stream is its stream
                late.append((route, z))
                continue
            rows.append((variant, route, len(z), *share(z, "loss", "adv", rng), *start))
            if route == "max":
                z["rloss"], z["rloss_s"] = z["rg_fix"], z["rg_fix_sd"]
            else:
                z["rloss"], z["rloss_s"] = cm["fix"].reindex(z.index), cm["fix_sd"].reindex(z.index)
                assert z["rloss"].notna().all()
            rows.append((variant, route + "_random", len(z), *share(z, "rloss", "adv", rng), *start))
        for route in ("A", "B"):
            z = x[(x["route"] == route) & (x["n_removed"] > 0)].dropna(subset=["fix", "panel"])
            z = z.set_index("project_num")
            z = z.assign(rm=rm.reindex(z.index)).dropna(subset=["rm"])
            z["loss"], z["rloss"], z["adv"] = z["fix"], z["r_fix"], z["panel"] - z["rm"]
            z["loss_s"], z["rloss_s"] = z["fix_sd"], z["r_fix_sd"]
            rows.append((variant, route, len(z), *share(z, "loss", "adv", rng), *start))
            rows.append((variant, route + "_random", len(z), *share(z, "rloss", "adv", rng), *start))
        for route, z in late:
            rows.append((variant, route, len(z), *share(z, "loss", "adv", rng), *start))
    cols = ["variant", "route", "n", "pct", "lo", "hi", "loss_sd", "adv_sd"]
    cols += ["start_adv_sd", "start_closest_on_panel", "start_panel_rank"]
    return pd.DataFrame(rows, columns=cols)


def check_rows(A: pd.DataFrame, ref: pd.DataFrame, pns: list) -> tuple:
    """s0 against the rows of panelfit_nih.py (main, k = 3) for the applications in pns: the number of rows
    on each side, the number matched and the largest absolute difference."""
    new = A[(A["variant"] == "s0") & A["route"].isin(("max", "maxc", "cmean", "A", "B"))]
    new = new.set_index(["project_num", "route"])
    old = ref[ref["project_num"].isin(pns)].set_index(["project_num", "route"])
    both = new.index.intersection(old.index)
    worst = 0.0
    for c in COLS[1:]:
        a, b = new.loc[both, c].to_numpy(float), old.loc[both, c].to_numpy(float)
        assert (np.isnan(a) == np.isnan(b)).all(), c
        if (~np.isnan(a)).any():
            worst = max(worst, float(np.nanmax(np.abs(a - b))))
    return len(new), len(old), len(both), worst


if __name__ == "__main__":
    import pyarrow.parquet as pq

    DEST.mkdir(parents=True, exist_ok=True)
    assert not (DEST / "noisy_table.csv").exists(), "output exists"
    args = list(enumerate(pn.groups))
    if os.environ.get("COI_DRY"):
        args = args[: int(os.environ["COI_DRY"])]
    step = 100
    parts = [args[i : i + step] for i in range(0, len(args), step)]
    ref = pq.read_table(
        WORK_OUT / ("panel_fit_routes" + ("_" + UNIT if UNIT else "")) / "nih_by_application.parquet",
        columns=["project_num", "variant", "k", *COLS],
        filters=[("variant", "==", "main"), ("k", "==", "3")],
    ).to_pandas()
    ref = ref[ref["route"].isin(("max", "maxc", "cmean", "A", "B"))]
    log, rows = [], []
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        for r in pool.imap_unordered(chunk, parts[:5]):
            rows += r
        first = [a[1] for p in parts[:5] for a in p]
        c = check_rows(pd.DataFrame(rows), ref, first)
        print("s0 against panelfit_nih, first applications:", c, flush=True)
        assert c[0] == c[1] == c[2] and c[3] < 1e-9, "s0 does not reproduce panelfit_nih.py"
        for r in pool.imap_unordered(chunk, parts[5:]):
            rows += r
    A = pd.DataFrame(rows)
    A.to_parquet(DEST / "noisy_by_application.parquet", index=False)
    c = check_rows(A, ref, [a[1] for a in args])
    log.append(
        f"s0 against panelfit_nih.py (main, k = 3; routes max, maxc, cmean, A, B; {', '.join(COLS[1:])}): "
        f"rows {c[0]} new, {c[1]} old, {c[2]} matched, largest absolute difference {c[3]:.2e}"
    )
    sec = pd.read_parquet(
        WORK_OUT / "strategic_B/loophole_by_application.parquet", columns=["project_num", "code"]
    )
    T = table(A, sec.set_index("project_num")["code"])
    T.to_csv(DEST / "noisy_table.csv", index=False)
    if os.environ.get("EDGE_REF"):
        E = pd.read_csv(os.environ["EDGE_REF"], dtype={"k": str})
        E = E[(E["funder"] == "NIH") & (E["variant"] == "main") & (E["k"] == "3")].set_index("route")
        for _, r in T[T["variant"] == "s0"].iterrows():
            if r["route"] not in E.index:
                continue
            o = E.loc[r["route"]]
            log.append(
                f"s0 against edge_table.csv, {r['route']}: n {r['n']} and {int(o['n'])}, share "
                f"{r['pct']:.6f} and {o['pct']:.6f} (difference {r['pct'] - o['pct']:.1e}), interval "
                f"{r['lo']:.2f} to {r['hi']:.2f} and {o['lo']:.2f} to {o['hi']:.2f}"
            )
    for _, r in T.iterrows():
        log.append(
            f"{r['variant']} | {r['route']} | n {r['n']} | share of the fit advantage lost {r['pct']:.1f}% "
            f"({r['lo']:.1f} to {r['hi']:.1f}) | mean loss {r['loss_sd']:.3f} roster SD, mean fit advantage "
            f"{r['adv_sd']:.3f} roster SD | starting panel: fit advantage {r['start_adv_sd']:.3f} roster SD, "
            f"{100 * r['start_closest_on_panel']:.1f}% of the three closest on it, mean fit rank "
            f"{r['start_panel_rank']:.2f}"
        )
    (DEST / "summary.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
