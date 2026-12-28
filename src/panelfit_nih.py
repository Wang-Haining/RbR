"""Panel fit under the two routes of the rule at NIH, for panels of the 1, 3, 5 and 10 closest reviewers.

    UNIT=school COPI=B uv run python -I src/panelfit_nih.py

Routes as in panelfit_eval.py. A: standing reviewers recused as recent collaborators (a paper with at most
20 authors or a shared grant); B: standing reviewers recused only for sharing an institution with the
applicant team (applicant institution or a co-PI institution); C and D: one outside institution leaves with
all its standing reviewers. Variants: `main`; `temp` (temporary reviewers can sit on
the panel, the applicant aims at standing reviewers); `exante` (the institution is chosen on the fit scores
at the due date among reviewers who sat on the section in the year before and are standing at the meeting)
and `exante_year` (among all reviewers of that year); `exante_year_temp` (the aim of `exante_year`, the panel
of `temp`: temporary reviewers can sit on it and leave with their institution). An institution holds a
candidate as in build/collab_candidates.py. Eligible reviewers need to number at least k + 1; `legacy`
is the panel of three for every application with at least three of them. The main variant
also carries the two benchmarks of panelfit_eval.py (maxs, smean and the z_ routes).
With UNIT=school the institutional tie is counted by school (school_rule.py, out/school_rule/units.parquet):
a reviewer at an institution of the applicant team is recused only when the school rule ties them, the
reviewers who leave together are those of one unit, and a candidate is one of that unit; the eligibility at
the due date used by `exante_year` is that of build/exante_full_roster.py run with UNIT=school
(out/exante_full{SFX}_school/seats_at_due_date.parquet); outputs go to out/panel_fit_routes_school.
Reads out/split{SFX}/{index.parquet,scores.npy}, out/pairs_full.parquet,
in/grant_ties_full.parquet, in/app_inst{SFX}.parquet and out/collab{SFX}/candidates.parquet; writes
out/panel_fit_routes/nih_{by_application.parquet,curves.npz,summary.csv,summary.txt}."""

import os
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "build")]
from copi_inst import SFX  # noqa: E402

import panelfit_eval as pe  # noqa: E402
from paths import IN  # noqa: E402
from paths import OUT as WORK_OUT  # noqa: E402

warnings.filterwarnings("ignore")
SRC = WORK_OUT / f"split{SFX}"
UNIT = os.environ.get("UNIT", "")
DEST = WORK_OUT / ("panel_fit_routes" + ("_" + UNIT if UNIT else ""))
IX = pd.read_parquet(SRC / "index.parquet")
S = np.load(SRC / "scores.npy", mmap_mode="r")
K = S.shape[2]
IA, IB = 2, 3  # five papers a half
VARIANTS = ("main", "temp", "exante", "exante_year", "exante_year_temp")

# why a standing reviewer is recused today
F = pd.read_parquet(
    WORK_OUT / "pairs_full.parquet",
    columns=["project_num", "person", "c_co", "co_min_auth", "pi_is_reviewer"],
).merge(
    pd.read_parquet(IN / "grant_ties_full.parquet", columns=["project_num", "person", "c_grant"]),
    on=["project_num", "person"],
    how="left",
)
F["collab"] = (F["c_co"] & (F["co_min_auth"] <= 20)) | F["c_grant"].fillna(False).astype(bool)
F = F.groupby(["project_num", "person"], sort=False)[["collab", "pi_is_reviewer"]].any()
key = pd.MultiIndex.from_arrays([IX["project_num"], IX["person"]])
collab_ = F["collab"].reindex(key).fillna(False).to_numpy()
self_ = F["pi_is_reviewer"].reindex(key).fillna(False).to_numpy()
ai = pd.read_parquet(IN / f"app_inst{SFX}.parquet", columns=["project_num", "pi_cids"]).explode("pi_cids")
ai = ai.dropna()
copi_ = (IX["cid"] != "").to_numpy() & pd.MultiIndex.from_arrays([IX["project_num"], IX["cid"]]).isin(
    pd.MultiIndex.from_frame(ai[["project_num", "pi_cids"]])
)
cd = pd.read_parquet(WORK_OUT / f"collab{SFX}" / "candidates.parquet", columns=["project_num", "cid", "cand"])
cd = cd[(cd["cid"] != "") & (cd["cand"].map(len) > 0)]
CAND = cd.groupby("project_num")["cid"].agg(set).to_dict()

groups = {pn: v for pn, v in IX.groupby("project_num", sort=False).indices.items()}
kind = IX["kind"].to_numpy()
el_ = IX["el"].to_numpy()
cid_ = IX["cid"].to_numpy()
if UNIT == "school":
    U = pd.read_parquet(WORK_OUT / "school_rule" / "units.parquet")
    keys = ["project_num", "person", "kind"]
    U = U.drop_duplicates(keys).set_index(keys).reindex(pd.MultiIndex.from_frame(IX[keys]))
    assert U["uid"].notna().all()
    tie_ = U["tie"].to_numpy(dtype=bool)
    home = pd.read_parquet(IN / f"app_inst{SFX}.parquet", columns=["project_num", "cid"])
    home = IX["project_num"].map(home.set_index("project_num")["cid"]).fillna("")
    home_ = ((IX["cid"] != "") & (IX["cid"] == home)).to_numpy(dtype=bool)
    # a reviewer at the applicant institution whom the school rule does not tie is eligible
    el_ = el_ | ((kind == "meet") & home_ & ~tie_ & ~collab_.astype(bool) & ~self_.astype(bool))
    # at the due date, the same as build/exante_full_roster.py counts it under the school rule
    due_ = kind == "due"
    Z = pd.read_parquet(
        WORK_OUT / f"exante_full{SFX}_school" / "seats_at_due_date.parquet",
        columns=["project_num", "person", "free"],
    )
    assert not Z.duplicated(["project_num", "person"]).any()
    zf = Z.set_index(["project_num", "person"])["free"].reindex(
        pd.MultiIndex.from_frame(IX.loc[due_, ["project_num", "person"]])
    )
    assert zf.notna().all(), "a reviewer of the due-date roster is missing from the school run"
    zf = zf.to_numpy(dtype=bool)
    flip = zf & ~el_[due_]
    assert (zf >= el_[due_]).all() and (home_ & ~tie_)[due_][flip].all(), "the school rule only frees"
    FREED_DUE = int(flip.sum())
    el_ = el_.copy()
    el_[due_] = zf
    copi_ = copi_ & tie_
    cid_ = U["uid"].to_numpy()
    CAND = U[U["cand"].to_numpy(dtype=bool)].groupby(level="project_num")["uid"].agg(set).to_dict()
tmp_ = IX["temp"].to_numpy()
where_ = IX["where"].to_numpy()
per_ = IX["person"].to_numpy()


def remap(t: dict, to: np.ndarray) -> dict:
    return {n: (to[x[0]], x[1]) if isinstance(x, tuple) else int(to[x]) for n, x in t.items()}


def app(pn: str) -> tuple:
    rows = groups[pn]
    m = rows[kind[rows] == "meet"]
    d = rows[kind[rows] == "due"]
    Sm, Sd = np.asarray(S[m]), np.asarray(S[d])
    el, cid, tmp, per = el_[m], cid_[m], tmp_[m], per_[m]
    me = self_[m]
    co = collab_[m] & ~me
    team = copi_[m] & el
    today = el & ~team
    inst = ~me & ~co & (~el | team)
    gmap, grp = {}, np.zeros(len(m), dtype=int)
    for i, c in enumerate(cid):
        grp[i] = gmap.setdefault(c, len(gmap) + 1) if c else -(i + 2)
    pos = {p: i for i, p in enumerate(per)}
    cc = CAND.get(pn, set())
    cand = {gmap[c] for c in cc if c in gmap}
    pool = set(gmap.values())  # institutions joined to the award records: the ones that can hold a candidate
    # the roster at the due date: its own groups (to cost a removal) and their groups at the meeting
    d_el, d_cid, d_per, d_where = el_[d], cid_[d], per_[d], where_[d]
    loc, d_loc = {}, np.zeros(len(d), dtype=int)
    for i, (c, p) in enumerate(zip(d_cid, d_per, strict=True)):
        d_loc[i] = loc.setdefault(c or "|" + p, len(loc))
    to_meet = np.zeros(len(loc) + 1, dtype=int)
    for i, (c, p) in enumerate(zip(d_cid, d_per, strict=True)):
        to_meet[d_loc[i]] = gmap.get(c, 0) if c else (int(grp[pos[p]]) if p in pos else 0)
    d_cand = {int(d_loc[i]) for i, c in enumerate(d_cid) if c in cc}
    d_el_meet = np.array([bool(el[pos[p]]) if p in pos else False for p in d_per])
    out, curves = [], {}
    for k in (*pe.KS, "legacy"):
        kk, min_el = (3, 3) if k == "legacy" else (k, k + 1)
        acc = {v: pe.Acc() for v in VARIANTS}
        for j in range(K):
            for a, b in ((IA, IB), (IB, IA)):
                sel, mea = Sm[:, a, j], Sm[:, b, j]
                fin = np.isfinite(sel) & np.isfinite(mea)
                st = fin & ~tmp
                if st.sum() < 5:
                    continue
                s, x, e, g = sel[st], mea[st], el[st], grp[st]
                ones = np.ones(st.sum(), bool)
                if e.any():
                    bench = k != "legacy"
                    t = pe.choose(s, e, g, kk, cand=cand, scale=s.std(ddof=1), pool=pool if bench else None)
                    acc["main"].add_targets(
                        pe.evaluate(s, x, e, g, ones, kk, t, g[e], np.unique(g[e]), min_el)
                    )
                    if bench:
                        acc["main"].add_targets(pe.rank_only(s, x, e, g, ones, kk, cand, pool, min_el))
                aim = ~tmp[fin]
                sf, gf, ef = sel[fin], grp[fin], el[fin]
                if (ef & aim).any():
                    t = pe.choose(sf, ef, gf, kk, aim=aim, cand=cand, scale=sf[aim].std(ddof=1))
                    ga = gf[ef & aim]
                    acc["temp"].add_targets(
                        pe.evaluate(sf, mea[fin], ef, gf, aim, kk, t, ga, np.unique(ga), min_el)
                    )
                if k != "legacy":
                    acc["main"].add_recusal("A", pe.recusal(s, x, today[st], co[st], ones, kk))
                    acc["main"].add_recusal("B", pe.recusal(s, x, today[st], inst[st], ones, kk))
                if not len(d):
                    continue
                ds = Sd[:, a, j]
                for name, keep, elig in (
                    ("exante", np.isfinite(ds) & (d_where == "standing"), d_el_meet),
                    ("exante_year", np.isfinite(ds), d_el),
                ):
                    c = keep & elig
                    if keep.sum() < 5 or not c.any():
                        continue
                    t = remap(pe.choose(ds, c, d_loc, kk, cand=d_cand, scale=ds[keep].std(ddof=1)), to_meet)
                    rr = to_meet[d_loc[c]]
                    rg = to_meet[np.unique(d_loc[c])]
                    acc[name].add_targets(pe.evaluate(s, x, e, g, ones, kk, t, rr, rg, min_el))
                    if name == "exante_year":
                        acc["exante_year_temp"].add_targets(
                            pe.evaluate(sf, mea[fin], ef, gf, aim, kk, t, rr, rg, min_el)
                        )
        for v, ac in acc.items():
            r, c = ac.rows({"project_num": pn, "variant": v, "k": str(k), "has_candidate": bool(cand)})
            out += r
            pe.add_curves(curves, (v, str(k)), c)
    return out, curves


def chunk(pns: list) -> tuple:
    out, curves = [], {}
    for pn in pns:
        r, c = app(pn)
        out += r
        for key_, v in c.items():
            curves[key_] = curves[key_] + v if key_ in curves else v
    return out, curves


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    pns = list(groups)
    if os.environ.get("COI_DRY"):
        pns = pns[: int(os.environ["COI_DRY"])]
    step = 100
    parts = [pns[i : i + step] for i in range(0, len(pns), step)]
    rows, CS = [], {}
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        for r, c in pool.imap_unordered(chunk, parts):
            rows += r
            for key_, v in c.items():
                CS[key_] = CS[key_] + v if key_ in CS else v
    A = pd.DataFrame(rows)
    A.to_parquet(DEST / "nih_by_application.parquet", index=False)
    np.savez_compressed(DEST / "nih_curves.npz", **{"|".join(k): v for k, v in CS.items()})
    T = pe.summarise(A, CS, "NIH")
    T.to_csv(DEST / "nih_summary.csv", index=False)
    log = pe.lines(T)
    ms = (IX["kind"] == "meet").to_numpy() & ~tmp_ & IX["sim"].notna().to_numpy()
    cnt = [
        int((ms & x).sum()) for x in (el_ & ~copi_, collab_ & ~self_, ~self_ & ~collab_ & ~el_, el_ & copi_)
    ]
    if UNIT == "school":
        log.append(f"due-date reviewers freed by the school rule (exante_year): {FREED_DUE}")
    log.append(
        f"scored standing seats {int(ms.sum())}: no tie {cnt[0]}, recent collaborator {cnt[1]}, institution "
        f"only {cnt[2]} at the applicant institution and {cnt[3]} at a co-PI institution (these stay in the "
        f"pool of the single-institution removals), applicant {int((ms & self_).sum())}"
    )
    (DEST / "nih_summary.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
