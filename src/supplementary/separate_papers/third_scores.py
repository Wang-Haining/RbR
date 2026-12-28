"""A third set of papers for every reviewer: five that neither seat the panel nor measure the loss (NIH).

    COI_SRC=<copy of src/> COI_WORK=<work folder> COPI=B SUPP_OUT=<new folder> uv run python -I src/supplementary/separate_papers/third_scores.py

build/split_scores.py puts every paper at random in half A or half B, 20 times (seed 42), and scores a reviewer
for an application on five papers of each half: the five of half A with the smallest random numbers and the five
of half B with the largest. At the meeting one of the two sets seats the panel and the other measures the loss.
Here the reviewer gets a third score from five other papers, drawn at random (the next array of the same
generator) from the papers left once those ten are taken out. For the rosters before the due date the papers are
those published before that date, and the ten taken out are the ten the same reviewer has at the meeting in that
split; for a reviewer who is not at the meeting they are the reviewer's own ten at the due date. A reviewer needs
15 papers in the window of the date. Papers are told apart by OpenAlex work number, as in the main analysis; how often
two numbers carry one title (a preprint and its journal version) is counted in every 25th application.

Runs the set-up of build/split_scores.py unchanged and stops unless its index is rebuilt exactly and its half scores
to rounding, application by application. Two papers of a reviewer can hold the same random number, and processors with
and without AVX-512 sort such a pair in different orders; a split in which such a pair decides the five papers may
differ and is printed. Nothing is written to the folder of the stored scores. Writes SUPP_OUT/third.npy (pairs of the
stored index x 20 splits, float32) and third_summary.txt.
"""

import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(os.environ["COI_SRC"])
DEST = Path(os.environ["SUPP_OUT"])
DEST.mkdir(parents=True, exist_ok=True)
MARK = "idx, arr = [], []\n"
f = SRC / "build" / "split_scores.py"
text = f.read_text()
assert text.count(MARK) == 1
ns = {"__file__": str(f), "__name__": "setup"}
exec(compile(text.split(MARK)[0], str(f), "exec"), ns)  # noqa: S102
from split_eval import halves, top3_rows  # noqa: E402

P, ai, Aemb, row_of, Zg, V, K, Q, W, have = (
    ns[k] for k in ("P", "ai", "Aemb", "row_of", "Zg", "V", "K", "Q", "W", "have")
)
by_person, by_aid, wdate, wprof, empty, say = (
    ns[k] for k in ("by_person", "by_aid", "wdate", "wprof", "empty", "say")
)
t = ns["w"]["title"].fillna("").str.lower().str.replace(r"[^a-z0-9]+", "", regex=True)
TITLE = np.where(
    t.str.len() >= 15, pd.factorize(t)[0], -1 - np.arange(len(t))
)  # one number per title; short or missing titles match nothing
del t
assert DEST.resolve() != ns["OUTS"].resolve()
IX = pd.read_parquet(ns["OUTS"] / "index.parquet", columns=["project_num", "person", "kind", "n_papers"])
S = np.load(ns["OUTS"] / "scores.npy", mmap_mode="r")
PN, PER, KIND, NP = (IX[c].to_numpy() for c in IX.columns)
rng = np.random.default_rng(42)
assert (rng.random(V.shape, dtype=np.float32) == V).all()
V2 = rng.random(V.shape, dtype=np.float32)
C = np.full((len(IX), K), np.nan, dtype=np.float32)
YEARS = np.timedelta64(5 * 365 + 1, "D")
ROUNDING = 1e-5  # the stored scores were made with 8 threads, which add up a long product in another order
FIRST = np.flatnonzero(np.r_[True, PN[1:] != PN[:-1]])
SPAN = dict(
    zip(PN[FIRST].tolist(), zip(FIRST.tolist(), [*FIRST[1:].tolist(), len(PN)], strict=True), strict=True)
)
assert len(SPAN) == len(FIRST), "the rows of an application are not together in the index"
WHERE = P.groupby("project_num", sort=False).indices
APPS = list(WHERE)
PERSON, MDATE = P["person"].to_numpy(), P["mdate"].to_numpy()
CPUS = min(24, int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))


def papers(person: str, lo, hi, shared_app: np.ndarray, av: np.ndarray) -> tuple:
    """The papers build/split_scores.py scores the reviewer on, and their similarities."""
    v = by_person.get(person, empty)
    v = v[(wdate[v] >= lo) & (wdate[v] < hi)] if len(v) else empty
    prof = v[wprof[v] & ~np.isin(v, shared_app)] if len(v) else empty
    prof = prof[have[prof]]
    return prof, (W[prof].astype(np.float32) @ av if len(prof) >= 3 else np.zeros(0, np.float32))


def row(i: int, pn: str, person: str, knd: str, prof: np.ndarray, s: np.ndarray) -> tuple:
    """Checks row i against the stored index and half scores; returns the ten papers used in each split and the largest gap."""
    assert (PN[i], PER[i], KIND[i], NP[i]) == (pn, person, knd, len(prof)), (i, "the index differs")
    p = len(prof)
    h = halves(s, V[:, prof], Q) if p >= 3 else np.full((4, K), np.nan, dtype=np.float32)
    assert (np.isnan(h) == np.isnan(S[i])).all(), (i, "a half score is missing in one only")
    off = np.abs(np.nan_to_num(h - S[i])).max(0)
    if (off >= ROUNDING).any():  # two papers with one random number: the sort decides which is among the five
        v = np.sort(V[:, prof], axis=1)
        tied = (v[:, Q - 1] == v[:, Q]) | (v[:, p - Q - 1] == v[:, p - Q])
        assert tied[off >= ROUNDING].all(), (i, "the half scores differ", off.max())
        print(
            f"row {i}, splits decided by a tie of random numbers: {int((off >= ROUNDING).sum())}", flush=True
        )
    gap = float(off[off < ROUNDING].max(initial=0))
    ten, five = np.zeros((K, p), bool), None
    ok = np.isfinite(h[2])
    if ok.any():
        o = np.argsort(V[:, prof], axis=1)
        np.put_along_axis(ten, o[:, :Q], True, axis=1)
        np.put_along_axis(ten, o[:, p - Q :], True, axis=1)
        ten[~ok] = False
        five = prof[o[:, :Q]], prof[o[:, p - Q :]]
    return ten, ok, five, gap


def third(s: np.ndarray, v2: np.ndarray, ten: np.ndarray) -> tuple:
    """Mean of the three highest similarities among five papers drawn at random outside `ten`, for every split."""
    free = ~ten
    assert (free.sum(1) >= Q).all()
    pick = np.argpartition(np.where(free, v2, np.inf), Q - 1, axis=1)[:, :Q]
    assert np.take_along_axis(free, pick, axis=1).all()
    return top3_rows(s[pick]), pick


def one(k: int) -> tuple:
    """The third scores of one application's rows, and the counts of the two overlap checks."""
    pn = APPS[k]
    at_rows, (first, last) = WHERE[pn], SPAN[pn]
    got = np.full((last - first, K), np.nan, dtype=np.float32)
    same_five, pairs_five, shared_ten, n_checked, gaps = 0, 0, 0, 0, []
    twin = np.zeros(
        (3, 2), dtype=np.int64
    )  # papers with a title of the other set, and papers: third set at the meeting, before it, half A against half B
    ap = ai.loc[pn]
    md, due = np.datetime64(MDATE[at_rows[0]], "D"), np.datetime64(ap["due"], "D")
    shared_app = np.unique(np.concatenate([by_aid.get(x, empty) for x in ap["pi_oa"]] + [empty]))
    av = Aemb[row_of[pn]].astype(np.float32)
    at, i = {}, first
    for person in PERSON[at_rows]:
        prof, s = papers(person, md - YEARS, md, shared_app, av)
        ten, ok, five, gap = row(i, pn, person, "meet", prof, s)
        gaps.append(gap)
        if len(prof) >= 3 * Q:
            got[i - first], pick = third(s, V2[:, prof], ten)
            for j in np.flatnonzero(ok) if k % 25 == 0 else ():
                twin[0] += np.isin(TITLE[prof[pick[j]]], TITLE[prof[ten[j]]]).sum(), Q
                twin[2] += np.isin(TITLE[five[0][j]], TITLE[five[1][j]]).sum(), Q
        at[person] = prof, ten, ok, five
        i += 1
    for person in Zg[pn]["person"] if pn in Zg else ():
        prof, s = papers(person, due - YEARS, due, shared_app, av)
        ten, ok, five, gap = row(i, pn, person, "due", prof, s)
        gaps.append(gap)
        if len(prof) >= 3 * Q:
            out = ten
            if person in at and at[person][2].any():
                m_prof, m_ten, m_ok, m_five = at[person]
                _, im, id_ = np.intersect1d(m_prof, prof, return_indices=True)
                there = np.zeros((K, len(prof)), bool)
                there[:, id_] = m_ten[:, im]
                out = np.where(m_ok[:, None], there, ten)
                if five is not None:
                    both = ok & m_ok
                    for x, y in zip(five, m_five, strict=True):
                        same_five += int((x[both][:, :, None] == y[both][:, None, :]).any(2).sum())
                        pairs_five += int(both.sum())
            got[i - first], pick = third(s, V2[:, prof], out)
            if k % 25 == 0 and person in at:  # by sets, without the masks
                m_prof, _, m_ok, m_five = at[person]
                for j in np.flatnonzero(m_ok):
                    shared_ten += len(
                        set(prof[pick[j]].tolist())
                        & (set(m_five[0][j].tolist()) | set(m_five[1][j].tolist()))
                    )
                    n_checked += 1
                    twin[1] += (
                        np.isin(TITLE[prof[pick[j]]], TITLE[np.r_[m_five[0][j], m_five[1][j]]]).sum(),
                        Q,
                    )
        i += 1
    assert i == last, (pn, "rows of the index left over")
    return (
        first,
        last,
        got,
        np.array([same_five, pairs_five, shared_ten, n_checked, sum(g == 0 for g in gaps), *twin.ravel()]),
        max(gaps),
    )


filled, total, done, worst = 0, np.zeros(11, dtype=np.int64), 0, 0.0
with get_context("fork").Pool(CPUS) as pool:  # applications do not depend on each other
    for first, last, got, c, gap in pool.imap_unordered(one, range(len(APPS)), chunksize=50):
        C[first:last] = got
        filled, total, done, worst = filled + last - first, total + c, done + 1, max(worst, gap)
        if done % 10000 == 0:
            print(f"applications {done}", flush=True)
same_five, pairs_five, shared_ten, n_checked, identical, *twin = total.tolist()
assert filled == len(IX)
np.save(DEST / "third.npy", C)
use = np.isfinite(C) & np.isfinite(S[:, 2])
st = (KIND == "meet") & ~pd.read_parquet(ns["OUTS"] / "index.parquet", columns=["temp"])["temp"].to_numpy()
scored = NP >= 3
say(
    f"rows {len(IX)}: index rebuilt exactly; half scores bit for bit in {identical} rows, largest gap in the"
    f" others {worst:.1e} | third set, share of scored pairs and splits: standing at the meeting"
    f" {use[st & scored].mean():.3f}, temporary {use[(KIND == 'meet') & ~st & scored].mean():.3f}, due date"
    f" {use[(KIND == 'due') & scored].mean():.3f}"
)
say(
    f"papers of the due-date choice that are among the ten of the meeting: {shared_ten} in {n_checked}"
    " reviewers and splits checked by sets"
)
say(
    "one title under two work numbers, share of papers: third set against the ten at the meeting"
    f" {twin[0] / twin[1]:.4f}, third set before the due date against the ten at the meeting"
    f" {twin[2] / twin[3]:.4f}, half A against half B in the main analysis {twin[4] / twin[5]:.4f}"
)
say(
    "in the main analysis, of the five papers that choose before the due date,"
    f" {same_five / max(pairs_five, 1):.2f} also seat the panel at the meeting"
)
r = [np.corrcoef(S[st, h, 0][use[st, 0]], C[st, 0][use[st, 0]])[0, 1] for h in (2, 3)]
r2 = np.corrcoef(S[st, 2, 0][use[st, 0]], S[st, 3, 0][use[st, 0]])[0, 1]
say(
    f"correlation over standing pairs, first split: third with A {r[0]:.4f}, third with B {r[1]:.4f}, A with"
    f" B {r2:.4f}"
)
(DEST / "third_summary.txt").write_text("\n".join(ns["log"][-5:]) + "\n")
