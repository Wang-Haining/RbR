"""Fit scores from two disjoint halves of each reviewer's papers (NIH).

    COPI=B uv run python -I src/build/split_scores.py

Every paper is assigned at random to half A or half B, K times (SPLIT_K, 20; seed 42); a paper keeps its half
in every application and every window. For each pair of an application and a reviewer the fit score of
metrics_full.py (mean of the three highest similarities, papers of the five years before the date, papers
shared with a PI left out, at least three papers) is rebuilt on each half. Two versions: `all` uses every
paper of the half; `fix` uses Q papers (SPLIT_Q, 5) of the half drawn at random, so that a reviewer's paper
count cannot raise both halves together.

Pairs: `meet`, the reviewers on the meeting roster with papers up to the meeting; `due`, the reviewers who
held a standing seat in the year before the due date (exante_full_roster.py) with papers up to the due date.
Writes out/split{SFX}/index.parquet and scores.npy (pairs x [A_all, B_all, A_fix, B_fix] x K, float32).
"""

import os
import sys
from pathlib import Path

# ruff: noqa: F821  (the names below come from the exec-loaded set-up)
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import OUT as OUTP  # noqa: E402
from split_eval import halves  # noqa: E402

os.environ["USE_SYM"] = "0"
src = (Path(__file__).parent / "strategic_full.py").read_text()
exec(src.split("stand_cnt = ")[0])  # set-up only

K = int(os.environ.get("SPLIT_K", "20"))
Q = int(os.environ.get("SPLIT_Q", "5"))
OUTS = OUTP / ("split" + ci.SFX)
OUTS.mkdir(parents=True, exist_ok=True)
rev_ids = cc.load_people(a)
w, by_person, by_aid = cc.load_works(rev_ids, set().union(*a["pi_oa"].values))
W, have, Aemb = cc.load_embeddings("specter2", w, a)
row_of = pd.Series(np.arange(len(a)), index=a["project_num"].values)
ai = a.set_index("project_num")
wdate, wprof = w["date"].values, w["prof_ok"].values
empty = np.array([], dtype=int)
V = np.random.default_rng(42).random((K, len(w)), dtype=np.float32)
say(f"works {len(w)} loaded | K {K} | Q {Q}")


def score(person: str, lo, hi, shared_app: np.ndarray, av: np.ndarray):
    v = by_person.get(person, empty)
    v = v[(wdate[v] >= lo) & (wdate[v] < hi)] if len(v) else empty
    prof = v[wprof[v] & ~np.isin(v, shared_app)] if len(v) else empty
    prof = prof[have[prof]]
    if len(prof) < 3:
        return len(prof), np.nan, np.full((4, K), np.nan, dtype=np.float32)
    s = W[prof].astype(np.float32) @ av
    return len(prof), float(np.sort(s)[-3:].mean()), halves(s, V[:, prof], Q)


Z = pd.read_parquet(OUTP / ("exante_full" + ci.SFX) / "seats_at_due_date.parquet")
Zg = {pn: g for pn, g in Z.groupby("project_num", sort=False)}
idx, arr = [], []
for k, (pn, X) in enumerate(P.groupby("project_num", sort=False)):
    ap = ai.loc[pn]
    md, due = np.datetime64(X["mdate"].iloc[0], "D"), np.datetime64(ap["due"], "D")
    shared_app = np.unique(np.concatenate([by_aid.get(x, empty) for x in ap["pi_oa"]] + [empty]))
    av = Aemb[row_of[pn]].astype(np.float32)
    for person, el, cid, tmp, full in zip(
        X["person"], X["untied_A"], X["cid"], X["temp"], X["sim_specter2"], strict=True
    ):
        n, s, h = score(person, md - np.timedelta64(5 * 365 + 1, "D"), md, shared_app, av)
        idx.append((pn, person, "meet", bool(el), cid, bool(tmp), "", n, s, full))
        arr.append(h)
    if pn in Zg:
        C = Zg[pn]
        for person, el, cid, where, full in zip(
            C["person"], C["free"], C["cid"], C["where"], C["sim"], strict=True
        ):
            n, s, h = score(person, due - np.timedelta64(5 * 365 + 1, "D"), due, shared_app, av)
            idx.append((pn, person, "due", bool(el), cid, False, where, n, s, full))
            arr.append(h)
    if k % 5000 == 0:
        print(f"applications {k}", flush=True)
I = pd.DataFrame(  # noqa: E741
    idx,
    columns=["project_num", "person", "kind", "el", "cid", "temp", "where", "n_papers", "sim", "sim_main"],
)
I.to_parquet(OUTS / "index.parquet", index=False)
S = np.stack(arr)
np.save(OUTS / "scores.npy", S)
d = (I["sim"] - I["sim_main"]).abs()
say(
    f"pairs {len(I)} | meeting {int((I['kind'] == 'meet').sum())} | due date"
    f" {int((I['kind'] == 'due').sum())} | rebuilt full score against the stored one, largest difference"
    f" {d.max():.2e}, pairs scored in one only {int((I['sim'].notna() != I['sim_main'].notna()).sum())}"
)
st = I[(I["kind"] == "meet") & ~I["temp"] & I["sim"].notna()].index.to_numpy()
say(
    f"scored standing seats {len(st)} | papers per seat, median {I.loc[st, 'n_papers'].median():.0f} | both "
    f"halves scored, all papers {np.isfinite(S[st, 0]).mean():.3f} | {Q} papers a half "
    f"{np.isfinite(S[st, 2]).mean():.3f}"
)
(OUTS / "scores_summary.txt").write_text("\n".join(log) + "\n")
