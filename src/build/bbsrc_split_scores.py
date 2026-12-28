"""Fit scores from two disjoint halves of each member's papers (BBSRC), as split_scores.py.

    uv run python -I src/build/bbsrc_split_scores.py

Pairs are those of the price stage of bbsrc_fit.py (the members of the meeting that assessed the application,
papers of the five years before the round's deadline, bbsrc_dates.py). Writes split_index.parquet and
split_scores.npy to work_bbsrc/out_pub.
"""

import os
import sys
from pathlib import Path

# ruff: noqa: F821  (the names below come from the exec-loaded set-up)
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from split_eval import halves  # noqa: E402

sys.argv = [sys.argv[0], "price"]
src = (Path(__file__).parent / "bbsrc_fit.py").read_text()
exec(src.split("    pairs, out = [], []")[0])  # set-up of the price stage only

K = int(os.environ.get("SPLIT_K", "20"))
Q = int(os.environ.get("SPLIT_Q", "5"))
V = np.random.default_rng(42).random((K, len(w)), dtype=np.float32)
idx, arr = [], []
for _, a in apps.iterrows():
    g = rost.get((a["round"], a["committee"]))
    if g is None or len(a["abstract"] or "") < 200:
        continue
    due = due_of(a["round"])
    lo5 = due - np.timedelta64(5 * 365 + 1, "D")
    shared = [rows_of(p) for p in app_people.get(a["app"], [])]
    shared = np.unique(np.concatenate(shared)) if shared else empty
    av = Aemb[a["app"]]
    for person in g["person"]:
        v = member_rows[person]
        v = v[(wdate[v] >= lo5) & (wdate[v] < due)] if len(v) else empty
        prof = v[prof_ok[v] & have[v] & ~np.isin(v, shared)] if len(v) else empty
        if len(prof) >= 3:
            s = W[prof] @ av
            sim, h = float(np.sort(s)[-3:].mean()), halves(s, V[:, prof], Q)
        else:
            sim, h = np.nan, np.full((4, K), np.nan, dtype=np.float32)
        idx.append((a["app"], person, len(prof), sim))
        arr.append(h)
I = pd.DataFrame(idx, columns=["app", "person", "n_papers", "sim"])  # noqa: E741
DEST.mkdir(parents=True, exist_ok=True)
I.to_parquet(DEST / "split_index.parquet", index=False)
S = np.stack(arr)
np.save(DEST / "split_scores.npy", S)
ok = I["sim"].notna().to_numpy()
print(
    f"pairs {len(I)} | scored {int(ok.sum())} | papers per scored member, median"
    f" {I.loc[ok, 'n_papers'].median():.0f} | both halves scored, all papers"
    f" {np.isfinite(S[ok, 0]).mean():.3f} | {Q} papers a half {np.isfinite(S[ok, 2]).mean():.3f}"
)
