"""Half scores at MRC and SNSF, for the fit loss (panelfit_funders.py).

    uv run python -I src/funders_split_scores.py mrc | snsf

Runs the stage `use` of the funder's fit scores (mrc_fit.py, snsf_fit.py) with three additions: for every member
and application it also keeps the scores from two disjoint halves of the member's papers (split_eval.halves, 20
splits, five papers a half, as build/bbsrc_split_scores.py), it writes to out_split/ and leaves out/ alone, and it
says whether the pairs equal the stored out/use_pairs_all.parquet. Writes out_split/split_index.parquet (the
pairs, row for row) and split_scores.npy (pairs x [A_all, B_all, A_fix, B_fix] x splits).
"""

import sys
from pathlib import Path

F = sys.argv[1]
assert F in ("mrc", "snsf")
WRAPPER = Path(__file__).resolve().parent / f"{F}_fit.py"
CALL = "exec(  # noqa: S102"
wrap = WRAPPER.read_text()
assert wrap.count(CALL) == 1
head, tail = wrap.split(CALL)
sys.argv = [sys.argv[0], "use"]
ns: dict = {"__name__": "wrapper", "__file__": str(WRAPPER)}
exec(compile(head, f"{F}_fit.py (set-up)", "exec"), ns)  # noqa: S102  G, src with the funder's substitutions

PAIRS = {"mrc": '"use_pairs_all.parquet"', "snsf": "PAIRS_NAME"}[F]
ADD = {
    '    allc = {c: g.drop_duplicates(["person", "okey"]) for c, g in ros.groupby("committee")}\n': (
        '    allc = {c: g.drop_duplicates(["person", "okey"]) for c, g in ros.groupby("committee")}\n'
        "    SPLIT, V = [], np.random.default_rng(42).random((20, len(w)), dtype=np.float32)\n"
    ),
    '            rec.append((a["app"], a["round"], a["committee"], person, nkey, okey, sim, co, nkey in names))\n': (
        '            rec.append((a["app"], a["round"], a["committee"], person, nkey, okey, sim, co, nkey in names))\n'
        "            SPLIT.append(HALVES(W[prof] @ av, V[:, prof], 5) if len(prof) >= 3 else NANH)\n"
    ),
    f'    Up.to_parquet(G / "out" / {PAIRS}, index=False)\n': (
        '    (G / "out_split").mkdir(exist_ok=True)\n'
        '    Up.to_parquet(G / "out_split" / "split_index.parquet", index=False)\n'
        '    np.save(G / "out_split" / "split_scores.npy", np.stack(SPLIT))\n'
        '    OLD = pd.read_parquet(G / "out" / "use_pairs_all.parquet")\n'
        '    print(f"pairs equal the stored out/use_pairs_all.parquet: {Up.equals(OLD)} | rows {len(Up)} and'
        ' {len(OLD)}")\n'
        '    SS = np.stack(SPLIT)[Up["sim"].notna().to_numpy()]\n'
        '    print(f"scored pairs {len(SS)} | both halves, all papers {np.isfinite(SS[:, 0]).mean():.3f} | five'
        ' papers a half {np.isfinite(SS[:, 2]).mean():.3f}")\n'
    ),
}
src = ns["src"]
for old, new in ADD.items():
    assert src.count(old) == 1, old
    src = src.replace(old, new)
ns["src"] = (
    "from split_eval import halves as HALVES\n"
    "import numpy as _n\n"
    "NANH = _n.full((4, 20), _n.nan, dtype=_n.float32)\n" + src
)
exec(compile(CALL + tail, f"{F}_fit.py (run)", "exec"), ns)  # noqa: S102
