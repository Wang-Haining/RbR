"""Fit score and shared papers of every MRC board member with every funded application of the board.

    uv run python -I src/uk_unified/mrc_pairs.py

Runs the stage `use` of bbsrc_pairs.py for MRC: the working folder is work_mrc/fit, the rounds are those of
in/rosters.csv and in/rounds.csv, and a round's deadline is its closing date in in/rounds.csv. Members, matches,
works and embeddings are those of mrc_fit.py (work_mrc/fit/out); nothing is matched or embedded here. Writes
work/uk_unified/in/mrc, with a copy of the inputs beside the pair table.
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paths import ROOT, WORK  # noqa: E402

G = ROOT / "work_mrc" / "fit"
U = WORK / "uk_unified" / "in" / "mrc"
src = (HERE / "bbsrc_pairs.py").read_text()
SUBS = {
    "G = WORK_BBSRC\n": f'G = Path("{G}")\n',
    'U = WORK / "uk_unified" / "in" / "bbsrc"': f'U = Path("{U}")',
    "STAGE = sys.argv[1]": 'STAGE = "use"',
    'APP_ROUNDS = [f"{y}RM{k}" for y in range(2018, 2023) for k in (1, 2, 3)][:13]': (
        "APP_ROUNDS = ROUNDS_MRC"
    ),
    'ROSTER_ROUNDS = [f"{y}RM{k}" for y in range(2017, 2025) for k in (1, 2, 3)][:22]': (
        "ROSTER_ROUNDS = ROUNDS_MRC"
    ),
    '    return np.datetime64(bd.due(rd), "D")': '    return np.datetime64(DUE_MRC[rd], "D")',
    'ros["year"] = ros["round"].str[:4].astype(int)': 'ros["year"] = 0',
}
for old, new in SUBS.items():
    assert src.count(old) == 1, old
    src = src.replace(old, new)
due = pd.read_csv(G / "in" / "rounds.csv", dtype=str).set_index("round")["closing"].to_dict()
rounds = set(pd.read_csv(G / "in" / "rosters.csv", dtype=str)["round"]) | set(due)
for f in (
    G / "in" / "core.csv",
    U / "match_new.csv",
    U / "alias.csv",
    U / "works_new.parquet",
    U / "emb_works_new.parquet",
):
    assert not f.exists(), f
exec(  # noqa: S102
    compile(src, "bbsrc_pairs.py", "exec"),
    {
        "__name__": "__main__",
        "__file__": str(HERE / "bbsrc_pairs.py"),
        "ROUNDS_MRC": sorted(rounds),
        "DUE_MRC": due,
        "sys": sys,
    },
)
for f in ("apps.parquet", "rounds.csv", "rosters.csv"):
    shutil.copy2(G / "in" / f, U / f)
