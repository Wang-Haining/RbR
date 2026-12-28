"""Fit score of every MRC board member for every funded application of the board.

    uv run python -I src/mrc_fit.py match | works | embed | use

Runs the stages of fit_pipeline.py with these substitutions: the working folder is work_mrc/fit, the rounds are
those of in/rosters.csv and in/apps.parquet, a round's deadline is its closing date in in/rounds.csv (a roster
round, which carries only the year a member was listed, has none and is never looked up), and only papers with a
board member among the authors are embedded (the applicants' other papers are used through their author lists
alone, so the scores are the same). Inputs from mrc_apps.py; OPENALEX names the snapshot. Writes
work_mrc/fit/out.
"""

import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from paths import ROOT  # noqa: E402

G = ROOT / "work_mrc" / "fit"
src = (SRC / "fit_pipeline.py").read_text()
SUBS = {
    'G = Path("working folder")': f'G = Path("{G}")',
    "ROUNDS: list = []": "ROUNDS = ROUNDS_MRC",
    "DUE: dict = {}": "DUE = DUE_MRC",
    '"publication_year", "title", "abstract_inverted_index"]': (
        '"publication_year", "title", "abstract_inverted_index", "author_ids"]'
    ),
    '    write(\n        G / "out" / "emb_works.parquet",\n': (
        '    w = w[w["author_ids"].map(lambda v: any(x in MEMBER_IDS for x in v))]\n'
        '    write(\n        G / "out" / "emb_works.parquet",\n'
    ),
}
for old, new in SUBS.items():
    assert src.count(old) == 1, old
    src = src.replace(old, new)
due = pd.read_csv(G / "in" / "rounds.csv", dtype=str).set_index("round")["closing"].to_dict()
rounds = set(pd.read_csv(G / "in" / "rosters.csv", dtype=str)["round"]) | set(due)
for d in ("out", "tmp"):
    (G / d).mkdir(exist_ok=True)
members = set()
if (G / "out" / "match.csv").exists():
    mt = pd.read_csv(G / "out" / "match.csv", dtype=str)
    members = set(mt.loc[mt["person"].str.startswith("R|"), "author_id"])
exec(  # noqa: S102
    compile(src, "fit_pipeline.py", "exec"),
    {"__name__": "__main__", "ROUNDS_MRC": sorted(rounds), "DUE_MRC": due, "MEMBER_IDS": members, "sys": sys},
)
