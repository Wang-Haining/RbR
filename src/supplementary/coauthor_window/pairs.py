"""The member-application pairs of MRC and SNSF with a coauthorship window of five years.

    uv run python -I src/supplementary/coauthor_window/pairs.py mrc | snsf

Runs the stage `use` of the funder's fit scores (mrc_fit.py, snsf_fit.py) with two changes: a paper coauthored
with an applicant is a tie when it appeared in the five years before the closing date (three in the main
analysis), and the pairs go to work/out/supplementary/coauthor_window/<funder>_pairs.parquet. Checks that the
pairs are otherwise those of the main analysis. Needs the papers and embeddings that the stages works and
embed write.
"""

import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from paths import OUT  # noqa: E402

F = sys.argv[1]
assert F in ("mrc", "snsf")
DEST = OUT / "supplementary/coauthor_window" / f"{F}_pairs.parquet"
DEST.parent.mkdir(parents=True, exist_ok=True)
CALL = "exec(  # noqa: S102"
head, tail = (SRC / f"{F}_fit.py").read_text().split(CALL)
sys.argv = [sys.argv[0], "use"]
ns: dict = {"__name__": "wrapper", "__file__": str(SRC / f"{F}_fit.py")}
exec(compile(head, f"{F}_fit.py (set-up)", "exec"), ns)  # noqa: S102  G, src with the funder's substitutions

PAIRS = {"mrc": '"use_pairs_all.parquet"', "snsf": "PAIRS_NAME"}[F]
for old, new in {
    "(wdate[sh] >= lo3)": "(wdate[sh] >= lo5)",
    f'Up.to_parquet(G / "out" / {PAIRS}, index=False)': f'Up.to_parquet(Path("{DEST}"), index=False)',
}.items():
    assert ns["src"].count(old) == 1, old
    ns["src"] = ns["src"].replace(old, new)
exec(compile(CALL + tail, f"{F}_fit.py (run)", "exec"), ns)  # noqa: S102

three, five = pd.read_parquet(ns["G"] / "out" / "use_pairs_all.parquet"), pd.read_parquet(DEST)
assert five.drop(columns=["co", "sim"]).equals(three.drop(columns=["co", "sim"]))
assert (five["co"] | ~three["co"]).all()
print(
    f"{F}: pairs {len(five)} | largest difference in fit score {(five['sim'] - three['sim']).abs().max():.1e} | pairs "
    f"with a coauthored paper, three years {three['co'].sum()}, five years {five['co'].sum()} | applications with such a "
    f"pair, three years {three.loc[three['co'], 'app'].nunique()}, five years {five.loc[five['co'], 'app'].nunique()}"
)
