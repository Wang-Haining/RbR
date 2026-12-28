"""Fit score of every SNSF division member for every funded project-funding application of the division.

    uv run python -I src/snsf_fit.py match | works | embed | use | valid

Runs the stages of fit_pipeline.py with the substitutions of mrc_fit.py (working folder work_snsf/fit, rounds of
in/rosters.csv and in/apps.parquet, a round's deadline is its closing date in in/rounds.csv, only papers with a
member among the authors are embedded) and one more: a member's ORCID on SNSF's record is used to find the
OpenAlex author, as for the applicants. Inputs from snsf_apps.py; OPENALEX names the snapshot. Writes
work_snsf/fit/out.

valid   The same scores for the applications whose applicants include a member of the division, with the
        papers the member shares with the applicants kept (use leaves them out, so a member's own
        application gets no score from the member's own papers). Writes out/valid_pairs.parquet: does the
        text place a member first on the member's own application?
"""

import json
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from paths import ROOT  # noqa: E402

G = ROOT / "work_snsf" / "fit"
VALID = sys.argv[1] == "valid"
src = (SRC / "fit_pipeline.py").read_text()
SUBS = {
    'G = Path("working folder")': f'G = Path("{G}")',
    "STAGE = sys.argv[1]": "STAGE = STAGE_SNSF",
    "ROUNDS: list = []": "ROUNDS = ROUNDS_SNSF",
    "DUE: dict = {}": "DUE = DUE_SNSF",
    '"publication_year", "title", "abstract_inverted_index"]': (
        '"publication_year", "title", "abstract_inverted_index", "author_ids"]'
    ),
    '    write(\n        G / "out" / "emb_works.parquet",\n': (
        '    w = w[w["author_ids"].map(lambda v: any(x in MEMBER_IDS for x in v))]\n'
        '    write(\n        G / "out" / "emb_works.parquet",\n'
    ),
    'R["orcid"] = ""': 'R["orcid"] = R["person"].map(ROS_ORCID).fillna("")',
    'apps = apps[apps["round"].isin(ROUNDS)].reset_index(drop=True)': (
        'apps = apps[apps["round"].isin(ROUNDS) & apps["app"].isin(KEEP)].reset_index(drop=True)'
    ),
    "shared = np.unique(np.concatenate(shared)) if shared else empty": (
        "shared = empty if VALID else np.unique(np.concatenate(shared)) if shared else empty"
    ),
    'Up.to_parquet(G / "out" / "use_pairs_all.parquet", index=False)': (
        'Up.to_parquet(G / "out" / PAIRS_NAME, index=False)'
    ),
}
for old, new in SUBS.items():
    assert src.count(old) == 1, old
    src = src.replace(old, new)
due = pd.read_csv(G / "in" / "rounds.csv", dtype=str).set_index("round")["closing"].to_dict()
ros = pd.read_csv(G / "in" / "rosters.csv", dtype=str).fillna("")
key = pd.read_csv(G / "in" / "roster_key.csv", dtype=str).fillna("")
apps = pd.read_parquet(G / "in" / "apps.parquet", columns=["app", "people"])
sitting = {"S" + w for w in key["who"]}  # a member with a person record carries the person number as who
own = {
    a for a, s in zip(apps["app"], apps["people"], strict=True) if {q["id"] for q in json.loads(s)} & sitting
}
for d in ("out", "tmp"):
    (G / d).mkdir(exist_ok=True)
members = set()
if (G / "out" / "match.csv").exists():
    mt = pd.read_csv(G / "out" / "match.csv", dtype=str)
    members = set(mt.loc[mt["person"].str.startswith("R|"), "author_id"])
exec(  # noqa: S102
    compile(src, "fit_pipeline.py", "exec"),
    {
        "__name__": "__main__",
        "sys": sys,
        "STAGE_SNSF": "use" if VALID else sys.argv[1],
        "ROUNDS_SNSF": sorted(set(ros["round"]) | set(due)),
        "DUE_SNSF": due,
        "MEMBER_IDS": members,
        "ROS_ORCID": dict(zip(key["person"], key["orcid"], strict=True)),
        "KEEP": own if VALID else set(apps["app"]),
        "VALID": VALID,
        "PAIRS_NAME": "valid_pairs.parquet" if VALID else "use_pairs_all.parquet",
    },
)
