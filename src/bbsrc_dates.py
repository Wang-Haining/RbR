"""BBSRC responsive-mode application deadlines, and where the outputs that depend on them are written.

Every BBSRC window (papers behind a fit score, recent co-authorship, the last membership page before the
deadline) ends at the round's published application deadline.

The outputs that depend on the date go to work_bbsrc/out_pub and work/out/panel_fit_routes_pub. work_bbsrc/out
keeps the tables that do not depend on it (people, match, works, embeddings).
"""

from paths import OUT as _WORK_OUT
from paths import WORK_BBSRC

# published application deadlines (BBSRC and UKRI "responsive mode application deadlines" pages)
PUBLISHED = {
    "2018RM1": "2018-01-17",
    "2018RM2": "2018-04-24",
    "2018RM3": "2018-09-25",
    "2019RM1": "2019-01-16",
    "2019RM2": "2019-04-30",
    "2019RM3": "2019-10-02",
    "2020RM1": "2020-01-15",
    "2020RM2": "2020-04-29",
    "2020RM3": "2020-09-30",
    "2021RM1": "2021-01-13",
    "2021RM2": "2021-04-28",
    "2021RM3": "2021-09-29",
    "2022RM1": "2022-01-12",
}
OUT = WORK_BBSRC / "out_pub"
ROUTES = _WORK_OUT / "panel_fit_routes_pub"


def due(rd: str) -> str:
    """Cutoff date of a round such as 2019RM2, as YYYY-MM-DD."""
    return PUBLISHED[rd]


def due_compact(rd: str) -> str:
    """The same date as YYYYMMDD, the form of the capture dates in core.csv and pool.csv."""
    return due(rd).replace("-", "")
