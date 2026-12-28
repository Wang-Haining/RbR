"""The member tables of the tests under one set of co-PI institution labels, for the applications with an outside co-PI under that set.

    COPI=B uv run python -I src/use_exante/members_by_label.py        # the labels of the main analysis (gate of labels.py)
    COPI=A uv run python -I src/use_exante/members_by_label.py        # award records and high-confidence labels only

Runs build/use_members.py with two changes: only applications with a co-PI at another institution are visited, and the tables go to
work/out/use_exante/members_{COPI}/ (person keys). Reads the embeddings; minutes on 16 processes, 180 GB."""

import os
import sys
from pathlib import Path

os.environ.update(UNIT="school", USE_PAST="1", USE_ALL="1")
SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC), str(SRC / "build")]
WORK = Path(os.environ.get("COI_WORK", SRC.parent / "work"))
__file__ = str(SRC / "build" / "use_members.py")
t = Path(__file__).read_text()


def swap(a: str, b: str) -> None:
    global t
    assert t.count(a) == 1, a
    t = t.replace(a, b)


swap(
    'OUTM = WORK_OUT / ("use_members" + (f"_lag{LAG}" if LAG else "") + ("_dry" if DRY else ""))',
    f'OUTM = WORK_OUT / "use_exante" / "members_{os.environ["COPI"]}"',
)
swap(
    'in_test = set(Bapps["project_num"])\n',
    'in_test = set(Bapps["project_num"])\nAapps = Aapps[Aapps["ext"].map(len) > 0]\n',
)
exec(compile(t, "use_members.py", "exec"))
