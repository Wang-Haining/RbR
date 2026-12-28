"""Study sections and the review groups they belong to, from NIH's list of standing study sections.

    uv run python -I src/build/section_irg.py

Reads work/in/standing_sections.html, a saved copy of https://grants.nih.gov/StudySections/StandingStudySections, and
writes work/in/section_irg.csv: code (of the study section), division, irg (integrated review group).
"""

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN  # noqa: E402

page = (IN / "standing_sections.html").read_text(errors="ignore")
links = re.findall(r"/StudySections/([A-Z]+)/([A-Z]+)/([A-Za-z0-9-]+)", page)
D = pd.DataFrame(links, columns=["division", "irg", "code"])[["code", "division", "irg"]].drop_duplicates()
D = D.drop_duplicates("code").sort_values(["division", "irg", "code"])
D.to_csv(IN / "section_irg.csv", index=False)
print(f"{len(D)} study sections in {D['irg'].nunique()} review groups")
