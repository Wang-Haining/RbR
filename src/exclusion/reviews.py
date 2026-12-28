"""The public NIH review file of Erosheva et al. (2020), one row per application and reviewer.

The file holds reviews of R01 applications from Black and white PIs reviewed by NIH's Center for Scientific
Review in council years 2014 to 2016. Its rows are reviews, labeled by study group. The study's matched and
random subsets share reviews of white PIs' applications, and the file lists such a review once under "Matched
White" and once under "Random White", identical in every other column. Counting it twice would pair a review
with its own copy, so one row is kept.
"""

from pathlib import Path

import pandas as pd

KEY = ["APPLICATION_ID", "REVIEWER_ID"]


def nih_reviews(public):
    d = pd.read_csv(Path(public) / "erosheva_nih" / "NIH-public-data_Erosheva-et-al.csv")
    assert not d.drop(columns="GROUP_ID").drop_duplicates().duplicated(KEY).any(), "copies of a review differ"
    return d.drop_duplicates(KEY)


def scored(d, col="IMPACT_INIT"):
    """Reviews with a preliminary overall impact score, on applications that have two or more of them."""
    d = d.dropna(subset=[col])
    return d[d.groupby("APPLICATION_ID")[col].transform("size") >= 2]
