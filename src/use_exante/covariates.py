"""The units of the earlier-roster test with the records dated before the due date that describe them.

table() returns the units of applications that have both groups, with
  size, awards                       PIs, and award records, of the unit in the three fiscal years before T
  section_pis                        PIs at the unit funded through the same study section in the five years before T
  fit, rank, papers                  of the unit's highest-fit reviewer
  earlier_tie                        the contact PI's earlier paper with an NIH-funded PI there (no reviewer of the section)
  joint, same_state                  an award shared by the two institutions in the five years before T; same state
  first_seat, last_seat, service     years from the first and the last standing seat to T, and between the two
  award_there                        the reviewer's latest own award in the five years before T is at the institution
  year_standing, year_temporary      people of the institution on the rosters of the year before T, by role"""

# ruff: noqa: E731

import numpy as np
import pandas as pd
from shared import KEEP_IN, UN, M

KEY = ["project_num", "cid"]


def units_with_person(T: dict) -> pd.DataFrame:
    """due_units() keeping the highest-fit reviewer; every other column must equal the stored table."""
    UN["KNOWN"] = ("on_latest", "tenure", "seats_1y", "meetings_1y", "person", "last_standing", "last_any")
    U = UN["due_units"](T)
    old = pd.read_parquet(UN["UNITS"] / "due.parquet")
    assert (U["uid"].to_numpy() == old["uid"].to_numpy()).all() and (
        U["hit"].to_numpy() == old["hit"].to_numpy()
    ).all()
    return U


def table(T: dict | None = None, compared: bool = True) -> pd.DataFrame:
    T = UN["load"]() if T is None else T
    D = units_with_person(T)
    D = M.compared(D) if compared else D
    n = len(D)
    r = pd.read_parquet(KEEP_IN / "unit_records.parquet").drop_duplicates([*KEY, "um"])
    D = D.merge(r, on=[*KEY, "um"], how="left", validate="many_to_one")
    assert D["awards_3y"].notna().all()
    p = pd.read_parquet(UN["UNITS"] / "pairs_prior.parquet", columns=[*KEY, "prior_tie_due"])
    D = D.merge(p, on=KEY, how="left", validate="many_to_one")
    assert D["prior_tie_due"].notna().all()
    s = pd.read_parquet(KEEP_IN / "seats.parquet")
    D = D.merge(s, on=["project_num", "person"], how="left", validate="many_to_one")
    assert D["first_seat"].notna().all() and len(D) == n
    q = pd.read_parquet(KEEP_IN / "rosters.parquet")
    D = D.merge(q, on=KEY, how="left", validate="many_to_one")
    for c in ("year_standing", "year_temporary", "meeting_standing", "meeting_temporary"):
        D[c] = D[c].fillna(0).astype(int)
    T_ = D["due"].to_numpy("datetime64[D]")
    yrs = lambda x: (T_ - x.to_numpy("datetime64[D]")).astype(int) / 365.25
    return D.assign(
        size=np.log1p(D["inst_size"]),
        awards=np.log1p(D["awards_3y"]),
        section_pis=np.log1p(D["section_pis_unit"]),
        section_any=D["section_pis_unit"] > 0,
        fit=D["sim"],
        rank=D["rank_eq"],
        papers=np.log1p(D["n_prof"]),
        earlier_tie=D["prior_tie_due"].astype(bool),
        joint=D["joint_awards"] > 0,
        first_seat=yrs(D["first_seat"]),
        last_seat=yrs(D["last_standing"]),
        service=yrs(D["first_seat"]) - yrs(D["last_standing"]),
        award_any=D["latest_award_cid"].fillna("") != "",
        award_there=D["latest_award_cid"].fillna("") == D["cid"],
        award_elsewhere=(D["latest_award_cid"].fillna("") != "")
        & (D["latest_award_cid"].fillna("") != D["cid"]),
    )
