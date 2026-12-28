"""When was each co-PI's institution on record? Evidence dates of the institutions of co-PIs.

    uv run python -I src/use_exante/evidence.py

Every co-PI has a list of candidate institutions with dated evidence (own NIH awards; affiliation years of the OpenAlex profile; papers
acknowledging this award; papers with the contact PI) and a label. For each label this script finds
  own award      the co-PI's latest own award of the five years before the due date T is at the labeled institution
  earlier record any other evidence at that institution dated before T (affiliation years: years before the year of T)
  later only     every dated line at that institution lies after T (or in the year of T, for affiliation years)
  no dated line  an institution set in the manual review that is not among the candidates
Reads the cases of build/copi_evidence.py (names inside; nothing person-level is written to results/). Writes evidence_hits.csv and
evidence_labels.csv to results/nih/use_exante/ and two tables for places.py to work/out/use_exante/records/."""

# ruff: noqa: E741

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import KEEP_IN, RESULTS, UN, WORK, M  # noqa: E402

COPI = WORK / "copi"
L = pd.read_parquet(WORK / "copi" / "copi_labels_final.parquet")
L["due"] = pd.to_datetime(L["due"])


def dated(line: str) -> tuple:
    """(kind, first month, last month, years) of an evidence line."""
    if line.startswith("RePORTER"):
        a, b = line.rsplit("notices ", 1)[1].split(" to ")
        return "award", pd.Timestamp(a + "-01"), pd.Timestamp(b + "-01"), None
    if line.startswith("OpenAlex works"):
        a, b = line.rsplit("published ", 1)[1].split(" to ")
        return (
            ("grant paper" if "own grant" in line else "coauthored paper"),
            pd.Timestamp(a + "-01"),
            pd.Timestamp(b + "-01"),
            None,
        )
    ys = [int(y) for y in re.findall(r"\d{4}", line.rsplit("years ", 1)[1])]
    return "profile", None, None, ys


cases = {}
for f in ("copi_cases.jsonl", "copi_cases_known.jsonl"):
    with open(COPI / f) as fh:
        for s in fh:
            c = json.loads(s)
            cases[(c["copi_id"], c["due"])] = c["candidates"]
print("cases", len(cases), "| labels", len(L))

rows = []
for t in L.itertuples():
    T, Y = t.due, t.due.year
    month = pd.Timestamp(year=T.year, month=T.month, day=1)
    cs = cases.get((t.copi_id, f"{T:%Y-%m-%d}"), [])
    best, kinds, found = {}, set(), False
    for c in cs:
        for e in c["evidence"]:
            k, a, b, ys = dated(e)
            if k == "profile":
                y = [v for v in ys if v < Y]
                last = pd.Timestamp(year=max(y), month=12, day=31) if y else pd.NaT  # known to the year only
                before = bool(y)
            else:
                before = a < month
                last = (
                    min(b, month - pd.Timedelta(days=1)) if before else pd.NaT
                )  # an upper bound when the span crosses T
            if c["cid"] and c["cid"] == t.cid_B:
                found = True
                kinds.add((k, before))
            if before and c["cid"]:
                old = best.get(c["cid"])
                best[c["cid"]] = last if old is None else max(old, last)
    own = t.rule_cid != "" and t.rule_cid == t.cid_B
    if t.cid_B == "":
        ev = "no institution"
    elif own:
        ev = "own award before the due date"
    elif any(b for _, b in kinds):
        ev = "other record before the due date"
    elif found:
        ev = "records after the due date only"
    else:
        ev = "set in the manual review, no dated candidate"
    top = max(best.values()) if best else pd.NaT
    near = [c for c, d in best.items() if d == top]
    late = near[0] if len(near) == 1 else ""  # two institutions with the same latest record: ambiguous
    rows.append((t.copi_id, t.due, ev, t.rule_cid if t.rule_cid else late, late, len(near) > 1))
E = pd.DataFrame(
    rows, columns=["pi_id", "due", "evidence", "place_before", "latest_before", "ambiguous_before"]
)
L = L.rename(columns={"copi_id": "pi_id"}).merge(E, on=["pi_id", "due"], validate="one_to_one")
SRC = {
    "rule": "own-award rule, not reviewed",
    "label": "language model, not reviewed by hand",
    "label (reviewed)": "language model, reviewed by hand",
    "rule (reviewed)": "own-award rule, reviewed by hand",
    "reviewer institution": "set in the manual review",
    "unknown": "unknown",
    "unknown (reviewed)": "unknown, reviewed by hand",
}
L["how"] = L["source_B"].map(SRC)
assert L["how"].notna().all()

# ---- the co-PIs behind the hits of each test
T0 = UN["load"]()
A = T0["apps"]
C = T0["copis"].merge(
    A[["project_num", "due"]].assign(due=lambda d: pd.to_datetime(d["due"])), on="project_num"
)
C = C.merge(
    L[["pi_id", "due", "cid_B", "evidence", "how", "confidence", "rule_cid"]], on=["pi_id", "due"], how="left"
)
C["evidence"] = C["evidence"].fillna(
    "own award before the due date"
)  # no label row: the own-award rule stands
C["how"] = C["how"].fillna("own-award rule, not reviewed")
RANK = {
    "own award before the due date": 0,
    "other record before the due date": 1,
    "records after the due date only": 2,
    "set in the manual review, no dated candidate": 3,
}
out = []
for test, f, col in (
    ("By attendance", "main", ("st_md", "mk_md")),
    ("By earlier rosters", "due", ("st_Tb", "mk_Tb")),
):
    D = M.compared(pd.read_parquet(UN["UNITS"] / f"{f}.parquet"))
    H = D[D["hit"] & (D["unit"] != "unseen")][["project_num", "cid", "um", "unit", "band", "hit_lo"]].merge(
        C, on=["project_num", "cid"], how="left"
    )
    assert H["pi_id"].notna().all()
    s, k = H[col[0]].to_numpy(), H[col[1]].to_numpy(np.int64)
    ok = (
        (~H["multi"].to_numpy())
        | (H["um"].to_numpy() == 0)
        | (s < 2)
        | ((k & H["um"].to_numpy(np.int64)) != 0)
    )
    H = H[ok]
    H["r"] = H["evidence"].map(RANK)
    H = H.sort_values("r").drop_duplicates(["project_num", "cid", "um"])  # the best-dated co-PI of the unit
    H["school"] = np.where(
        ~H["multi"],
        "one school or none named",
        np.where(H["hit_lo"], "same school on record", "school unknown for the co-PI or the reviewer"),
    )
    for b, sel in (("1-3", H["band"] == "1-3"), ("all ranks", H["band"].notna())):
        for g, name in (("on", "listed"), ("off", "off-roster")):
            x = H[sel & (H["unit"] == g)]
            for what in ("evidence", "how", "confidence", "school"):
                for v, n in x[what].fillna("own-award rule").value_counts().items():
                    out.append(
                        {
                            "test": test,
                            "ranks": b,
                            "group": name,
                            "by": what,
                            "value": v,
                            "co_pi_institutions": int(n),
                            "share_%": 100 * n / len(x),
                            "of": len(x),
                        }
                    )
O = pd.DataFrame(out)
O.to_csv(RESULTS / "evidence_hits.csv", index=False)
q = L.groupby(["how", "evidence"]).size().unstack(fill_value=0)
q.to_csv(RESULTS / "evidence_labels.csv")
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 60)
for b in ("1-3", "all ranks"):
    z = O[(O["ranks"] == b)].assign(
        cell=lambda d: (
            d["co_pi_institutions"].astype(str) + " (" + d["share_%"].round(0).astype(int).astype(str) + "%)"
        )
    )
    print("\nranks", b)
    print(z.pivot(index=["by", "value"], columns=["test", "group"], values="cell").fillna("0").to_string())

# ---- the test with the co-PI's institution from records before the due date only
ALL = (
    pd.read_parquet(WORK / "copi" / "copi_gap.parquet")
    if (WORK / "copi" / "copi_gap.parquet").exists()
    else None
)
ALL = (
    ALL[["project_num", "copi_id", "due"]].rename(columns={"copi_id": "pi_id"})
    if ALL is not None and "project_num" in ALL
    else None
)
assert ALL is not None, "copi_gap.parquet lacks the appearances"
ALL["due"] = pd.to_datetime(ALL["due"])
G = ALL.merge(
    L[["pi_id", "due", "cid_B", "rule_cid", "latest_before", "place_before"]], on=["pi_id", "due"], how="left"
)
G = G[G["project_num"].isin(set(A["project_num"]))]
print(
    "\nco-PI appearances on the funded applications of the tests",
    len(G),
    "| without a label row",
    int(G["cid_B"].isna().sum()),
)
G.to_parquet(KEEP_IN / "copi_places.parquet", index=False)
L[["pi_id", "due", "evidence"]].assign(due=lambda d: d["due"].values.astype("datetime64[D]")).to_parquet(
    KEEP_IN / "label_evidence.parquet", index=False
)
