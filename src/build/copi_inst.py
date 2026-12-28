"""A co-PI's institution at an application's due date, shared by app_inst.py and strategic_full.py.

The environment variable COPI selects the institutions:
    rule  (default) the baseline rule: the canonical institution of the co-PI's latest RePORTER award as
          contact PI (in/pi_org.parquet) noticed before the due date and within five years of it; none = unknown.
    B     main analysis: the reviewed labels (in/copi_labels.parquet, columns cid_B / known_B, built by
          copi_final.py).
    A     sensitivity: high-confidence labels only (cid_A / known_A).
Label sets read one row per co-PI and due date; an appearance without a row falls back to the rule. Inputs and
outputs of B and A carry the suffix _B or _A (SFX); COPI_SFX overrides it, for reproducibility checks of the
rule. inst_at returns (canonical institution or "", whether the co-PI has any institution).
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN  # noqa: E402

SET = os.environ.get("COPI", "rule")
if SET not in ("rule", "B", "A"):
    raise SystemExit(f"COPI must be rule, B or A, not {SET}")
SFX = os.environ.get("COPI_SFX", "" if SET == "rule" else f"_{SET}")
stats = {"lookups": 0, "from_labels": 0}
_by_pi, _lab = None, None


def _load() -> None:
    global _by_pi, _lab
    canon = json.loads((IN / "canon.json").read_text())
    po = pd.read_parquet(IN / "pi_org.parquet")
    po["akey"] = (po["org"].fillna("") + ", " + po["org_state"].fillna("")).str.strip(", ")
    po["cid"] = po["akey"].map(lambda k: canon.get("A:" + k, ""))
    po["when"] = pd.to_datetime(po["notice"], errors="coerce").fillna(
        pd.to_datetime((po["fy"] - 1).astype(str) + "-10-01")
    )
    pos = po[po["cid"] != ""].sort_values("when")
    _by_pi = {k: (v["when"].values, v["cid"].values) for k, v in pos.groupby("pi_id")}
    _lab = {}
    if SET != "rule":
        L = pd.read_parquet(IN / "copi_labels.parquet")
        _lab = {
            (int(i), np.datetime64(d, "D")): (c, bool(k))
            for i, d, c, k in zip(L["copi_id"], L["due"], L[f"cid_{SET}"], L[f"known_{SET}"], strict=False)
        }


def org_at(pid: int, due: np.datetime64) -> str:
    """The baseline rule."""
    if _by_pi is None:
        _load()
    v = _by_pi.get(pid)
    if v is None:
        return ""
    ok = (v[0] < due) & (v[0] >= due - np.timedelta64(5 * 365, "D"))
    return v[1][ok][-1] if ok.any() else ""


def inst_at(pid: int, due: np.datetime64) -> tuple[str, bool]:
    if _by_pi is None:
        _load()
    stats["lookups"] += 1
    hit = _lab.get((pid, np.datetime64(due, "D")))
    if hit is not None:
        stats["from_labels"] += 1
        return hit
    c = org_at(pid, due)
    return c, bool(c)


def rule_mismatches() -> int:
    """Label rows whose baseline institution (rule_cid) differs from the rule computed here; must be 0."""
    L = pd.read_parquet(IN / "copi_labels.parquet")
    return int(
        sum(
            org_at(int(i), np.datetime64(d, "D")) != r
            for i, d, r in zip(L["copi_id"], L["due"], L["rule_cid"], strict=False)
        )
    )


def report() -> str:
    return (
        f"co-PI institutions: set {SET}, outputs suffix '{SFX}', lookups {stats['lookups']}, from labels "
        f"{stats['from_labels']}"
    )
