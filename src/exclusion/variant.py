"""Which run of the calculation the scripts of this folder make, and where it is written.

EXCLUSION_VARIANT is empty for the main calculation, which is written to results/exclusion. Each other value
changes one input and leaves the rest as in the main calculation. A variant reads results/exclusion/calib.json
and writes to work/out/exclusion_sensitivity/<variant>:

  lambda0          the slope of log score variance on fit is 0
  lambda_hi        that slope is the upper limit of its 95% interval
  three_reviewers  the two slopes behind the benchmark weight are estimated on the discussed applications
                   with exactly three assigned reviewers

sensitivity.py runs the three and sets them beside the main calculation.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import OUT as WORK_OUT  # noqa: E402
from paths import RESULTS  # noqa: E402

VARIANTS = ("lambda0", "lambda_hi", "three_reviewers")
VARIANT = os.environ.get("EXCLUSION_VARIANT", "")
assert VARIANT in ("", *VARIANTS), VARIANT
MAIN = RESULTS / "exclusion"


def folder(variant: str) -> Path:
    """Where a run is written."""
    return WORK_OUT / "exclusion_sensitivity" / variant if variant else MAIN


def slope(k: list[float], variant: str = VARIANT) -> float:
    """Slope of log score variance on fit in a run; k is its estimate with the limits of its interval."""
    return {"lambda0": 0.0, "lambda_hi": k[2]}.get(variant, k[0])


OUT = folder(VARIANT)
OUT.mkdir(parents=True, exist_ok=True)
