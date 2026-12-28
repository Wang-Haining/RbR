"""Unit table of the test by earlier rosters for detection.py: applications as consecutive numbers, no identifiers.

uv run python -I src/use_exante/detection_units.py"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import UN, WORK, M  # noqa: E402

P = WORK / "out" / "use_exante" / "detection"

D = M.compared(pd.read_parquet(UN["UNITS"] / "due.parquet"))
app = D["project_num"].astype("category").cat.codes
U = pd.DataFrame(
    {
        "project_num": [f"a{i:05d}" for i in app],
        "code": D["code"].to_numpy(),
        "unit": D["unit"].to_numpy(),
        "band": D["band"].to_numpy(),
        "size5": D["size5"].to_numpy(),
        "pf5": D["pf5"].to_numpy(),
        "hit": D["hit"].to_numpy(bool),
    }
)
F = M.fit(D, arms=("on",))
s = M.per_unit(F)
n = F["top_on"][0] / F["apps"]
v = [n * s[k] for k in ("estimate", "lo", "hi")]
print([round(x, 4) for x in v], F["apps"], F["nsec"], F["top_on"], F["top_off"])
P.mkdir(parents=True, exist_ok=True)
U.to_parquet(P / "units_b.parquet", index=False)
(P / "stored_b.json").write_text(json.dumps(v))
# one-sided upper bound of the adjusted excess
i = F["names"].index("on:1-3")
rate = 1000 * F["top_on"][1] / F["apps"]
for lab, x in (("applications", F["bb"][:, i] * 1000 * n),):
    print(
        f"95th percentile of the resampled excess per 1,000 {lab}: {pd.Series(x).quantile(0.95):.2f} | observed rate {rate:.2f} | ratio {100 * pd.Series(x).quantile(0.95) / rate:.1f}%"
    )
