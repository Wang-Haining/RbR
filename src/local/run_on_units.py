"""Run a use-test script of src on units tables from another directory.

    uv run python -I src/local/run_on_units.py <script> <units dir> <out dir>

Every `DATA / "nih" / "strategic" / "<file>.parquet"` in the script is read from <units dir> instead, and the
results directory (the line `R = RESULTS / ...`) becomes <out dir>. The script itself is not changed on disk.
"""

import re
import sys
from pathlib import Path

script, units_dir, outdir = sys.argv[1:4]
src = Path(script).read_text()
src, n_in = re.subn(
    r'DATA / "nih" / "strategic" / "([\w.]+)"', lambda m: repr(str(Path(units_dir) / m.group(1))), src
)
src, n_out = re.subn(r"^R = RESULTS / .*$", f"R = Path({outdir!r})", src, flags=re.M)
assert n_in >= 1 and n_out == 1, f"inputs replaced {n_in}, results lines replaced {n_out}"
Path(outdir).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(script).resolve().parent))
exec(compile(src, script, "exec"), {"__file__": script, "__name__": "__main__", "Path": Path})
