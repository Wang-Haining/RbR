"""Run repeat_collab.py or use_labels_fixed.py of src on other NIH units tables.

    uv run python -I src/local/run_with_units.py repeat_collab <B units.parquet> <out dir>
    uv run python -I src/local/run_with_units.py use_labels_fixed <B units.parquet> <A units.parquet> <out dir>

The script is read from src, its units paths and its results directory are replaced, and it runs from
memory; the file on disk is not changed.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
name, *paths = sys.argv[1:]
src = (SRC / f"{name}.py").read_text()
if name == "repeat_collab":
    units, out = paths
    reps = [
        ('ROWS / "strategic/units.parquet"', repr(units)),
        ('R / "strategic/repeat_collab.csv"', repr(str(Path(out) / "repeat_collab.csv"))),
    ]
elif name == "use_labels_fixed":
    units_b, units_a, out = paths
    reps = [
        ('DATA / "nih" / "copi_A" / "strategic" / "units.parquet"', repr(units_a)),
        ('DATA / "nih" / "strategic" / "units.parquet"', repr(units_b)),
        (
            'RESULTS / "nih" / "strategic" / "use_labels_fixed.csv"',
            repr(str(Path(out) / "use_labels_fixed.csv")),
        ),
    ]
else:
    sys.exit(f"unknown script {name}")
for old, new in reps:
    assert src.count(old) == 1, f"{name}: expected one occurrence of {old}, found {src.count(old)}"
    src = src.replace(old, new)
Path(out).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC))
path = str(SRC / f"{name}.py")
exec(compile(src, path, "exec"), {"__file__": path, "__name__": "__main__"})
