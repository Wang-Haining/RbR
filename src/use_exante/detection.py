"""What the test by earlier rosters can detect: the simulation of src/planted_power.py on that test's units.

    for t in $(seq 0 19); do TASK=$t uv run python -I src/use_exante/detection.py; done        # up to 40 minutes each
    TASK=table uv run python -I src/use_exante/detection.py

src/planted_power.py, planted_power_table.py and planted_power_calibrate.py are read and run with four things changed: the unit table, the
stored estimate and interval the engine must reproduce, the folders, and the path of the model function used for --validate. Design, seed
and numbers of samples and resamples are the same. Needs detection_units.py. Writes results/nih/use_exante/detection/."""

import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
P = Path(os.environ.get("COI_WORK", SRC.parent / "work")) / "out" / "use_exante" / "detection"
OUT, REPS = SRC.parent / "results" / "nih" / "use_exante" / "detection", P / "replicates"
RUNS = [
    ("validate_A_move", "--world A --plant move --validate 2"),
    ("validate_B_move", "--world B --plant move --validate 2"),
    ("validate_A_sections", "--world A --plant sections --validate 2"),
    ("A_move", "--world A --plant move"),
    ("B_move", "--world B --plant move"),
    ("F_inner500", "--world F --plant move --inner 500"),
    ("F_inner2000", "--world F --plant move --inner 2000"),
    ("A_add", "--world A --plant add"),
    ("A_bernoulli", "--world A --plant bernoulli"),
    ("A_sections", "--world A --plant sections"),
    ("P_move", "--world P --plant move"),
    ("A_move_fine", "--world A --plant move --shares 0,0.25,0.5,1,1.5,2,2.25,2.5,3 --sub calibration"),
    *[
        (f"null_s{k}", f"--world A --plant move --stream {k} --shares 0 --reps 5000 --sub calibration")
        for k in range(1, 9)
    ],
]


def load(name: str) -> str:
    t = (SRC / name).read_text()
    for a, b in {
        'SRC = DATA / "nih" / "strategic" / "units.parquet"': f'SRC = Path("{P}/units_b.parquet")',
        'M = pd.read_parquet(DATA / "nih" / "strategic" / "units.parquet")': f'M = pd.read_parquet("{P}/units_b.parquet")',
        'RES = RESULTS / "nih" / "strategic" / "planted_power"\n': f'RES = Path("{OUT}")\n',
        'REPS = WORK / "out" / "planted_power"\n': f'REPS = Path("{REPS}")\n',
        'REP = WORK / "out" / "planted_power"\n': f'REP = Path("{REPS}")\n',
        'OUT = RESULTS / "nih" / "strategic" / "planted_power" / "calibration"\n': f'OUT = Path("{OUT}/calibration")\n',
        '(ROOT / "src" / "build" / "strategic_full.py")': f'Path("{SRC}/build/strategic_full.py")',
    }.items():
        t = t.replace(a, b)
    if name == "planted_power.py":
        i, j = t.index("_T = pd.read_csv("), t.index("ap = argparse.ArgumentParser()")
        t = t[:i] + f'STORED = tuple(json.loads(Path("{P}/stored_b.json").read_text()))\n\n' + t[j:]
    assert "RESULTS /" not in t and "DATA /" not in t and "WORK /" not in t, name
    return t


def run(name: str, argv: list) -> None:
    sys.argv = [str(SRC / name), *argv]
    sys.path.insert(0, str(SRC))
    exec(compile(load(name), str(SRC / name), "exec"), {"__name__": "__main__", "__file__": str(SRC / name)})


if __name__ == "__main__":
    for d in (OUT / "calibration", REPS / "calibration"):
        d.mkdir(parents=True, exist_ok=True)
    task = os.environ.get("TASK") or os.environ["SLURM_ARRAY_TASK_ID"]
    if task == "table":
        run("planted_power_table.py", [])
        run("planted_power_calibrate.py", [])
    else:
        tag, args = RUNS[int(task)]
        print("run", tag, args, flush=True)
        run("planted_power.py", [*args.split(), *([] if tag.startswith("validate") else ["--tag", tag])])
