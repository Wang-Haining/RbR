"""Freeze record of the comparable sets: hashes of the sets, the floor, the school table, the sample, the protocol and the programs, and the time. Run once,
after build_S.py has written freeze/S.parquet and before any outcome is computed.

    PROTOCOL_SHA256=<sha256 of the protocol file> uv run python -I freeze_step.py   -> freeze/freeze.json"""
import datetime, hashlib, json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import E, E_ROWS, F, HERE, T, school_rows
FZ = f"{T}/freeze"
assert not os.path.exists(f"{FZ}/freeze.json"), "already frozen"
assert not os.path.exists(f"{T}/res"), "outcomes exist"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
summ = json.load(open(f"{FZ}/S_summary.json"))
assert sha(f"{FZ}/S.parquet") == summ["sha256_file"] and sha(f"{T}/diag/floor_cells_mq.csv") == summ["floor_sha256"]
assert school_rows() == E_ROWS == summ["school_table_rows_sha256"] and summ["UNDATED"] == "strict", "not the approved inputs"
now = datetime.datetime.now(datetime.timezone.utc)
rec = {"frozen_utc": now.strftime("%Y-%m-%d %H:%M:%S"), "frozen_local_eastern": (now - datetime.timedelta(hours=5)).strftime("%Y-%m-%d %H:%M:%S"),
       "protocol_sha256": os.environ["PROTOCOL_SHA256"],
       "comparisons": {"primary": "designated target minus roster-blind, pooled share of fit advantage lost, percentage points",
                       "secondary": "roster-informed (T1) minus roster-blind, a stress test of the rule", "sensitivity": "T2; width of the set; R01/R37 substitutes; set without the observed co-PI",
                       "described": "observed recruitment", "diagnostics": "D1, D2"},
       "school_table": {"file": os.path.basename(E), "rows_sha256": E_ROWS, "sha256": sha(E), "bytes": os.path.getsize(E)},
       "sample": {"final_apps.parquet": sha(f"{T}/diag/final_apps.parquet"), "panel3.parquet": sha(f"{T}/tab/panel3.parquet"), "applications": summ["applications"], "study_sections": summ["study_sections"]},
       "S_sha256_file": summ["sha256_file"], "S_sha256_rows": summ["sha256_rows"], "S_rows": summ["rows"],
       "floor_sha256": summ["floor_sha256"], "floor_values": summ["floor_values"], "switches": {"UNDATED": summ["UNDATED"]},
       "programs": {**{n: sha(f"{HERE}/{n}") for n in ("build_S.py", "freeze_step.py", "outcome.py", "choice_rules.py", "test_rules.py", "estimate.py", "survey_check.R")},
                    "school_units.py": sha(f"{F}/src/school_units.py")},
       "existing_program_read_only": {n: sha(f"{F}/src/{n}") for n in ("panelfit_nih.py", "panelfit_eval.py", "school_units.py", "paths.py", "build/coi_common.py", "build/use_members.py")},
       "existing_program_statements_followed": {n: sha(f"{F}/src/{n}") for n in ("supplementary/outside_co_pis/common_team.py", "supplementary/outside_co_pis/ties.py")},
       "stored_inputs": {n: sha(p) for n, p in (("common_team_scores.npy", f"{F}/work/out/supplementary/outside_co_pis/common_team_scores.npy"),
                                                ("common_team_index.parquet", f"{F}/work/out/supplementary/outside_co_pis/common_team_index.parquet"),
                                                ("final_apps.parquet", f"{T}/diag/final_apps.parquet"))},
       "summary": {k: v for k, v in summ.items() if k != "floor_values"}}
json.dump(rec, open(f"{FZ}/freeze.json", "w"), indent=1)
os.chmod(f"{FZ}/freeze.json", 0o400); os.chmod(f"{FZ}/S.parquet", 0o400)
print(json.dumps({k: v for k, v in rec.items() if k not in ("summary", "floor_values")}, indent=1))
