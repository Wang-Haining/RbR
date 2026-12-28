"""NIH RCDC preferred project terms for every competing award in the RePORTER awards table (FY2008-2026).

    uv run python -I src/build/rcdc_fetch.py

The awards table (a parquet file with an appl_id column) is read from the path in the environment variable
REPORTER_AWARDS.

Queries the RePORTER v2 API by application id, 400 ids per request, at most one request per second, and writes
in/rcdc_terms.parquet (appl_id, project_num, pref_terms). Resumes from rcdc_terms_part.jsonl.
"""

import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IN, REPORTER_AWARDS  # noqa: E402

SRC = REPORTER_AWARDS
H = IN
PART = H / "rcdc_terms_part.jsonl"
API = "https://api.reporter.nih.gov/v2/projects/search"

ids = sorted(set(pd.read_parquet(SRC, columns=["appl_id"])["appl_id"].astype(int)))
done = set()
if PART.exists():
    for line in PART.open():
        done.add(int(json.loads(line)["appl_id"]))
todo = [i for i in ids if i not in done]
print(f"ids {len(ids)} | done {len(done)} | to fetch {len(todo)}", flush=True)
with PART.open("a") as fh:
    for b in range(0, len(todo), 400):
        batch = todo[b : b + 400]
        body = json.dumps(
            {
                "criteria": {"appl_ids": batch},
                "include_fields": ["ApplId", "ProjectNum", "PrefTerms"],
                "limit": 500,
            }
        ).encode()
        for attempt in range(6):
            try:
                req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    res = json.load(resp)["results"]
                break
            except Exception as e:
                print(f"batch {b}: {e}; retry {attempt + 1}", flush=True)
                time.sleep(10 * (attempt + 1))
        else:
            raise SystemExit(f"batch {b} failed")
        for x in res:
            fh.write(
                json.dumps(
                    {
                        "appl_id": x.get("appl_id"),
                        "project_num": x.get("project_num"),
                        "pref_terms": x.get("pref_terms"),
                    }
                )
                + "\n"
            )
        fh.flush()
        if b % 20000 == 0:
            print(f"{b + len(batch)} / {len(todo)}", flush=True)
        time.sleep(1.0)
T = pd.read_json(PART, lines=True).drop_duplicates("appl_id")
T.to_parquet(H / "rcdc_terms.parquet", index=False)
print(
    f"wrote {len(T)} rows | with terms {(T['pref_terms'].fillna('').str.len() > 0).mean():.3f} | of "
    f"{len(ids)} ids",
    flush=True,
)
