"""Awards and name keys of the scientists who have no linked author record: award-eligible persons and observed co-PIs.

    uv run python -I link_prep.py   ->  link2/targets.parquet (pi_id, core, key)
Every project record that lists the person as a PI (contact or not), ExPORTER FY2009-2025 and the RePORTER table. Prints counts only."""
import glob, os, sys, zipfile
import numpy as np, pandas as pd
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import EXPORTER, EXPORTER_ADDED, T, W
from link_common import core_of, name_key
ALLP = bool(os.environ.get("ALLP"))            # every PI of the award files, for the check of the rule and for author records shared by two persons
LD = "linkall" if ALLP else "link2"
os.makedirs(f"{T}/{LD}", exist_ok=True)
CD = pd.read_parquet(f"{T}/tab/cands.parquet", columns=["pi_id", "linked"])
AP = pd.read_parquet(f"{T}/tab/apps.parquet", columns=["copi", "copi_linked"])
tg_c, tg_o = set(CD.pi_id[~CD.linked].astype("int64")), set(AP.copi[~AP.copi_linked].astype("int64"))
tg = tg_c | tg_o
print("targets: award-eligible persons without a link", len(tg_c), "| observed co-PIs without a link", len(tg_o), "| together", len(tg), flush=True)
rows = []
# ExPORTER project files: fiscal years 2010 to 2024 (EXPORTER) and 2009 and 2025 (EXPORTER_ADDED)
FILES = sorted(glob.glob(f"{EXPORTER}/projects_*.zip") + glob.glob(f"{EXPORTER_ADDED}/projects_*.zip"), key=lambda f: f.split("/")[-1])
for f in FILES:
    z = zipfile.ZipFile(f)
    d = pd.read_csv(z.open(z.namelist()[0]), usecols=lambda c: c.upper() in {"CORE_PROJECT_NUM", "PI_IDS", "PI_NAMES", "SUBPROJECT_ID"}, dtype=str, encoding="latin-1")
    d.columns = [c.upper() for c in d.columns]
    d = d[d["SUBPROJECT_ID"].isna() & d["PI_IDS"].notna() & d["PI_NAMES"].notna()].drop_duplicates(["CORE_PROJECT_NUM", "PI_IDS", "PI_NAMES"])
    for core, ids, names in zip(d["CORE_PROJECT_NUM"].values, d["PI_IDS"].values, d["PI_NAMES"].values):
        i_ = [x.replace("(contact)", "").strip() for x in ids.split(";") if x.strip()]
        n_ = [x.replace("(contact)", "").strip() for x in names.split(";") if x.strip()]
        if len(i_) != len(n_):
            continue
        for pid, nm in zip(i_, n_):
            if pid.isdigit() and (ALLP or int(pid) in tg):
                last, _, first = nm.partition(",")
                rows.append((int(pid), core, first.strip(), last.strip()))
po = pd.read_parquet(f"{W}/in/pi_org.parquet", columns=["pi_id", "pi_first", "pi_last", "project_num"])
po = po if ALLP else po[po.pi_id.astype("int64").isin(tg)]
rows += list(zip(po.pi_id.astype("int64"), po.project_num, po.pi_first.fillna(""), po.pi_last.fillna("")))
R = pd.DataFrame(rows, columns=["pi_id", "pn", "first", "last"])
R["core"] = R["pn"].map(core_of)
R["key"] = [name_key(a, b) for a, b in zip(R["first"], R["last"])]
print("PI-award rows", len(R), "| with an award core", int(R.core.notna().sum()), "| with a name key", int((R.key != "").sum()), flush=True)
from link_common import norm
R["fn"] = [(norm(x).split() or [""])[0] for x in R["first"]]
R = R[R.core.notna() & (R.key != "")].sort_values("fn", key=lambda s: -s.str.len()).drop_duplicates(["pi_id", "core", "key"])[["pi_id", "core", "key", "fn"]]
R.to_parquet(f"{T}/{LD}/targets.parquet", index=False)
if ALLP:
    print("all PIs of the award files with an award core and a name:", R.pi_id.nunique(), "| cores", R.core.nunique(), "| rows", len(R))
    sys.exit(0)
att = set(pd.read_parquet(f"{W}/in/pi_org.parquet", columns=["pi_id"]).pi_id.astype("int64"))
have = set(R.pi_id)
print("targets with at least one award core and name:", len(have), "of", len(tg), "| award-eligible", len(have & tg_c), "| co-PIs", len(have & tg_o), "| cores", R.core.nunique(), "| rows", len(R))
print("  never in the table the links were built for:", len(tg - att), "| of them with a core now", len((tg - att) & have))
