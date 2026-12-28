"""Candidate co-PIs behind the opportunity measure, one row per application and reviewer institution.

    COPI=B uv run python -I src/build/collab_candidates.py

Runs the set-up of strategic_full.py (same sample, target reviewer and candidate definition) and writes, for
the target reviewer and for every standing reviewer with no fixed tie, the NIH PI ids that count as candidate
co-PIs at the reviewer's institution. Also writes the application's own PIs and its outside co-PIs. Output:
out/collab{SFX}/."""

import os
import sys
from pathlib import Path

# ruff: noqa: F821  (the names below come from the exec-loaded set-up)
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN  # noqa: E402
from paths import OUT as WORK_OUT  # noqa: E402

os.environ["USE_SYM"] = "0"
src = (Path(__file__).parent / "strategic_full.py").read_text()
exec(src.split("stand_cnt = ")[0])  # set-up only, stops before the opportunity loop

OUTC = WORK_OUT / ("collab" + ci.SFX)
OUTC.mkdir(parents=True, exist_ok=True)


def cands(cid, code, due, own, focal):
    v = cred_pool.get((cid, code)) if cid else None
    if v is None:
        return []
    m = (v[0] < np.datetime64(due)) & (v[0] >= np.datetime64(due) - np.timedelta64(5 * 365, "D"))
    return sorted(
        {int(p) for p, lf in zip(v[1][m], v[2][m], strict=False) if int(p) not in own and lf not in focal}
    )


rows, apps = [], []
for pn, t in tgt.iterrows():
    ap = ai.loc[pn]
    own = {int(i) for i in ap["all_pi_ids"] if i is not None and not pd.isna(i)}
    focal = focal_lf.get(ap["agenda"], set())
    X = Sg[pn]
    fr = X[X["untied_A"]]
    apps.append(
        {
            "project_num": pn,
            "due": ap["due"],
            "fy": ap["fy"],
            "code": ap["code"],
            "own": sorted(own),
            "n_free": len(fr),
        }
    )
    for person, cid in zip(fr["person"], fr["cid"], strict=False):
        rows.append(
            {
                "project_num": pn,
                "person": person,
                "cid": cid,
                "target": person == t["person"],
                "cand": cands(cid, ap["code"], ap["due"], own, focal),
            }
        )
pd.DataFrame(apps).to_parquet(OUTC / "apps.parquet", index=False)
pd.DataFrame(rows).to_parquet(OUTC / "candidates.parquet", index=False)
ext = []
for t in a[(a["n_co"] > 0) & (a["cid"] != "")].itertuples():
    for i in t.all_pi_ids:
        if i is None or pd.isna(i) or int(i) == t.pi_id:
            continue
        c = ci.inst_at(int(i), np.datetime64(t.due))[0]
        if c and c != t.cid:
            ext.append({"project_num": t.project_num, "due": t.due, "contact": int(t.pi_id), "copi": int(i)})
pd.DataFrame(ext).to_parquet(OUTC / "outside_copis.parquet", index=False)

# coverage: candidates with an OpenAlex author id
C = pd.DataFrame(rows)
link = set(pd.read_csv(IN / "pi_oa.csv", dtype=str)["pi_id"].astype(int))
C["n"] = C["cand"].str.len()
C["n_link"] = C["cand"].map(lambda v: sum(p in link for p in v))
C = C.merge(pd.DataFrame(apps)[["project_num", "fy"]], on="project_num")
allc = {p for v in C["cand"] for p in v}
say(
    f"distinct candidates {len(allc)} | with an OpenAlex id {sum(p in link for p in allc)} "
    f"({100 * np.mean([p in link for p in allc]):.1f}%)"
)
for name, D in [("target", C[C["target"]]), ("random", C[~C["target"]])]:
    say(
        f"{name}: rows {len(D)} | any candidate {100 * (D['n'] > 0).mean():.1f}% | any linked candidate "
        f"{100 * (D['n_link'] > 0).mean():.1f}% "
        f"| of rows with a candidate, any linked {100 * (D.loc[D['n'] > 0, 'n_link'] > 0).mean():.1f}% | "
        f"candidates per row with any, median {D.loc[D['n'] > 0, 'n'].median():.0f}"
    )
T = C[C["target"] & (C["n"] > 0)]
say(
    "target rows with a candidate, share with a linked one, by fiscal year\n"
    + (100 * (T["n_link"] > 0).groupby(T["fy"]).mean()).round(1).to_string()
)
E = pd.DataFrame(ext)
say(
    f"outside co-PIs {len(E)} | co-PI linked {100 * E['copi'].isin(link).mean():.1f}% | contact PI linked "
    f"{100 * E['contact'].isin(link).mean():.1f}%"
)
(OUTC / "candidates_summary.txt").write_text("\n".join(log) + "\n")
