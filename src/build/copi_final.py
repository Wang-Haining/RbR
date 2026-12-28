"""Final co-PI institution labels after review: one row per co-PI and due date, for the baseline rule and two
label sets.

    uv run python -I src/build/copi_final.py [REVIEWED_XLSX [NOTES_CSV]]
        ->  work/copi/copi_labels_final.parquet (+ .csv), copi_labels_final_summary.txt,
        copi_labels_summary.csv
            (the reviewed workbook and the verdict notes are copied next to them for the record)

Baseline rule: the canonical institution of the co-PI's latest RePORTER award as contact PI noticed within
five years before the due date (truth_cid / rule_cid in the label tables; empty = unknown).

Set B (main analysis). Appearances with a baseline institution keep it unless the review replaced it.
Appearances without one take the reviewed label: high-confidence labels and reviewed medium-confidence labels;
low-confidence labels and cases with no label are unknown.
Set A (sensitivity). The same, but only high-confidence labels replace or fill an institution.

Verdicts (column your_verdict): blank = default_action; ok = the Codex label; rule = the baseline institution;
x = unknown; I0xxxx = that canonical institution. cid is empty when the institution is unknown or is not a
canonical institution (no standing reviewer), and known says whether the co-PI has any institution.
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import WORK  # noqa: E402

D = WORK / "copi"
REV = Path(sys.argv[1]) if len(sys.argv) > 1 else D / "copi_institution_review_reviewed.xlsx"
NOTES = Path(sys.argv[2]) if len(sys.argv) > 2 else None
if REV.resolve() != (D / "copi_institution_review_reviewed.xlsx").resolve():
    shutil.copy2(REV, D / "copi_institution_review_reviewed.xlsx")
if NOTES is not None:
    shutil.copy2(NOTES, D / "copi_institution_review_verdict_notes.csv")

DEFAULT = {"use Codex": "ok", "keep rule": "rule", "unknown": "x"}
x = pd.read_excel(REV, sheet_name=["Review_unknown", "Review_known"], dtype=str)
verdict = {}
for _sh, v in x.items():
    for c, vv, da in zip(
        v["case"], v["your_verdict"].fillna("").str.strip(), v["default_action"], strict=False
    ):
        verdict[c] = (vv, da, bool(vv))


def resolve(case: str, pick_cid: str, rule_cid: str) -> tuple[str, bool, str]:
    vv, da, reviewed = verdict[case]
    code = vv.lower() if vv.lower() in ("ok", "rule", "x") else (vv if vv else DEFAULT[da])
    if code == "ok":
        return pick_cid, True, "label" + (" (reviewed)" if reviewed else "")
    if code == "rule":
        return rule_cid, bool(rule_cid), "rule" + (" (reviewed)" if reviewed else "")
    if code == "x":
        return "", False, "unknown" + (" (reviewed)" if reviewed else "")
    return code, True, "reviewer institution"


rows = []
F = pd.read_csv(D / "labels_full.csv", dtype=str).fillna("")
for t in F[F["stratum"] != "known_check"].itertuples():
    labelled = t.pick != "-1" and t.confidence in ("high", "medium")
    b = resolve(t.case, t.pick_cid, "") if labelled else ("", False, "unknown")
    a = b if t.confidence == "high" and t.pick != "-1" else ("", False, "unknown")
    rows.append(
        (
            int(t.copi_id),
            t.due,
            "without baseline",
            t.case,
            t.confidence,
            "",
            *b,
            *a[:2],
            verdict.get(t.case, ("", "", False))[0],
        )
    )
K = pd.read_csv(D / "labels_known.csv", dtype=str).fillna("")
for t in K.itertuples():
    if t.case in verdict:
        b = resolve(t.case, t.pick_cid, t.truth_cid)
        a = b if t.confidence == "high" else (t.truth_cid, True, "rule")
    else:
        b = a = (t.truth_cid, True, "rule")
    rows.append(
        (
            int(t.copi_id),
            t.due,
            "with baseline",
            t.case,
            t.confidence,
            t.truth_cid,
            *b,
            *a[:2],
            verdict.get(t.case, ("", "", False))[0],
        )
    )
L = pd.DataFrame(
    rows,
    columns=[
        "copi_id",
        "due",
        "half",
        "case",
        "confidence",
        "rule_cid",
        "cid_B",
        "known_B",
        "source_B",
        "cid_A",
        "known_A",
        "verdict",
    ],
)
assert not L.duplicated(["copi_id", "due"]).any()

# appearances: every co-PI on every application, as in copi_gap.parquet
g = pd.read_parquet(D / "copi_gap.parquet")
g["due"] = pd.to_datetime(g["due"]).dt.strftime("%Y-%m-%d")
g = g.merge(L, on=["copi_id", "due"], how="left")
miss_known = int(((g["cat"] == "known") & g["case"].isna()).sum())
for s in ("B", "A"):
    g[f"known_{s}"] = g[f"known_{s}"].fillna(False).astype(bool)
    g[f"cid_{s}"] = g[f"cid_{s}"].fillna("")
g["rule_cid"] = g["rule_cid"].fillna("")
g.loc[g["cat"] != "known", "rule_cid"] = ""
n = len(g)
kb = g["cat"] == "known"
lines = [
    f"co-PI appearances {n:,} | label rows {len(L):,} (with a baseline institution "
    f"{int((L['half'] == 'with baseline').sum()):,}, without "
    f"{int((L['half'] == 'without baseline').sum()):,}) | "
    f"appearances with a baseline institution but no label row {miss_known}",
    f"institution known: baseline rule {int(kb.sum()):,} ({100 * kb.mean():.1f}%) | set B "
    f"{int(g['known_B'].sum()):,} ({100 * g['known_B'].mean():.1f}%) | "
    f"set A {int(g['known_A'].sum()):,} ({100 * g['known_A'].mean():.1f}%)",
    f"institution on a canonical id: baseline rule {int((g['rule_cid'] != '').sum()):,} | set B "
    f"{int((g['cid_B'] != '').sum()):,} | set A {int((g['cid_A'] != '').sum()):,}",
    "appearances with a baseline institution whose institution changed: set B "
    f"{int((kb & (g['cid_B'] != g['rule_cid'])).sum()):,} "
    f"(to another canonical id {int((kb & (g['cid_B'] != g['rule_cid']) & (g['cid_B'] != '')).sum()):,}, to "
    f"none {int((kb & (g['cid_B'] == '')).sum()):,}) | "
    f"set A {int((kb & (g['cid_A'] != g['rule_cid'])).sum()):,}",
    "label rows by source, set B: "
    + ", ".join(f"{k} {v:,}" for k, v in L["source_B"].value_counts().items()),
    "verdicts: "
    + ", ".join(
        f"{k or 'blank'} {v:,}"
        for k, v in L["verdict"]
        .map(lambda s: s.lower() if s.lower() in ("ok", "rule", "x", "") else "institution id")
        .value_counts()
        .items()
    ),
]
# where the set-B institutions come from, by appearance, and the agreement check (for the evidence page)
prio = (
    pd.concat(
        [
            pd.read_csv(D / "review_full.csv", dtype=str, encoding="utf-8-sig")[["case", "priority"]],
            K[["case", "priority"]],
        ]
    )
    .set_index("case")["priority"]
    .astype(int)
)
g["prio"] = g["case"].map(prio).fillna(0).astype(int)
rev = g["prio"].between(1, 3)
lab = g["half"] == "without baseline"
comp = {
    "appearances": n,
    "known_rule": int(kb.sum()),
    "known_B": int(g["known_B"].sum()),
    "canonical_B": int((g["cid_B"] != "").sum()),
    "known_A": int(g["known_A"].sum()),
    "canonical_A": int((g["cid_A"] != "").sum()),
    "unknown_B": int((~g["known_B"]).sum()),
    "B_baseline_kept": int((kb & g["known_B"] & ~rev).sum()),
    "B_baseline_reviewed": int((kb & g["known_B"] & rev).sum()),
    "B_label_high_canonical": int(
        (lab & g["known_B"] & (g["confidence"] == "high") & (g["cid_B"] != "")).sum()
    ),
    "B_label_high_canonical_reviewed": int(
        (lab & g["known_B"] & (g["confidence"] == "high") & (g["cid_B"] != "") & rev).sum()
    ),
    "B_label_medium_reviewed": int((lab & g["known_B"] & (g["confidence"] == "medium") & rev).sum()),
    "B_label_noreviewer": int((lab & g["known_B"] & (g["cid_B"] == "")).sum()),
    "B_label_noreviewer_medium_unreviewed": int(
        (lab & g["known_B"] & (g["cid_B"] == "") & (g["confidence"] == "medium") & ~rev).sum()
    ),
    "B_changed_baseline": int((kb & (g["cid_B"] != g["rule_cid"])).sum()),
    # a partition of the appearances by where the set-B institution comes from (sums to appearances)
    "P_baseline_unchanged_unreviewed": int((kb & (g["cid_B"] == g["rule_cid"]) & ~rev).sum()),
    "P_baseline_unchanged_reviewed": int((kb & (g["cid_B"] == g["rule_cid"]) & rev).sum()),
    "P_baseline_to_other_canonical": int((kb & (g["cid_B"] != g["rule_cid"]) & (g["cid_B"] != "")).sum()),
    "P_baseline_to_noreviewer": int((kb & (g["cid_B"] == "") & g["known_B"]).sum()),
    "P_baseline_to_unknown": int((kb & ~g["known_B"]).sum()),
    "P_label_canonical_high": int(
        (~kb & g["known_B"] & (g["cid_B"] != "") & (g["confidence"] == "high")).sum()
    ),
    "P_label_canonical_high_reviewed": int(
        (~kb & g["known_B"] & (g["cid_B"] != "") & (g["confidence"] == "high") & rev).sum()
    ),
    "P_label_canonical_medium": int(
        (~kb & g["known_B"] & (g["cid_B"] != "") & (g["confidence"] == "medium")).sum()
    ),
    "P_label_canonical_medium_reviewed": int(
        (~kb & g["known_B"] & (g["cid_B"] != "") & (g["confidence"] == "medium") & rev).sum()
    ),
    "P_label_canonical_other": int(
        (~kb & g["known_B"] & (g["cid_B"] != "") & ~g["confidence"].isin(["high", "medium"])).sum()
    ),
    "P_label_noreviewer": int((~kb & g["known_B"] & (g["cid_B"] == "")).sum()),
    "P_label_noreviewer_medium_unreviewed": int(
        (~kb & g["known_B"] & (g["cid_B"] == "") & (g["confidence"] == "medium") & ~rev).sum()
    ),
    "P_unknown_no_baseline": int((~kb & ~g["known_B"]).sum()),
    "reviewed_cases": int(sum(bool(v[2]) for v in verdict.values())),
    "reviewed_cases_without_baseline": int(x["Review_unknown"]["your_verdict"].notna().sum()),
    "reviewed_cases_with_baseline": int(x["Review_known"]["your_verdict"].notna().sum()),
}
Kc = F[F["stratum"] == "known_check"]
made = Kc["pick"] != "-1"
for c in ("high", "medium"):
    m = made & (Kc["confidence"] == c)
    comp[f"check_{c}_n"] = int(m.sum())
    comp[f"check_{c}_agree_%"] = round(100 * (Kc.loc[m, "pick_cid"] == Kc.loc[m, "truth_cid"]).mean(), 1)
comp["check_n"] = len(Kc)
pd.Series(comp, name="value").rename_axis("key").to_csv(D / "copi_labels_summary.csv")
L.to_parquet(D / "copi_labels_final.parquet", index=False)
L.to_csv(D / "copi_labels_final.csv", index=False)
(D / "copi_labels_final_summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
