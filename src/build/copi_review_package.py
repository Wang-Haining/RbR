"""Build the co-PI institution review package: one workbook with the rules, a summary, both review sheets and
the checks.

    uv run python -I src/build/copi_review_package.py   ->  work/copi/copi_institution_review_package.xlsx

Inputs (work/copi): labels_full.csv and review_full.csv (appearances without an institution),
labels_known.csv (appearances that had one, re-checked), copi_gap.parquet, canon.json.
"""

import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import WORK  # noqa: E402

D = WORK / "copi"
canon = json.loads((D / "canon.json").read_text())
cn = {}
for k, c in canon.items():
    if k.startswith("A:") or c not in cn:
        cn[c] = k[2:]


def name(s):
    return s.map(lambda c: cn.get(c, "")) if isinstance(s, pd.Series) else cn.get(s, "")


# ---------------- appearances without an institution
F = pd.read_csv(D / "labels_full.csv", dtype=str).fillna("")
RF = pd.read_csv(D / "review_full.csv", dtype=str, encoding="utf-8-sig").fillna("")
RF["priority"] = RF["priority"].astype(int)
sure = RF["confidence"].isin(["high", "medium"]) & (RF["pick_label"] != "")
RF["default_action"] = "unknown"
RF.loc[sure & ((RF["pick_cid"] != "") | (RF["campus_options"] == "")), "default_action"] = "use Codex"
RF.insert(5, "default_action", RF.pop("default_action"))
RF.insert(7, "canonical_name", name(RF["pick_cid"]))
RF = RF.sort_values(["priority", "confidence", "case"])
U = F[F["stratum"] != "known_check"]
K = F[F["stratum"] == "known_check"].copy()
K["truth_name"], K["pick_name"] = name(K["truth_cid"]), name(K["pick_cid"])
K["agree"] = K["pick_cid"] == K["truth_cid"]
made = K["pick"] != "-1"


def acc(m):
    return f"{int(m.sum())} labels, {100 * K.loc[m, 'agree'].mean():.1f}% agree with the baseline rule"


hi, me = made & (K["confidence"] == "high"), made & (K["confidence"] == "medium")
ah = hi & (K["evidence_basis"] == "anchored author")

# ---------------- appearances that had an institution
KN = pd.read_csv(D / "labels_known.csv", dtype=str).fillna("")
KN["priority"] = KN["priority"].astype(int)
KN.insert(KN.columns.get_loc("truth_cid") + 1, "rule_name", name(KN["truth_cid"]))
KN.insert(KN.columns.get_loc("pick_cid") + 1, "pick_name", name(KN["pick_cid"]))
RK = KN[KN["priority"] > 0].sort_values(["priority", "case"])
RK = RK[
    [
        "priority",
        "case",
        "name",
        "due",
        "category",
        "default_action",
        "rule_akey",
        "rule_notice",
        "truth_cid",
        "rule_name",
        "pick_label",
        "pick_cid",
        "pick_name",
        "map_method",
        "evidence_basis",
        "confidence",
        "reason",
        "also_cids",
        "campus_options",
        "n_candidates",
        "evidence",
        "your_verdict",
    ]
]

# ---------------- names under which the works evidence matched the person (surname + first initial)
wn = {}
for f in ("copi_works_slim.parquet", "copi_works_slim_known.parquet"):
    if (D / f).exists():
        w = pd.read_parquet(D / f, columns=["tkey", "dn"]).dropna()
        for k, s in w.groupby("tkey")["dn"]:
            wn.setdefault(k, set()).update(s)
cid2pid = dict(zip(F["case"], F["copi_id"], strict=False)) | dict(
    zip(KN["case"], KN["copi_id"], strict=False)
)


def works_names(df):
    return [
        " / ".join(sorted(wn.get(f"{cid2pid.get(c, '')}|{d}", set()))[:6])
        for c, d in zip(df["case"], df["due"], strict=False)
    ]


RF.insert(RF.columns.get_loc("evidence_basis") + 1, "works_author_names", works_names(RF))
RK.insert(RK.columns.get_loc("evidence_basis") + 1, "works_author_names", works_names(RK))

# ---------------- coverage
g = pd.read_parquet(D / "copi_gap.parquet")
g["due"] = pd.to_datetime(g["due"]).dt.strftime("%Y-%m-%d")
u2 = U.assign(copi_id=U["copi_id"].astype(int))
a = g.merge(u2[["copi_id", "due", "pick", "confidence"]], on=["copi_id", "due"], how="left")
unk = a[a["cat"] != "known"]
n_all, n_k0 = len(a), int((a["cat"] == "known").sum())
lab_h = ((unk["confidence"] == "high") & (unk["pick"].fillna("-1") != "-1")).sum()
lab_hm = (unk["confidence"].isin(["high", "medium"]) & (unk["pick"].fillna("-1") != "-1")).sum()
cat = KN["category"].value_counts()
n_cases = len(unk.drop_duplicates(["copi_id", "due"]))
rows_stat = (
    [
        ("co-PI appearances", f"{n_all:,}"),
        ("with a baseline institution", f"{n_k0:,} ({100 * n_k0 / n_all:.1f}%)"),
        (
            "without a baseline institution",
            f"{n_all - n_k0:,}, forming {n_cases:,} co-PI x due date cases, of which {len(U):,} were "
            "labelled",
        ),
        ("coverage after labelling, high confidence only", f"{100 * (n_k0 + lab_h) / n_all:.1f}%"),
        ("coverage after labelling, high + medium confidence", f"{100 * (n_k0 + lab_hm) / n_all:.1f}%"),
        ("check (300 recent contact PIs, in-window RePORTER records hidden): high", acc(hi)),
        ("check: medium", acc(me)),
        ("check: high, evidence basis anchored author", acc(ah)),
        ("cases with a baseline institution, re-labelled", f"{len(KN):,}"),
    ]
    + [(f"re-labelled cases: {k}", f"{v:,}") for k, v in cat.items()]
    + [
        ("rows to review in Review_unknown (priority 1-3)", f"{int((RF['priority'] <= 3).sum()):,}"),
        ("rows to review in Review_known (priority 1-3)", f"{len(RK):,}"),
    ]
)
stat = pd.DataFrame(rows_stat, columns=["item", "value"])


def yrs(d):
    return ((pd.to_datetime(d["due"]) - pd.to_datetime(d["rule_notice"] + "-01")).dt.days / 365).median()


oth = KN[KN["category"] == "other reviewer institution"]
mover = (
    f"mostly moves: across these {len(oth)} rows the median time from the notice of the baseline rule's "
    "award to the due date "
    f"is {yrs(oth):.1f} years, against {yrs(KN[KN['category'] == 'agree']):.1f} years where the label agrees "
    "with the rule"
)
HEADS = (
    "1. What this is",
    "2. Review codes",
    "3. Which rows to review",
    "4. How the labels are used",
    "5. How to read the check",
)
rules = pd.DataFrame(
    {
        "Rules": [
            HEADS[0],
            "A co-PI's institution determines which standing reviewers the NIH institution clause flags for "
            "an application. The baseline rule "
            "assigns a co-PI the institution of their most recent RePORTER award as contact PI noticed "
            "within five years before the "
            "application's due date; without such an award the institution is unknown. The rule assigns an "
            "institution to about half of co-PI "
            "appearances, and it keeps a co-PI who has moved at the institution of the older award.",
            "Each co-PI was labelled with one primary institution per due date by a large language model "
            "(OpenAI Codex CLI, model "
            'gpt-6.2-astra, medium reasoning effort; "Codex" below). Codex chooses one institution from a '
            "closed set of candidates that have "
            "evidence, or none, and sees neither the applicant organization nor the reviewer roster. "
            "Evidence comes from four sources: the "
            "person's RePORTER awards as contact PI; OpenAlex author profiles anchored to those awards "
            "through grant acknowledgements "
            "(institutions and years); author affiliations on papers that acknowledge the application's own "
            "grant number; and author "
            "affiliations on papers coauthored with the application's contact PI. The last two sources match "
            "the person by surname and first "
            "initial; works_author_names shows the names that matched.",
            "",
            HEADS[1] + " (column your_verdict)",
            "blank = apply default_action.",
            "ok = accept the Codex label.",
            "rule = keep the baseline rule's institution (Review_known only).",
            "x = treat as unknown (the co-PI triggers no institution flag at this due date).",
            "other text = the correct institution, as a name or a canonical id (I0xxxx; see canonical_name, "
            "pick_name, rule_name).",
            "default_action: use Codex = accept the Codex label; keep rule = keep the baseline rule's "
            "institution; unknown = treat as unknown.",
            "",
            HEADS[2] + " (column priority)",
            "Review_unknown (appearances without a baseline institution): 1 = medium-confidence labels that "
            "map to a canonical institution, and "
            "multi-campus institutions whose campus could not be resolved; 2 = high-confidence labels that "
            "differ from a simple rule (rule_label: "
            "the OpenAlex institution in the due year or the year before, or a contact-PI award within three "
            "years); 3 = a sample of 100 "
            "high-confidence labels for people who were never a contact PI, half of them supported only by "
            "coauthored papers; 4 = the rest, not "
            "reviewed.",
            "Review_known (appearances with a baseline institution where the label differs): 1 = "
            "high-confidence label at another institution "
            "(default: use Codex); 2 = medium-confidence label at another institution (default: keep rule); "
            "3 = dual appointment, or two "
            "canonical ids that share a ROR (default: keep rule).",
            "category in Review_known: other reviewer institution = the label is another institution with "
            "standing reviewers (" + mover + "); "
            "institution with no reviewer = the label is an institution with no standing reviewer, so "
            "accepting it means the co-PI triggers no "
            "flag; dual = the label names a different primary institution and lists the baseline institution "
            "as a concurrent appointment; "
            "sibling id (shares a ROR) = the two canonical ids share one ROR: separate campuses, a "
            "component, or one institution held under two "
            "ids (for example Fred Hutchinson Cancer Center before and after its 2023 name change).",
            "",
            HEADS[3],
            "1. Each co-PI has one primary institution per due date. A second institution (also_cids) does "
            "not enter the main analysis.",
            "2. Appearances without a baseline institution take your_verdict, or default_action when it is "
            "blank. Low-confidence labels and "
            "appearances without a label are unknown and are not reviewed.",
            "3. Appearances with a baseline institution keep it when the label agrees, when Codex gives no "
            "label, or when the label has low "
            "confidence; otherwise they take your_verdict, or default_action when it is blank.",
            "4. Only an institution that maps to a canonical id can change a flag. A label at an institution "
            "with no standing reviewer means "
            "the co-PI triggers no flag.",
            "5. A multi-campus institution is resolved to a campus by the city printed in paper "
            "affiliations; an unresolved one is unknown unless "
            "the reviewer names the campus.",
            "6. Sibling institutions in the canonical map (Vanderbilt University and Vanderbilt University "
            "Medical Center, the Mayo Clinic "
            "campuses, Harvard University and the Harvard T.H. Chan School of Public Health) stay separate, "
            "as in the institution definition "
            "used throughout.",
            "7. Main analysis: high-confidence labels plus reviewed medium-confidence labels. Sensitivity "
            "analysis: high-confidence labels only.",
            "",
            HEADS[4],
            "The check uses 300 people who were recently contact PIs. Their RePORTER records within five "
            "years before the due date were hidden, "
            "Codex labelled them from the remaining evidence, and the label was compared with the baseline "
            "rule. The check therefore measures "
            "agreement with the baseline rule, which is not the same as correctness: on the evidence shown, "
            "some disagreements are moves the "
            "rule has not caught up with, dual appointments, or one institution held under two canonical "
            "ids.",
            "People who were never a contact PI are outside the check. Their most common evidence is an "
            "anchored OpenAlex author profile; "
            "Summary gives the agreement of high-confidence labels with that evidence basis. Labels "
            "supported only by papers that acknowledge "
            "the grant or are coauthored with the contact PI are covered by the priority-3 sample.",
        ]
    }
)

out = D / "copi_institution_review_package.xlsx"
KA = KN[
    [
        "case",
        "name",
        "due",
        "category",
        "default_action",
        "rule_name",
        "pick_label",
        "pick_name",
        "confidence",
        "evidence_basis",
        "reason",
    ]
]
KC = K[
    [
        "case",
        "name",
        "due",
        "pick_label",
        "pick_cid",
        "pick_name",
        "truth_cid",
        "truth_name",
        "agree",
        "evidence_basis",
        "confidence",
        "reason",
        "also_cids",
        "evidence",
    ]
]
with pd.ExcelWriter(out, engine="openpyxl") as xw:
    rules.to_excel(xw, sheet_name="Rules", index=False)
    stat.to_excel(xw, sheet_name="Summary", index=False)
    RF.to_excel(xw, sheet_name="Review_unknown", index=False)
    RK.to_excel(xw, sheet_name="Review_known", index=False)
    KC.to_excel(xw, sheet_name="Check_300", index=False)
    KA.to_excel(xw, sheet_name="Known_all", index=False)
wb = load_workbook(out)
ws = wb["Rules"]
ws.column_dimensions["A"].width = 150
for row in ws.iter_rows(min_row=2):
    c = row[0]
    c.alignment = Alignment(wrap_text=True, vertical="top")
    if c.value and c.value.startswith(HEADS):
        c.font = Font(bold=True, size=12)
ws = wb["Summary"]
ws.column_dimensions["A"].width = 60
ws.column_dimensions["B"].width = 70
widths = {
    "evidence": 90,
    "reason": 45,
    "pick_label": 30,
    "canonical_name": 30,
    "pick_name": 30,
    "rule_name": 30,
    "truth_name": 30,
    "rule_akey": 30,
    "rule_label": 26,
    "name": 22,
    "category": 24,
    "default_action": 14,
    "evidence_basis": 18,
    "campus_options": 16,
    "map_method": 16,
    "your_verdict": 22,
    "works_author_names": 30,
}
for sh in ("Review_unknown", "Review_known", "Check_300", "Known_all"):
    ws = wb[sh]
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="FFF2CC" if cell.value == "your_verdict" else "DDE6F0")
        ws.column_dimensions[cell.column_letter].width = widths.get(cell.value, 12)
wb.save(out)
print(out)
print(stat.to_string(index=False))
