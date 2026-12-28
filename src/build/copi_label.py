"""Label each co-PI's institution at an application's due date with a language model, choosing only among
candidates backed by evidence.

    uv run python -I src/build/copi_label.py prep  [--known]              # batches under work/copi/batches
    uv run python -I src/build/copi_label.py run   [--known] [--jobs 6]   # one `codex exec` per batch
    uv run python -I src/build/copi_label.py merge [--known]              # labels_*.csv and review_*.csv

Cases come from copi_evidence.py (work/copi/copi_cases.jsonl). Codex sees the person's name, the due
date and the numbered candidates with their evidence lines; it never sees the application, its organization or
any roster. A pick is kept only if it is an index of that case's list. Cases without candidates stay unknown
and are not sent."""

import json
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import WORK  # noqa: E402

D = WORK / "copi"
B = D / "batches"
SIZE = 40
MAX_CAND = 20
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["labels"],
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["case", "pick", "also", "confidence", "reason"],
                "properties": {
                    "case": {"type": "string"},
                    "pick": {"type": "integer"},
                    "also": {"type": "array", "items": {"type": "integer"}},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "reason": {"type": "string"},
                },
            },
        }
    },
}
PROMPT = """You are labeling where NIH co-principal investigators worked at the due date of a grant \
application.

Each case gives a person's name, the due date, and numbered candidate institutions with evidence:
- RePORTER lines: the person's own NIH awards as contact PI at that organization, with the notice dates. \
Strong evidence for the years around those dates.
- OpenAlex author lines: affiliations printed on the publications of an OpenAlex profile linked to the \
person, and the years they appear. Profiles sometimes merge two people or carry a wrong affiliation, so a \
single isolated year is weak evidence; a run of years is strong.
- OpenAlex works lines: papers that acknowledge the application's own grant, or that the person coauthored \
with the application's contact PI, list an author with the person's surname and first initial at that \
institution, with publication dates. They are precisely dated; a common surname can occasionally be another \
person.

For each case choose the candidate that was the person's employing institution at the due date.
Rules:
1. Choose only by candidate index from that case's list. Use only the evidence shown: no outside knowledge \
about the person, no browsing, no tools.
2. Prefer the institution whose evidence covers the due year, ideally with years on both sides of it.
3. Return pick = -1 when the evidence cannot place the person at the due date: nothing within about three \
years of it, or two unrelated institutions equally supported.
4. A university and its own hospital, school or center are often listed as separate candidates. Pick the \
one with the densest evidence around the due year; if a RePORTER line supports one of them, prefer it. Put \
other candidates that the person clearly also held at the due date (a concurrent appointment) in "also"; \
otherwise leave "also" empty.
5. confidence: high = one institution with continuous evidence spanning the due year; medium = evidence \
within two years on one side only, or a mild conflict; low = thin or conflicting evidence.
6. reason: at most 20 words naming the evidence used (source and years).

Return one label for every case, in the given order, with the case id copied exactly.

"""


def compact(c: dict) -> str:
    y = int(c["due"][:4])
    cands = c["candidates"]

    def strength(x):
        s = 0
        for e in x["evidence"]:
            if e.startswith("RePORTER"):
                s += 100
            elif e.startswith("OpenAlex works"):
                a, b = e.split("published ")[1].split(" to ")
                s += 50 if int(a[:4]) - 3 <= y <= int(b[:4]) + 2 else 5
            else:
                ys = [int(v) for v in e.split("years ")[1].split(", ")]
                s += sum(y - 3 <= v <= y + 1 for v in ys)
        return s

    keep = sorted(cands, key=strength, reverse=True)[:MAX_CAND]
    keep = sorted(keep, key=lambda x: x["i"])
    out = [f"CASE {c['case']} | person: {c['name'].replace('|', ' ')} | due date: {c['due']}"]
    for x in keep:
        out.append(f"  [{x['i']}] {x['label']}")
        for e in x["evidence"]:
            if e.startswith("OpenAlex author"):
                head, ys = e.split("years ")
                ys = [int(v) for v in ys.split(", ")]
                near = [v for v in ys if y - 6 <= v <= y + 2]
                e = (
                    head
                    + "years "
                    + ", ".join(map(str, near))
                    + (f" (+{len(ys) - len(near)} other years)" if len(ys) > len(near) else "")
                )
            out.append(f"      - {e}")
    if len(cands) > len(keep):
        out.append(f"  ({len(cands) - len(keep)} weaker candidates omitted)")
    return "\n".join(out)


def casefile(tag: str) -> Path:
    return D / ("copi_cases_known.jsonl" if tag == "known" else "copi_cases.jsonl")


def prep(tag: str) -> None:
    pilot = tag == "pilot"
    rows = [json.loads(line) for line in casefile(tag).open()]
    rows = [r for r in rows if r["candidates"]]
    if pilot:
        rng = random.Random(11)
        df = pd.DataFrame(
            {
                "k": range(len(rows)),
                "s": [r["stratum"] for r in rows],
                "oa": [r["n_oa_authors"] > 0 for r in rows],
            }
        )
        pick = []
        for (_s, oa), g in df[df["s"] != "known_check"].groupby(["s", "oa"]):
            pick += rng.sample(list(g["k"]), min(len(g), 14 if oa else 6))
        pick += rng.sample(list(df.loc[df["s"] == "known_check", "k"]), 100)
        rows = [rows[k] for k in sorted(pick)]
        rng.shuffle(rows)
    B.mkdir(parents=True, exist_ok=True)
    (D / "schema.json").write_text(json.dumps(SCHEMA))
    n = 0
    for j in range(0, len(rows), SIZE):
        chunk = rows[j : j + SIZE]
        (B / f"{tag}_{j // SIZE:04d}.txt").write_text(PROMPT + "\n\n".join(compact(c) for c in chunk) + "\n")
        (B / f"{tag}_{j // SIZE:04d}.ids").write_text("\n".join(c["case"] for c in chunk) + "\n")
        n += 1
    print(f"{tag}: {len(rows)} cases in {n} batches")


def run_one(p: Path) -> str:
    out = p.with_suffix(".json")
    if out.exists() and out.stat().st_size > 0:
        return f"{p.name} cached"
    cmd = [
        "codex",
        "exec",
        "--sandbox",
        "read-only",
        "--ephemeral",
        "--skip-git-repo-check",
        "-C",
        str(B),
        "-c",
        'model_reasoning_effort="medium"',
        "--output-schema",
        str(D / "schema.json"),
        "-o",
        str(out),
        "-",
    ]
    r = subprocess.run(cmd, input=p.read_text(), capture_output=True, text=True, timeout=1800)
    (p.with_suffix(".log")).write_text(r.stderr[-4000:])
    return f"{p.name} rc={r.returncode}"


def run(jobs: int, tag: str) -> None:
    todo = sorted(B.glob(f"{tag}_*.txt"))
    with ThreadPoolExecutor(jobs) as ex:
        for msg in ex.map(run_one, todo):
            print(msg, flush=True)


def squash(s: str) -> str:
    s = re.sub(r"[^A-Z0-9 ]", " ", (s or "").upper().replace("&", " AND "))
    s = re.sub(r"\s+", " ", s).strip()
    return s[4:] if s.startswith("THE ") else s


def cid_maps():
    """Name -> canonical institution (exact name of a member string, unique), and ROR -> canonical institution
    (unique)."""
    canon = json.loads((D / "canon.json").read_text())
    ror = json.loads((D / "ror_cache.json").read_text())
    by_name, by_ror = {}, {}
    for k, c in canon.items():
        by_name.setdefault(squash(k[2:].split(",")[0]), set()).add(c)
        v = ror.get(k[2:], {})
        if v.get("id") and v.get("chosen") and v.get("rule") == "ror":
            by_ror.setdefault(v["id"], set()).add(c)

    def one(d):
        return {k: next(iter(v)) for k, v in d.items() if len(v) == 1}

    return one(by_name), one(by_ror)


def remap(cand: dict, by_name: dict, by_ror: dict) -> str:
    """A candidate without a canonical institution: try its OpenAlex institution names, then their ROR ids."""
    if cand["cid"]:
        return cand["cid"]
    found = set()
    for e in cand["evidence"]:
        m = re.search(r"(?:\): | at )(.+?) \[(https://ror\.org/\w+|no ROR)\]", e)
        if m:
            c = by_name.get(squash(m.group(1))) or by_ror.get(m.group(2), "")
            if c:
                found.add(c)
    if not found:
        found = {by_name.get(squash(cand["label"]), "")} - {""}
    return next(iter(found)) if len(found) == 1 else ""


def campus_tools():
    """Institutions whose name or ROR id is shared by several canonical institutions (separate campuses), and
    each canonical institution's roster cities."""
    canon = json.loads((D / "canon.json").read_text())
    ror = json.loads((D / "ror_cache.json").read_text())
    bn, br, city = {}, {}, {}
    for k, c in canon.items():
        parts = [s.strip() for s in k[2:].split(",")]
        bn.setdefault(squash(parts[0]), set()).add(c)
        v = ror.get(k[2:], {})
        if v.get("id") and v.get("chosen") and v.get("rule") == "ror":
            br.setdefault(v["id"], set()).add(c)
        if k.startswith("R:") and len(parts) >= 3:
            city.setdefault(c, set()).update(squash(s) for s in parts[1:-1] if len(s) > 2)
    return {k: v for k, v in bn.items() if len(v) > 1}, {k: v for k, v in br.items() if len(v) > 1}, city


def campus(cand: dict, bn: dict, br: dict, city: dict, strings: list) -> tuple:
    """For a candidate whose institution has several campuses: the campus whose city the person's printed
    affiliations name."""
    opts = set()
    for e in cand["evidence"]:
        m = re.search(r"(?:\): | at )(.+?) \[(https://ror\.org/\w+|no ROR)\]", e)
        if m:
            opts |= bn.get(squash(m.group(1)), set()) | br.get(m.group(2), set())
    opts |= bn.get(squash(cand["label"]), set())
    if len(opts) < 2:
        return "", ""
    S = [" " + squash(s) + " " for s in strings]
    n = {c: sum(any(f" {x} " in s for x in city.get(c, ())) for s in S) for c in opts}
    top = max(n.values())
    win = [c for c, v in n.items() if v == top]
    return (win[0] if top > 0 and len(win) == 1 else ""), ";".join(sorted(opts))


def basis(cand: dict) -> str:
    """The strongest kind of evidence behind a picked candidate."""
    ev = cand["evidence"]
    if any(e.startswith("RePORTER") for e in ev):
        return "RePORTER"
    if any(e.startswith("OpenAlex author") for e in ev):
        return "anchored author"
    if any("acknowledging this application's own grant" in e for e in ev):
        return "grant papers"
    return "coauthor papers only"


def merge(tag: str) -> None:
    cases = {r["case"]: r for r in map(json.loads, casefile(tag).open())}
    by_name, by_ror = cid_maps()
    bn, br, city = campus_tools()
    ras = {}
    slim = D / ("copi_works_slim_known.parquet" if tag == "known" else "copi_works_slim.parquet")
    if slim.exists():
        w = pd.read_parquet(slim, columns=["tkey", "ras"])
        for k, v in zip(w["tkey"], w["ras"], strict=False):
            ras.setdefault(k, []).extend(list(v))
    for c in cases.values():
        strings = ras.get(f"{c['copi_id']}|{c['due']}", [])
        for x in c["candidates"]:
            x["cid_orig"] = x["cid"]
            x["cid"] = remap(x, by_name, by_ror)
            x["method"] = "candidate" if x["cid_orig"] else ("name or ROR" if x["cid"] else "")
            x["campus_options"] = ""
            if not x["cid"]:
                got, opts = campus(x, bn, br, city, strings)
                x["campus_options"] = opts
                if got:
                    x["cid"], x["method"] = got, "campus by printed city"
    labs, bad = [], []
    for p in sorted(B.glob(f"{tag}_*.ids")):
        ids = p.read_text().split()
        j = p.with_suffix(".json")
        got = (
            {x["case"]: x for x in json.loads(j.read_text())["labels"]}
            if j.exists() and j.stat().st_size
            else {}
        )
        for cid in ids:
            x = got.get(cid)
            c = cases[cid]
            n = len(c["candidates"])
            if x is None or not (-1 <= x["pick"] < n) or any(not (0 <= a < n) for a in x["also"]):
                bad.append(cid)
                continue
            pk = c["candidates"][x["pick"]] if x["pick"] >= 0 else None
            rp = c["candidates"][c["rule_pick"]] if c["rule_pick"] >= 0 else None
            labs.append(
                {
                    "case": cid,
                    "stratum": c["stratum"],
                    "copi_id": c["copi_id"],
                    "name": c["name"].replace("|", " "),
                    "due": c["due"],
                    "pick": x["pick"],
                    "pick_label": pk["label"] if pk else "",
                    "pick_cid": pk["cid"] if pk else "",
                    "map_method": pk["method"] if pk else "",
                    "campus_options": pk["campus_options"] if pk else "",
                    "evidence_basis": basis(pk) if pk else "",
                    "also_cids": ";".join(sorted({c["candidates"][a]["cid"] for a in x["also"]} - {""})),
                    "confidence": x["confidence"],
                    "reason": x["reason"],
                    "rule_label": rp["label"] if rp else "",
                    "rule_cid": rp["cid"] if rp else "",
                    "truth_cid": c["check_truth"],
                    "rule_akey": c.get("rule_akey", ""),
                    "rule_notice": c.get("rule_notice", ""),
                    "n_candidates": n,
                    "evidence": " || ".join(
                        f"[{k['i']}] {k['label']}: " + " | ".join(k["evidence"]) for k in c["candidates"]
                    )[:6000],
                }
            )
    L = pd.DataFrame(labs)
    L.to_csv(D / f"labels_{tag}.csv", index=False)
    print(f"{tag}: labeled {len(L)}, invalid or missing {len(bad)} {bad[:10]}")
    if tag == "known":
        return merge_known(L)
    K = L[L["stratum"] == "known_check"]
    if len(K):
        made = K["pick"] >= 0
        hit = made & (K["pick_cid"] == K["truth_cid"])
        print(
            f"known check {len(K)}: pick made {made.mean():.3f}, correct when made "
            f"{hit.sum() / max(made.sum(), 1):.3f}; "
            f"by confidence: "
            + ", ".join(
                f"{c} {int((K['confidence'] == c).sum())} "
                f"({(hit & K['confidence'].eq(c)).sum() / max((made & K['confidence'].eq(c)).sum(), 1):.3f})"
                for c in ("high", "medium", "low")
            )
        )
        print(
            f"rule baseline on known check: made {(K['rule_label'] != '').mean():.3f}, correct when made "
            f"{(K['rule_cid'] == K['truth_cid'])[K['rule_label'] != ''].mean():.3f}"
        )
    U = L[L["stratum"] != "known_check"]
    print(
        U.groupby("stratum")
        .agg(
            n=("case", "size"),
            picked=("pick", lambda s: (s >= 0).mean()),
            canonical=("pick_cid", lambda s: (s != "").mean()),
            high=("confidence", lambda s: (s == "high").mean()),
        )
        .round(3)
        .to_string()
    )
    both = U[(U["pick"] >= 0) & (U["rule_label"] != "")]
    print(
        f"agreement with rule pick where both made: {(both['pick_label'] == both['rule_label']).mean():.3f} "
        f"({len(both)})"
    )
    # review file for the author: only labels that land on a canonical institution can change a number
    R = U.copy()
    R["agree_rule"] = (R["rule_label"] == "") | (R["rule_label"] == R["pick_label"])
    canon = R["pick_cid"] != ""
    R["priority"] = 4
    R.loc[canon & ~R["agree_rule"] & (R["confidence"] == "high"), "priority"] = 2
    R.loc[canon & (R["confidence"] == "medium"), "priority"] = (
        1  # low-confidence picks count as unknown and need no review
    )
    # spot check where the known-case check cannot reach: people who were never contact PIs, half of them
    # known from papers with the contact PI only
    pool = R[
        canon & (R["priority"] == 4) & (R["stratum"] == "never_contact_PI") & (R["confidence"] == "high")
    ]
    co = pool[pool["evidence_basis"] == "coauthor papers only"]
    spot = list(co.sample(min(50, len(co)), random_state=5).index)
    spot += list(pool.drop(spot).sample(100 - len(spot), random_state=5).index)
    R.loc[spot, "priority"] = 3
    print(
        "evidence basis of canonical picks:",
        R.loc[canon, "evidence_basis"].value_counts().to_dict(),
        "| never contact PI:",
        R.loc[canon & (R["stratum"] == "never_contact_PI"), "evidence_basis"].value_counts().to_dict(),
    )
    R["your_verdict"] = ""
    R.loc[(R["pick_cid"] == "") & (R["campus_options"] != "") & (R["confidence"] != "low"), "priority"] = 1
    print(
        "picked, campus unresolved:",
        int(((R["pick_cid"] == "") & (R["campus_options"] != "")).sum()),
        "| map methods:",
        R.loc[R["pick"] >= 0, "map_method"].value_counts().to_dict(),
    )
    cols = [
        "priority",
        "case",
        "name",
        "due",
        "pick_label",
        "pick_cid",
        "map_method",
        "campus_options",
        "evidence_basis",
        "confidence",
        "reason",
        "rule_label",
        "agree_rule",
        "also_cids",
        "stratum",
        "n_candidates",
        "evidence",
        "your_verdict",
    ]
    R.sort_values(["priority", "confidence", "case"])[cols].to_csv(
        D / f"review_{tag}.csv", index=False, encoding="utf-8-sig"
    )
    print("review priorities:", R["priority"].value_counts().sort_index().to_dict())


def merge_known(L: pd.DataFrame) -> None:
    """Appearances that already had an institution (the rule: latest contact-PI award within five years before
    the due date). Every row gets a category and a default action; disagreements go to review."""
    L = L.copy()
    pick = L["pick"] >= 0
    sure = pick & L["confidence"].isin(["high", "medium"])
    same = L["pick_cid"] == L["truth_cid"]
    camp = (L["pick_cid"] == "") & L.apply(lambda r: r["truth_cid"] in r["campus_options"].split(";"), axis=1)
    dual = L.apply(lambda r: r["truth_cid"] in r["also_cids"].split(";"), axis=1)
    L["category"] = "agree"
    L.loc[~same & ~sure, "category"] = "no decision"
    L.loc[sure & ~same & camp, "category"] = "agree (campus)"
    L.loc[sure & ~same & ~camp & dual, "category"] = "dual: rule institution also held"
    L.loc[sure & ~same & ~camp & ~dual & (L["pick_cid"] != ""), "category"] = "other reviewer institution"
    L.loc[sure & ~same & ~camp & ~dual & (L["pick_cid"] == ""), "category"] = "institution with no reviewer"
    # two canonical ids that share a ROR id: campuses, components or one institution split in the map
    canon = json.loads((D / "canon.json").read_text())
    ror = json.loads((D / "ror_cache.json").read_text())
    rc = {}
    for k, c in canon.items():
        r = ror.get(k[2:], {}).get("id", "")
        if r:
            rc.setdefault(r, set()).add(c)
    sib = {(a, b) for s in rc.values() for a in s for b in s if a != b}
    is_sib = pd.Series(
        [(p_, q_) in sib for p_, q_ in zip(L["pick_cid"], L["truth_cid"], strict=False)], index=L.index
    )
    L.loc[(L["category"] == "other reviewer institution") & is_sib, "category"] = "sibling id (shares a ROR)"
    review = L["category"].isin(
        [
            "dual: rule institution also held",
            "other reviewer institution",
            "institution with no reviewer",
            "sibling id (shares a ROR)",
        ]
    )
    L["default_action"] = "keep rule"
    L.loc[
        review
        & (L["confidence"] == "high")
        & ~L["category"].isin(["dual: rule institution also held", "sibling id (shares a ROR)"]),
        "default_action",
    ] = "use Codex"
    L["priority"] = 0
    L.loc[review & (L["confidence"] == "high"), "priority"] = 1
    L.loc[review & (L["confidence"] == "medium"), "priority"] = 2
    L.loc[
        L["category"].isin(["dual: rule institution also held", "sibling id (shares a ROR)"]), "priority"
    ] = 3
    L["your_verdict"] = ""
    L.to_csv(D / "labels_known.csv", index=False)
    print(L["category"].value_counts().to_string())
    print(pd.crosstab(L["category"], L["confidence"]).to_string())
    cols = [
        "priority",
        "case",
        "name",
        "due",
        "category",
        "default_action",
        "rule_akey",
        "rule_notice",
        "truth_cid",
        "pick_label",
        "pick_cid",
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
    L[review].sort_values(["priority", "case"])[cols].to_csv(
        D / "review_known.csv", index=False, encoding="utf-8-sig"
    )
    print(
        "review rows",
        int(review.sum()),
        "| by priority",
        L.loc[review, "priority"].value_counts().sort_index().to_dict(),
    )


if __name__ == "__main__":
    cmd = sys.argv[1]
    tag = "pilot" if "--pilot" in sys.argv else ("known" if "--known" in sys.argv else "full")
    if cmd == "prep":
        prep(tag)
    elif cmd == "run":
        run(int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 6, tag)
    elif cmd == "merge":
        merge(tag)
