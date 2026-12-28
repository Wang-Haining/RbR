"""Evidence for the institution of each co-PI at an application's due date, where app_inst.py found none.

Candidates come from two sources, never from the application itself:
  RePORTER  the person's own awards as contact PI (in/pi_org.parquet), any date, by organization;
  OpenAlex  affiliations with years of OpenAlex authors linked to the person through works that acknowledge
            the person's own award ("anchored" links in in/pi_oa.csv); name-and-institution links are left out
            because they were matched on the award's organization, which for a co-PI is the contact PI's.
            Works (out/copi_works, from copi_works_scan.py): affiliations printed on papers that acknowledge
            the application's own grant or that the person coauthored with the contact PI, under the person's
            surname and initial.
Each candidate carries its canonical institution (in/canon.json; else the ROR id of the string, mapped to the
one canonical institution that holds it). A known-case sample, with the in-window contact-PI awards hidden,
checks the labels. Writes out/copi_cases.jsonl (cases for labeling) and out/copi_cases_summary.txt.

    uv run python -I src/build/copi_evidence.py          # appearances without an institution, and 300 known cases
    uv run python -I src/build/copi_evidence.py known    # every appearance that has one, to check the rule
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import IN, OUT  # noqa: E402

CANON = json.loads((IN / "canon.json").read_text())
ROR = {}
for f in sorted((IN).glob("ror_cache*.json")):
    ROR.update(json.loads(f.read_text()))


def ror_of(key: str) -> str:
    v = ROR.get(key, {})
    return v.get("id", "") if v.get("chosen") and v.get("rule") == "ror" else ""


r2c = defaultdict(set)
names = defaultdict(list)
names_of = names
for k, c in CANON.items():
    s = k[2:]
    if ror_of(s):
        r2c[ror_of(s)].add(c)
    names[c].append(k)
R2C = {r: next(iter(c)) for r, c in r2c.items() if len(c) == 1}
# a ROR id held by several canonical institutions goes to the one with a member string named as the ROR record
rname = {v["id"]: v.get("name", "") for v in ROR.values() if v.get("id")}


def squash(s):
    return re.sub(r"[^A-Z0-9 ]", "", s.upper()).replace(" THE ", " ").strip()


for r, cs in r2c.items():
    if len(cs) > 1:
        exact = [
            c for c in cs if any(squash(k[2:].split(",")[0]) == squash(rname.get(r, "")) for k in names_of[c])
        ]
        if len(exact) == 1:
            R2C[r] = exact[0]
po = pd.read_parquet(IN / "pi_org.parquet")
po["akey"] = (po["org"].fillna("") + ", " + po["org_state"].fillna("")).str.strip(", ")
po["when"] = pd.to_datetime(po["notice"], errors="coerce").fillna(
    pd.to_datetime((po["fy"] - 1).astype(str) + "-10-01")
)
ak = pd.Series(po["akey"].unique())
akc = {k: CANON.get("A:" + k, "") or R2C.get(ror_of(k), "") for k in ak}
cname = {}
for c, ks in names.items():
    a = [k[2:] for k in ks if k.startswith("A:")]
    cname[c] = max(a, key=lambda k: (po["akey"] == k).sum()) if a else ks[0][2:]
po["cid"] = po["akey"].map(akc)
by_pi = {k: v.sort_values("when") for k, v in po.groupby("pi_id")}
links = pd.read_csv(IN / "pi_oa.csv", dtype={"oa_id": str})
anch = links[links["source"] == "anchored"].groupby("pi_id")["oa_id"].agg(list).to_dict()
au = pd.read_parquet(OUT / "pi_authors.parquet")
au["cid"] = au["inst_ror"].fillna("").map(lambda r: R2C.get(r, ""))
by_au = {k: v for k, v in au.groupby("author_id")}

KNOWN = sys.argv[1:] == ["known"]
WD = OUT / ("copi_works_known" if KNOWN else "copi_works")
WK = {}
if WD.exists():
    wk = pd.concat([pd.read_parquet(f) for f in sorted(WD.glob("part_*.parquet"))], ignore_index=True)
    wk = wk.drop_duplicates(["tkey", "route", "wid"])
    WK = {k: v for k, v in wk.groupby("tkey")}
    print(
        "works hits",
        len(wk),
        "| cases with a hit",
        len(WK),
        "| by route",
        wk["route"].value_counts().to_dict(),
    )

gap = pd.read_parquet(OUT / "copi_gap.parquet")
gap["due"] = pd.to_datetime(gap["due"])
unk = gap[gap["cat"] != "known"].copy()
known = gap[gap["cat"] == "known"].sample(300, random_state=7).copy()
truth = {}
for t in known.itertuples():
    v = by_pi[t.copi_id]
    w = v[
        (v["when"] < t.due)
        & (v["when"] >= t.due - pd.Timedelta(days=5 * 365))
        & v["akey"].map(lambda k: CANON.get("A:" + k, "") != "")
    ]
    truth[(t.copi_id, t.due)] = CANON.get("A:" + w.iloc[-1]["akey"], "")


def case(pid: int, nm: str, due: pd.Timestamp, hide_window: bool) -> dict:
    Y = due.year
    cands = {}

    def add(key, label, cid, line):
        c = cands.setdefault(key, {"label": label, "cid": cid, "evidence": []})
        c["evidence"].append(line)

    v = by_pi.get(pid)
    if v is not None:
        if hide_window:
            v = v[~((v["when"] < due) & (v["when"] >= due - pd.Timedelta(days=5 * 365)))]
        for k, g in v.groupby("akey"):
            c = g["cid"].iloc[0]
            add(
                ("c", c) if c else ("s", k),
                cname.get(c, k) if c else k,
                c,
                f"RePORTER: contact PI on {len(g)} award(s) at {k}, notices {g['when'].min():%Y-%m} to "
                f"{g['when'].max():%Y-%m}",
            )
    nau = 0
    for oid in anch.get(pid, []):
        g = by_au.get(oid)
        if g is None:
            continue
        nau += 1
        for row in g.itertuples():
            ys = sorted(int(y) for y in (row.years if row.years is not None else []))
            if not any(Y - 6 <= y <= Y + 2 for y in ys):
                continue
            c = row.cid
            add(
                ("c", c) if c else ("r", row.inst_ror or row.inst_name),
                cname.get(c, row.inst_name) if c else row.inst_name,
                c,
                f"OpenAlex author {oid} ({row.display_name}, {row.works_count} works): {row.inst_name} "
                f"[{row.inst_ror or 'no ROR'}], years {', '.join(map(str, ys))}",
            )
    hits = WK.get(f"{pid}|{due:%Y-%m-%d}")
    if hits is not None:
        agg = defaultdict(list)
        for h in hits.itertuples():
            for ins in h.insts if h.insts is not None else []:
                r = ins.get("ror") or ""
                c = R2C.get(r, "")
                key = ("c", c) if c else ("r", r or ins.get("display_name") or "")
                agg[(key, h.route, ins.get("display_name"), r)].append(pd.Timestamp(h.pd))
        what = {
            "grant": "paper(s) acknowledging this application's own grant",
            "coauthor": "paper(s) coauthored with the application's contact PI",
        }
        for (key, route, nm_, r), ds in agg.items():
            c = key[1] if key[0] == "c" else ""
            add(
                key,
                cname.get(c, nm_) if c else nm_,
                c,
                f"OpenAlex works: {len(ds)} {what[route]} list the person at {nm_} [{r or 'no ROR'}], "
                f"published {min(ds):%Y-%m} to {max(ds):%Y-%m}",
            )
    out = [{"i": j, **c} for j, c in enumerate(cands.values())]
    return {"copi_id": int(pid), "name": nm, "due": f"{due:%Y-%m-%d}", "n_oa_authors": nau, "candidates": out}


def rule_pick(cs: dict) -> int:
    """Baseline: an OpenAlex affiliation in the due year or the year before; else a contact-PI award within 3
    years."""
    Y = int(cs["due"][:4])
    best = []
    for c in cs["candidates"]:
        sc = 0
        for e in c["evidence"]:
            if e.startswith("OpenAlex works"):
                a, b = e.split("published ")[1].split(" to ")
                if int(a[:4]) - 2 <= Y <= int(b[:4]) + 2:
                    sc = max(sc, 3)
            elif e.startswith("OpenAlex"):
                ys = [int(y) for y in e.split("years ")[1].split(", ")]
                sc = max(sc, 3 if (Y in ys or Y - 1 in ys) else 0)
            else:
                a, b = e.split("notices ")[1].split(" to ")
                lo, hi = int(a[:4]), int(b[:4])
                if lo - 3 <= Y <= hi + 3:
                    sc = max(sc, 2)
        best.append(sc)
    if not best or max(best) == 0 or best.count(max(best)) > 1:
        return -1
    return best.index(max(best))


if KNOWN:
    allk = gap[gap["cat"] == "known"]
    rows, seen = [], set()
    for t in allk.itertuples():
        key = (t.copi_id, t.due)
        if key in seen:
            continue
        seen.add(key)
        v = by_pi[t.copi_id]
        w = v[
            (v["when"] < t.due)
            & (v["when"] >= t.due - pd.Timedelta(days=5 * 365))
            & v["akey"].map(lambda k: CANON.get("A:" + k, "") != "")
        ]
        cs = case(t.copi_id, t.copi_name, t.due, False)
        cs.update(
            {
                "case": f"C{len(rows):05d}",
                "stratum": "known_recheck",
                "check_truth": CANON.get("A:" + w.iloc[-1]["akey"], ""),
                "rule_akey": w.iloc[-1]["akey"],
                "rule_notice": f"{w.iloc[-1]['when']:%Y-%m}",
            }
        )
        cs["rule_pick"] = rule_pick(cs)
        rows.append(cs)
    with open(OUT / "copi_cases_known.jsonl", "w") as f:
        for cs in rows:
            f.write(json.dumps(cs, ensure_ascii=False) + "\n")
    n_w = np.mean(
        [any(e.startswith("OpenAlex works") for x in c["candidates"] for e in x["evidence"]) for c in rows]
    )
    msg = (
        f"known appearances {len(allk)} -> cases {len(rows)} | persons {allk['copi_id'].nunique()} | with "
        f"works evidence {n_w:.3f} | "
        "rule institution among candidates "
        f"{np.mean([any(x['cid'] == c['check_truth'] for x in c['candidates']) for c in rows]):.3f} | "
        f"candidates per case median {np.median([len(c['candidates']) for c in rows]):.0f}"
    )
    (OUT / "copi_cases_known_summary.txt").write_text(msg + "\n")
    print(msg)
    sys.exit(0)

rows, seen = [], set()
for t in unk.itertuples():
    key = (t.copi_id, t.due)
    if key in seen:
        continue
    seen.add(key)
    cs = case(t.copi_id, t.copi_name, t.due, False)
    cs.update({"case": f"U{len(rows):05d}", "stratum": t.cat, "check_truth": ""})
    rows.append(cs)
for t in known.itertuples():
    cs = case(t.copi_id, t.copi_name, t.due, True)
    cs.update(
        {"case": f"K{len(rows):05d}", "stratum": "known_check", "check_truth": truth[(t.copi_id, t.due)]}
    )
    rows.append(cs)
for cs in rows:
    cs["rule_pick"] = rule_pick(cs)
with open(OUT / "copi_cases.jsonl", "w") as f:
    for cs in rows:
        f.write(json.dumps(cs, ensure_ascii=False) + "\n")
D = pd.DataFrame(
    [
        {
            "case": c["case"],
            "stratum": c["stratum"],
            "n_cand": len(c["candidates"]),
            "n_canon": sum(bool(x["cid"]) for x in c["candidates"]),
            "oa": c["n_oa_authors"] > 0,
            "rule": c["rule_pick"],
            "works": any(e.startswith("OpenAlex works") for x in c["candidates"] for e in x["evidence"]),
        }
        for c in rows
    ]
)
D["rule_canon"] = [c["rule_pick"] >= 0 and bool(c["candidates"][c["rule_pick"]]["cid"]) for c in rows]
U = D[D["stratum"] != "known_check"]
lines = [
    f"ROR ids mapping to one canonical institution {len(R2C)} (held by several: "
    f"{sum(len(c) > 1 for c in r2c.values())}, of which resolved by exact name "
    f"{sum(len(c) > 1 and r in R2C for r, c in r2c.items())}) | OpenAlex affiliation rows on a canonical "
    f"institution {(au['cid'] != '').mean():.3f}",
    f"unknown appearances {len(unk)} -> cases (co-PI x due date) {len(U)} | persons "
    f"{unk['copi_id'].nunique()}",
    f"cases with no candidate {(U['n_cand'] == 0).mean():.3f} | with an anchored OpenAlex author "
    f"{U['oa'].mean():.3f} | with works evidence {U['works'].mean():.3f} | with a canonical candidate "
    f"{(U['n_canon'] > 0).mean():.3f}",
    f"rule pick made {(U['rule'] >= 0).mean():.3f} | rule pick canonical {U['rule_canon'].mean():.3f}",
    "by stratum:\n"
    + U.groupby("stratum")
    .agg(
        n=("case", "size"),
        none=("n_cand", lambda s: (s == 0).mean()),
        canon=("n_canon", lambda s: (s > 0).mean()),
        rule=("rule", lambda s: (s >= 0).mean()),
        rule_canon=("rule_canon", "mean"),
    )
    .round(3)
    .to_string(),
]
K = [c for c in rows if c["stratum"] == "known_check"]
ok = [c["rule_pick"] >= 0 and c["candidates"][c["rule_pick"]]["cid"] == c["check_truth"] for c in K]
made = [c["rule_pick"] >= 0 for c in K]
lines.append(
    f"known check (in-window awards hidden) {len(K)}: rule pick made {np.mean(made):.3f}, correct when made "
    f"{np.sum(ok) / max(np.sum(made), 1):.3f}, truth among candidates "
    f"{np.mean([any(x['cid'] == c['check_truth'] for x in c['candidates']) for c in K]):.3f}"
)
(OUT / "copi_cases_summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
