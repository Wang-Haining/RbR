"""Parse the collected SNSF roster sources into rosters.csv and sources.csv.

    uv run python -I src/snsf_rosters_parse.py

Reads work_snsf/raw/rosters/ (annual and Profile reports, annual-report pages, election news, the members
list of 2026-12-07) and writes work_snsf/out/rosters.csv and sources.csv. Report PDFs are read through
pdftotext (reading order, no layout). Downloads are untrusted data: nothing in them is executed.

Rows of the Research Council divisions come from the yearly "Status as at 31.12." lists, which print names
only; the note column keeps the printed "from"/"until" dates. institution is filled only where the same
source prints it; institution_at_election repeats the institution printed in the SNSF election news for the
same name (the workplace at the time of election, which may have changed since).
"""

import csv
import html
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "work_snsf"
RAW = BASE / "raw" / "rosters"
FILES = RAW / "files"
OUT = BASE / "out"
WB = "https://web.archive.org/web/"
SITE = "https://www.snf.ch"
SCD = "/SiteCollectionDocuments/"
EB_PAGE = "/en/Kh7DZxlDCAXUljIZ/page/about/organisation/research-council-and-evaluation-bodies/"

# file, status date, printed total of Research Council members ("" if none), address, publication evidence
REPORTS = [
    (
        "ar2013_e.pdf",
        "2013-12-31",
        97,
        WB + "20141130194408id_/http://www.snf.ch:80" + SCD + "jahresbericht_2013_snf_e.pdf",
        "",
    ),
    (
        "ar2014_e.pdf",
        "2014-12-31",
        "",
        WB + "20160417094200id_/http://www.snf.ch" + SCD + "medienmitteilungen/jb_gesamtausgabe_2014_e.pdf",
        "",
    ),
    (
        "profil2015_fr_organe.pdf",
        "2015-12-31",
        "",
        WB + "20250626112743id_/https://www.snf.ch" + SCD + "profil/2015/SNF-Profil-2015-2016-fr-Organe.pdf",
        "",
    ),
    (
        "profil2016_en.pdf",
        "2016-12-31",
        "",
        WB + "20171031123435id_/http://www.snf.ch:80" + SCD + "profil/2016/SNF-Profil-2016-2017-en.pdf",
        "",
    ),
    (
        "profil2017_de.pdf",
        "2017-12-31",
        "",
        WB + "20240620054409id_/http://www.snf.ch" + SCD + "profil/2017/SNF-Profil-2017-2018-de.pdf",
        "",
    ),
    (
        "profil2018_en.pdf",
        "2018-12-31",
        "",
        WB + "20240619155845id_/https://www.snf.ch" + SCD + "profil/2018/SNF-Profil-2018-2019-en.pdf",
        "",
    ),
    (
        "profil2019_fr.pdf",
        "2019-12-31",
        "",
        WB + "20220309020946id_/http://www.snf.ch" + SCD + "profil/2019/SNF-Profil-2019-2020-fr.pdf",
        "",
    ),
    ("ar2020.html", "2020-12-31", "", SITE + "/en/TLD5atEEsr4hPs6I/page/annual-report-2020", ""),
    ("ar2021.html", "2021-12-31", "", SITE + "/en/nJXzywl7v0c7eroE/page/annual-report-2021", ""),
    ("ar2022.html", "2022-12-31", 96, SITE + "/en/g8XOw4OxWxBfnLiQ/page/annual-report-2022", ""),
    ("ar2023.html", "2023-12-31", "", SITE + "/en/S2sRNdjwp90ash79/page/annual-report-2023", ""),
    ("ar2024.html", "2024-12-31", 86, SITE + "/en/JX7XSsRgCr63RyaG/page/annual-report-2024", ""),
]
UNUSABLE = [
    ("profil2017_en.pdf", "Wayback copy cut at 1 MiB; the German edition was used instead"),
    ("profil2019_en.pdf", "Wayback copy cut at 1 MiB; the French edition was used instead"),
    (
        "gh_panels_hist_memberships_months_20211109.csv",
        "SNSF data story (github.com/snsf-data/datastory_evaluation_panels): monthly memberships 2012-2021 "
        "with anonymised person and body ids, no names",
    ),
    ("gh_panels_current_panel_composition_20211109.csv", "same data story: anonymised ids, no names"),
    (
        "eb_20190625.html",
        "archived members page: the list was loaded by a script from a service that was "
        "not archived; only the policy sentence is usable",
    ),
    ("eb_new_20221004.html", "archived members page: no member data in the page; policy sentence only"),
    ("eb_new_20241004.html", "archived members page: no member data in the page; policy sentence only"),
    ("news_171214.html", "news of 2017-12-14: decision to publish the members of evaluation bodies"),
    (
        "eb_new_20251208_body2000130.html",
        "archived per-body members page (body number in the address): no body name or member data in it",
    ),
]

DIV = {
    "I": "Research Council - Division I (Humanities and Social Sciences)",
    "II": "Research Council - Division II (Mathematics, Natural and Engineering Sciences)",
    "III": "Research Council - Division III (Biology and Medicine)",
    "IV": "Research Council - Division IV (Programmes)",
}
HEAD = re.compile(r"^\s*(?:Division|Abteilung) (IV|III|II|I) ?: ?(\S.*)?$")
STOP = re.compile(
    r"^\s*(Specialised Committee|Comité spécialisé|Fachausschuss|Commission|Status as at|Etat au|Stand "
    r"|Research Commissions|Forschungskommissionen|Commissions de recherche|Presiding Board"
    r"|President (?:NRC|Div|Specialised|Division)|Compliance|Internal Audit"
    r"|Administrative Offices)"
)
TITLE = r"(?:Prof\.? em\.?|Prof\.? Dr\.?|Prof\.?|PD Dr\.?|Dr\.?)"
ENTRY = re.compile(rf"^({TITLE})\s+([^()]+?)\s*(?:\((.*)\))?[\s.;,\d]*$")
SPLIT = re.compile(rf"[,;.]\s+(?=(?:{TITLE})\s+[A-ZÀ-Ý])")
# A list of members opens with its president. Two reports print some lists away from their heading: file ->
# division -> number of the list among those openings, counted from 0; the list ends at the next opening.
OPENING = re.compile(rf"^{TITLE} [^(\n]+\(President\b", re.M)
ANCHORS = {"ar2013_e.pdf": {"III": 2}, "ar2014_e.pdf": {"I": 0, "III": 1}}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z ]", " ", s).split())


def clean(s: str) -> str:
    s = s.replace("­", "").replace(" ", " ").replace(" ", " ").replace("ʼ", "’")
    return re.sub(r"\s+", " ", s).strip()


def pdf_lines(path: Path) -> list[str]:
    out = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, check=False).stdout
    return out.decode("utf-8", "replace").splitlines()


def page_lines(path: Path) -> list[str]:
    """Text nodes of an snf.ch page in document order, one line per rich-text paragraph."""
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', path.read_text(errors="replace"), re.S)
    lines: list[str] = []

    def walk(o, buf):
        if isinstance(o, dict):
            if isinstance(o.get("text"), str):
                buf.append(o["text"])
            for k, v in o.items():
                if k == "text" and isinstance(v, str):
                    continue
                if isinstance(v, list) and k in ("children", "content", "text") and o.get("type") != "text":
                    sub: list[str] = []
                    walk(v, sub)
                    if o.get("type") == "paragraph" or k == "text":
                        lines.append("".join(sub))
                    else:
                        buf.extend(sub)
                else:
                    walk(v, buf)
        elif isinstance(o, list):
            for v in o:
                walk(v, buf)

    rest: list[str] = []
    walk(json.loads(m.group(1)), rest)
    return [html.unescape(html.unescape(x)) for x in lines]


def visible_lines(path: Path) -> list[str]:
    s = path.read_text(errors="replace")
    s = re.sub(r"<script.*?</script>|<style.*?</style>", "", s, flags=re.S)
    s = re.sub(r"<(p|li|h\d|div|br|tr)[^>]*>", "\n", s)
    s = html.unescape(html.unescape(re.sub(r"<[^>]+>", "", s)))
    return [clean(x) for x in s.splitlines() if x.strip()]


def entries(block: str) -> list[tuple[str, str, str]]:
    """(name, role, note) for each titled person in a comma-separated list."""
    block = re.sub(r"-\s*\n\s*(?=[a-zà-ÿ])", "", block)
    block = clean(re.sub(r"\n\d+ Annual Report \d{4} \|[^\n]*", "", block))
    block = re.sub(r"^.*?(?=" + TITLE + r"\s+[A-ZÀ-Ý])", "", block, count=1)
    out = []
    for part in SPLIT.split(block):
        m = ENTRY.match(part.strip())
        if not m:
            if part.strip():
                print("discarded:", part.strip()[:120], file=sys.stderr)
            continue
        note = clean(m.group(3) or "")
        name = re.sub(r"\.? \d+$", "", clean(m.group(2))).rstrip(".,;")
        if " " not in name:
            name = re.sub(r"(?<=[a-zà-ÿ])(?=[A-Z])", " ", name)
        low = note.lower()
        if re.search(r"vice|vize", low):
            role = "Vice President"
        elif re.search(r"pr[eé]sident|präsident", low):
            role = "President"
        else:
            role = "Member"
        out.append((name, role, note))
    return out


def division_blocks(lines: list[str], fname: str) -> dict[str, str]:
    blocks: dict[str, str] = {}
    text = "\n".join(lines)
    i = 0
    while i < len(lines):
        m = HEAD.match(lines[i])
        if m:
            j = i + 1
            while j < len(lines) and not HEAD.match(lines[j]) and not STOP.match(lines[j]):
                j += 1
            body = "\n".join([m.group(2) or ""] + lines[i + 1 : j])
            # keep the longest block per division: the reports also use the headings in statistics tables
            if len(entries(body)) > len(entries(blocks.get(m.group(1), ""))):
                blocks[m.group(1)] = body
            i = j
        else:
            i += 1
    if fname in ANCHORS:
        at = [m.start() for m in OPENING.finditer(text)]
        for d, k in ANCHORS[fname].items():
            blocks[d] = text[at[k] : at[k + 1]]
    return blocks


def news_rows(path: Path) -> tuple[str, list[dict]]:
    lines = visible_lines(path)
    date, start = "", 0
    for k, x in enumerate(lines):
        m = re.match(r"(\d\d)\.(\d\d)\.(\d{4})Reading time", x)
        if m:
            date, start = f"{m.group(3)}-{m.group(2)}-{m.group(1)}", k
            break
    rows, body = [], "Research Council (division not stated)"
    word = r"(?:[A-ZÀ-Ý][\w.’'\-]*|de|von|van|der|i|di)"
    pat = re.compile(rf"^({word}(?: {word}){{1,4}}), (.+)$")
    cut = re.compile(
        r", (?:for |president of |President of )|,? (?:in the (?:field|area) |profile:|replacing "
        r"|as (?:president|clinician|successor))|; | \((?:takes|as of|starting)|, as of "
    )
    for x in lines[start:]:
        if x.startswith(("Links", "Contact", "Tags", "Further information", "Downloads")):
            break
        if len(x) < 90 and re.search(r"division|Division|Specialised Committee|FA ", x) and not pat.match(x):
            for key, d in (
                ("Humanities", "I"),
                ("Mathematics", "II"),
                ("Biology", "III"),
                ("Programmes", "IV"),
            ):
                if key in x:
                    body = DIV[d]
                    break
            else:
                body = "Research Council (division not stated)"
            continue
        m = pat.match(x)
        if not m or len(x) > 400:
            continue
        rest = m.group(2)
        for key, d in (("Humanities", "I"), ("Mathematics", "II"), ("Biology", "III"), ("Programmes", "IV")):
            if re.search(key + r"[\w ,]* division", rest):
                row_body = DIV[d]
                break
        else:
            row_body = body
        inst = clean(cut.split(rest)[0])
        if re.match(r"(?:FA |President of the Research Council)", rest):
            row_body = "Research Council (division not stated)"
        if re.match(r"(?:full )?professor of ", rest) or re.search(r"(?:^FA |^President| division,)", inst):
            inst = re.sub(r"^.* division, ", "", inst.split(", ", 1)[-1])
        inst = re.split(r" \((?:succeeds|until)|, Vice", inst)[0].rstrip(".,;")
        if re.search(r"\b(?:will|has|was|became|what|is)\b", inst) or not inst:
            continue
        t = re.search(
            r"(?:takes up office on|first day in office:|as of|starting on|from|on) (\d{1,2} \w+ \d{4})", rest
        )
        rows.append(
            {
                "list_date_or_year": date,
                "body": row_body,
                "round_if_any": "takes office " + t.group(1) if t else "",
                "name": m.group(1),
                "institution": inst,
                "role": "elected (announcement)",
                "note": clean(rest)[:300],
            }
        )
    return date, rows


def pdf_date(path: Path) -> str:
    out = subprocess.run(
        ["pdfinfo", "-isodates", str(path)], capture_output=True, check=False
    ).stdout.decode()
    m = re.search(r"CreationDate:\s+(\S+)", out)
    return m.group(1)[:10] if m else ""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cols = [
        "source_file",
        "source_url",
        "list_date_or_year",
        "body",
        "round_if_any",
        "name",
        "institution",
        "role",
        "note",
        "institution_at_election",
        "election_news_date",
    ]
    rows: list[dict] = []
    sources: list[dict] = []

    # election news first: it supplies institution_at_election
    news_urls = {}
    for u in re.findall(
        r"https://www\.snf\.ch/en/\w+/news/[a-z0-9-]+", (BASE / "raw" / "sitemap.xml").read_text()
    ):
        news_urls["news_" + u.rsplit("/", 1)[1][:70] + ".html"] = u
    elected: dict[str, list[tuple[str, str]]] = {}
    for p in sorted(FILES.glob("news_*.html")):
        if p.name not in news_urls:
            continue
        date, found = news_rows(p)
        for r in found:
            r.update(source_file=p.name, source_url=news_urls[p.name], institution_at_election="")
            r["election_news_date"] = ""
            elected.setdefault(norm(r["name"]), []).append((date, r["institution"]))
        rows += found
        sources.append(
            {
                "source_file": p.name,
                "source_url": news_urls[p.name],
                "kind": "election news",
                "status_date": "",
                "publication_evidence": f"news dated {date}",
                "usable": "yes",
                "n_rows": len(found),
                "printed_total": "",
                "note": "",
            }
        )

    for fname, status, total, url, _ in REPORTS:
        p = FILES / fname
        lines = pdf_lines(p) if fname.endswith(".pdf") else page_lines(p)
        blocks = division_blocks(lines, fname)
        n = 0
        for d in ("I", "II", "III", "IV"):
            found = entries(blocks.get(d, ""))
            if not any(role == "President" for _, role, _ in found):
                print(f"no president parsed: {fname} division {d}", file=sys.stderr)
            for name, role, note in found:
                # only an election announced on or before the status date counts
                known = sorted(x for x in elected.get(norm(name), []) if x[0] <= status)
                rows.append(
                    {
                        "source_file": fname,
                        "source_url": url,
                        "list_date_or_year": status,
                        "body": DIV[d],
                        "round_if_any": "",
                        "name": name,
                        "institution": "",
                        "role": role,
                        "note": note,
                        "institution_at_election": known[-1][1] if known else "",
                        "election_news_date": known[-1][0] if known else "",
                    }
                )
                n += 1
        ev = (
            f"PDF created {pdf_date(p)}"
            if fname.endswith(".pdf")
            else "web page; publication date not established"
        )
        sources.append(
            {
                "source_file": fname,
                "source_url": url,
                "kind": "annual report (status at 31.12.)",
                "status_date": status,
                "publication_evidence": ev,
                "usable": "yes",
                "n_rows": n,
                "printed_total": total,
                "note": "names only; divisions I-IV parsed",
            }
        )

    n = 0
    api_url = SITE + EB_PAGE + "members-of-the-evaluation-bodies"
    for p in sorted((RAW / "api").glob("members_2026-12-07_page*.json")):
        for node in json.loads(p.read_text())["data"]["content"]["panelMember"]["list"]["nodes"]:
            c = node["content"]
            for e in c["evaluations"] or []:
                ev = ((e.get("evaluation") or {}).get("record") or {}).get("content") or {}
                fn = ((e.get("function") or {}).get("record") or {}).get("content") or {}
                name_b = ev.get("evaluationBodyName") or ""
                rnd = re.search(r"((?:April|October) \d{4})\s*$", name_b)
                rows.append(
                    {
                        "source_file": p.name,
                        "source_url": api_url,
                        "list_date_or_year": "2026-12-07",
                        "body": name_b,
                        "round_if_any": rnd.group(1) if rnd else "",
                        "name": clean(c.get("personName") or ""),
                        "institution": clean(c.get("university") or ""),
                        "role": fn.get("_function") or "",
                        "note": ev.get("evaluationBodyType") or "",
                        "institution_at_election": "",
                        "election_news_date": "",
                    }
                )
                n += 1
    sources.append(
        {
            "source_file": "api/members_2026-12-07_page00..13.json",
            "source_url": api_url,
            "kind": "members list on the SNSF website",
            "status_date": "2026-12-07",
            "publication_evidence": "live on 2026-12-07; no dates in the data",
            "usable": "yes",
            "n_rows": n,
            "printed_total": "",
            "note": "all bodies; institution where the site prints one",
        }
    )
    for fname, note in UNUSABLE:
        sources.append(
            {
                "source_file": fname,
                "source_url": "",
                "kind": "not parsed",
                "status_date": "",
                "publication_evidence": "",
                "usable": "no",
                "n_rows": 0,
                "printed_total": "",
                "note": note,
            }
        )

    with (OUT / "rosters.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with (OUT / "sources.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sources[0]))
        w.writeheader()
        w.writerows(sources)

    print("rows", len(rows))
    for s in sources:
        if s["kind"].startswith("annual"):
            sub = [r for r in rows if r["source_file"] == s["source_file"]]
            by = {d: sum(r["body"] == DIV[d] for r in sub) for d in DIV}
            inst = sum(bool(r["institution_at_election"]) for r in sub if r["body"] != DIV["IV"])
            m3 = sum(r["body"] != DIV["IV"] for r in sub)
            print(
                s["status_date"],
                by,
                "printed total",
                s["printed_total"],
                "I-III with election institution",
                inst,
                "/",
                m3,
            )
    print("news rows", sum(r["role"].startswith("elected") for r in rows))


if __name__ == "__main__":
    main()
