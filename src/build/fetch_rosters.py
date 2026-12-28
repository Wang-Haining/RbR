"""Fetch and parse NIH study-section meeting rosters from the public eRA roster site.

    uv run python -I src/build/fetch_rosters.py SAT:101235 GHD:102583

For each committee (code:CID) and calendar year 2014-2026 the script reads the list of meetings, saves every
meeting roster page under tmp/rosters_raw/ and writes one row per person per meeting to tmp/rosters.csv.
A trailing mark on the name line (the site prints "*" for temporary members) is kept in the column `mark`.
"""

import csv
import html
import re
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://public.era.nih.gov/pubroster"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import TMP  # noqa: E402

RAW = TMP / "rosters_raw"
YEARS = range(2014, 2027)
UA = {"User-Agent": "Mozilla/5.0 (research script)"}


def get(url: str, path: Path) -> str:
    if path.exists() and path.stat().st_size > 2000:
        return path.read_text(encoding="utf-8", errors="replace")
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                text = r.read().decode("utf-8", errors="replace")
            path.write_text(text, encoding="utf-8")
            time.sleep(1.0)
            return text
        except Exception:  # network errors: wait and retry
            time.sleep(5 * 2**k)
    raise RuntimeError(f"failed: {url}")


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def parse_roster(page: str) -> list[dict]:
    m = re.search(r"<main.*?</main>", page, flags=re.S)
    body = m.group(0) if m else page
    dates = re.search(r"(\d\d/\d\d/\d\d)\s*-\s*(\d\d/\d\d/\d\d)", clean(body))
    heads = [
        (h.start(), clean(h.group(1)))
        for h in re.finditer(r"<b>\s*([A-Z][A-Z ()/&-]+?)\s*<br>\s*-{5,}", body)
    ]
    rows = []
    for p in re.finditer(r"<p>(.*?)</p>", body, flags=re.S):
        block = p.group(1)
        if "<br" not in block or "Notice of NIH Policy" in block:
            continue
        parts = [clean(x) for x in re.split(r"<br\s*/?>", block)]
        parts = [x for x in parts if x]
        if len(parts) < 2:
            continue
        name = parts[0]
        mark = ""
        mm = re.search(r"\s*([*#+^]+)\s*$", name)
        if mm:
            mark, name = mm.group(1), name[: mm.start()].strip()
        bits = [b.strip() for b in name.split(",")]
        last = bits[0]
        degree = bits[-1] if len(bits) > 2 else ""
        first = " ".join(bits[1:-1]) if len(bits) > 2 else " ".join(bits[1:])
        place = parts[-1]
        zm = re.search(r"^(.*?),\s*([A-Z]{2}|[A-Za-z ]+),\s*([0-9A-Z -]{3,12})$", place)
        lines = parts[1:-1] if zm else parts[1:]
        section = next((h for pos, h in reversed(heads) if pos < p.start()), "")
        rows.append(
            {
                "section": section,
                "last": last,
                "first": first,
                "degree": degree,
                "mark": mark,
                "title": lines[0] if lines else "",
                "institution": lines[-1] if len(lines) > 1 else "",
                "middle": " | ".join(lines[1:-1]) if len(lines) > 2 else "",
                "city": zm.group(1) if zm else "",
                "state": zm.group(2) if zm else "",
                "zip": zm.group(3) if zm else "",
                "start": dates.group(1) if dates else "",
                "end": dates.group(2) if dates else "",
            }
        )
    return rows


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    out = []
    for arg in sys.argv[1:]:
        code, cid = arg.split(":")
        for y in YEARS:
            idx = get(f"{BASE}/standingCommitteRoster.era?CID={cid}&YEAR={y}", RAW / f"{code}_index_{y}.html")
            agendas = sorted(set(re.findall(r"preRosIndex\.era\?AGENDA=(\d+)&(?:amp;)?CID=" + cid, idx)))
            for a in agendas:
                page = get(f"{BASE}/preRosIndex.era?AGENDA={a}&CID={cid}", RAW / f"{code}_{a}.html")
                for r in parse_roster(page):
                    out.append({"code": code, "cid": cid, "agenda": a, "list_year": y, **r})
            print(code, y, len(agendas), "meetings", flush=True)
    cols = list(out[0].keys())
    with open(TMP / "rosters.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    print("rows", len(out))


if __name__ == "__main__":
    main()
