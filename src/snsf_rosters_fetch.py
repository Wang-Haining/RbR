"""Slow, single-connection fetcher for the SNSF roster search.

    uv run python -I src/snsf_rosters_fetch.py cdx NAME URL MATCHTYPE [REGEX]   # Wayback CDX listing -> cdx/NAME.txt
    uv run python -I src/snsf_rosters_fetch.py get NAME URL                     # one file -> files/NAME

Every request waits at least two seconds. A 403 or 429 marks the host as stopped (stopped_hosts.txt) and no
further request is sent to it. Downloads are untrusted data.
"""

import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "work_snsf" / "raw" / "rosters"
UA = "research-script"
STOP = ROOT / "stopped_hosts.txt"
LOG = ROOT / "fetch_log.tsv"


def fetch(url: str, dest: Path, timeout: int = 120) -> int:
    host = urllib.parse.urlsplit(url).netloc
    if STOP.exists() and host in STOP.read_text().split():
        print(f"host stopped: {host}")
        return 0
    if dest.exists() and dest.stat().st_size:
        return 200
    time.sleep(2.5)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, body = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, body = e.code, b""
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        print(f"failed {url}: {e}")
        status, body = -1, b""
    with LOG.open("a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{status}\t{len(body)}\t{url}\n")
    if status in (403, 429):
        with STOP.open("a") as f:
            f.write(host + "\n")
        print(f"stopped on {host}: HTTP {status}")
    if status == 200 and body:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
    return status


def cdx(name: str, url: str, match: str, regex: str = "") -> None:
    q = {
        "url": url,
        "matchType": match,
        "output": "txt",
        "fl": "timestamp,original,mimetype,statuscode,length",
        "collapse": "timestamp:6" if match == "exact" else "urlkey",
        "limit": "20000",
    }
    target = "https://web.archive.org/cdx/search/cdx?" + urllib.parse.urlencode(q)
    if regex:
        target += "&" + urllib.parse.urlencode({"filter": "original:" + regex})
    dest = ROOT / "cdx" / f"{name}.txt"
    print(name, fetch(target, dest), sum(1 for _ in dest.open()) if dest.exists() else 0)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "cdx":
        cdx(*sys.argv[2:])
    else:
        print(sys.argv[2], fetch(sys.argv[3], ROOT / "files" / sys.argv[2]))
