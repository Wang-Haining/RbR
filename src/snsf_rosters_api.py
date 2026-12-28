"""Members of SNSF evaluation bodies as the public members page loads them.

    uv run python -I src/snsf_rosters_api.py

The page "Members of the evaluation bodies" on www.snf.ch reads its list from the site's own content
interface (the address is printed in the page source). This script sends the same two queries, 100 members a
page with a pause between pages, and stores the answers unchanged in work_snsf/raw/rosters/api/. A 403 or 429
stops the run.
"""

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "work_snsf" / "raw" / "rosters" / "api"
API = "https://w3api.snf.ch"
UA = "research-script"

EVALUATION = """
fragment PanelMemberEvaluation on _cm_panelMemberEvaluation_record_content {
  evaluationBodyId evaluationBodyNumber evaluationBodyName evaluationBodyType
  evaluationBodyIsResearchCouncil membershipValidFrom membershipValidUntil
  evaluationBodyPublishedFromDate evaluationBodyPublishedUntilDate evaluationBodySortNumber
}"""
FUNCTION = """
fragment PanelMemberFunction on _cm_panelMemberFunction_record_content {
  functionId _function functionSortNumber
}"""
MEMBERS = (
    """
query PanelMemberFilter($lang: Languages!, $first: Int!, $skip: Int!) {
  content { panelMember { list(first: $first, skip: $skip, language: $lang) {
    totalCount
    nodes { id content {
      isResearchCouncilMember isResearchCouncilMemberWithoutVotingRights personName personNumber
      academicDegree university website
      evaluations {
        evaluation { recordId record(language: $lang) { content { ...PanelMemberEvaluation } } }
        function { recordId record(language: $lang) { content { ...PanelMemberFunction } } }
      }
    } }
  } } }
}"""
    + EVALUATION
    + FUNCTION
)
BODIES = (
    """
query PanelMemberFilterCriteria($lang: Languages!) {
  content {
    panelMemberFunction { list(first: 1000, language: $lang) {
      nodes { id content { ...PanelMemberFunction } } } }
    panelMemberEvaluation { list(first: 1000, language: $lang) {
      totalCount nodes { id content { ...PanelMemberEvaluation } } } }
  }
}"""
    + EVALUATION
    + FUNCTION
)


def post(query: str, variables: dict) -> dict:
    time.sleep(2.5)
    body = json.dumps({"query": query, "variables": variables}).encode()
    req = urllib.request.Request(
        API, data=body, headers={"User-Agent": UA, "Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"stopped: HTTP {e.code} {e.read()[:300]!r}") from e


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d")
    d = post(BODIES, {"lang": "en"})
    (OUT / f"bodies_{stamp}.json").write_text(json.dumps(d))
    print("bodies", json.dumps(d)[:300])
    # "skip" counts pages of "first" members, as in the page's own loop.
    skip, total = 0, None
    while total is None or skip * 100 < total:
        dest = OUT / f"members_{stamp}_page{skip:02d}.json"
        if dest.exists():
            d = json.loads(dest.read_text())
        else:
            d = post(MEMBERS, {"lang": "en", "first": 100, "skip": skip})
            if "errors" in d:
                raise SystemExit(json.dumps(d["errors"])[:800])
            dest.write_text(json.dumps(d))
        total = d["data"]["content"]["panelMember"]["list"]["totalCount"]
        skip += 1
        print(skip, total, flush=True)
