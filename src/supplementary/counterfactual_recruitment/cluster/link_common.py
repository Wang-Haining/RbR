"""Name key and award core as in the first build of the links (pulse.pi_design)."""
import re, unicodedata
CORE_RE = re.compile(r"(?<![a-z])(ai|hl|mh|ca|da|ag|dk|hd|ns|es|gm|hg|aa|ar|eb|dc|de|ey|md|nr|tr|at|lm|tw|od)\s?-?\s?0?(\d{5,6})(?!\d)")
NIH_FUNDER = (r"National Institutes of Health|National Cancer Institute|National Heart, Lung|National Human Genome|"
              r"National Eye Institute|National Library of Medicine|National Center for Advancing Translational|"
              r"National Institute (of|on) |Fogarty")
def norm(s) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", " ", s)
def name_key(first, last) -> str:
    f, l_ = norm(first).split(), norm(last).split()
    return f"{l_[-1]}|{f[0][0]}" if f and l_ else ""
def core_of(project_num):
    m = CORE_RE.search((project_num or "").lower())
    return m.group(1) + m.group(2).zfill(6) if m else None
