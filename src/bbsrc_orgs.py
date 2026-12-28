"""Organization lines on BBSRC committee lists that are spelled differently from the awards.

A member's organization on a meeting roster or in the Pool of Experts is typed by hand. Each line below names
an organization under another spelling than the awarded-grants workbooks or the other lists use: a
misspelling, a site in brackets, an abbreviation, a line cut short, or two organizations on one line (the
first is taken). East Malling Research is part of NIAB. listed(line) returns the spelling that is keyed; any
other line is returned as it is. build/bbsrc_fit.py applies it to the roster lines and
build/bbsrc_opportunity_core.py to the pool lines, so a member is at the organization the awards name.
"""

LISTED = {
    "Babraham Institute (Cambridge)": "Babraham Institute",
    "Barbraham Insitute": "Babraham Institute",
    "CIB-CISC": "CIB-CSIC",
    "Centro de Investigaciones Biológicas": "CIB-CSIC",
    "Defence Science and Technology": "Defence Science & Tech Lab DSTL",
    "Defence Science and Technology Laboratory": "Defence Science & Tech Lab DSTL",
    "East Malling Research": "National Inst of Agricultural Botany",
    "European Bioinformatics Institute": "EMBL - European Bioinformatics Institute",
    "King College London": "King's College London",
    "King's College London & The Francis Crick Institute": "King's College London",
    "Medicines Discovery Catapault": "Medicines Discovery Catapult",
    "NIAB": "National Inst of Agricultural Botany",
    "NIAB/ East Malling research": "National Inst of Agricultural Botany",
    "Queen Mary University of": "Queen Mary University of London",
    "Roslin Insitute": "The Roslin Institute",
    "Rothamstead Research": "Rothamsted Research",
    "STFC": "STFC - Laboratories",
    "Teagasc (Agri & Food Dev Authority)": "Teagasc",
    "Teagasc, Cork": "Teagasc",
    "University of Edinburgh (Roslin)": "University of Edinburgh",
    "University of Leeds and University of Helsinki": "University of Leeds",
}


def listed(line: str) -> str:
    return LISTED.get(line, line)
