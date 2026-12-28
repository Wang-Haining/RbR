"""The canonical institution of an organization as the ExPORTER project files name it.

in/canon.json lists the organization names of the RePORTER award table and of the rosters. The ExPORTER project
files spell some organizations differently, and in/exporter_alias.json (build/exporter_alias.py) gives the
institution of those spellings. Every script that reads the ExPORTER files takes the institution from
`institution`, so the three of them agree."""

import json

from paths import IN

CANON = json.loads((IN / "canon.json").read_text())
ALIAS = json.loads((IN / "exporter_alias.json").read_text())


def institution(key: str) -> str:
    """Institution of 'NAME, STATE'; '' when neither file lists the name."""
    cid = CANON.get("A:" + key)
    return ALIAS.get(key, "") if cid is None else cid
