# Recusal by Recruitment

Analysis code and aggregate results for *Conflict-of-interest rules in grant review can be gamed*.

- [`results/`](results/) holds the aggregate tables behind the paper, listed by figure and table.
- [`src/`](src/) holds the scripts, with the commands and the names used in the code.
- [`data/`](data/) gives the address, date and checksum of each public source, and describes the coded tables that are
  available on request.

## Reproduction

Python 3.11 or later, with [uv](https://docs.astral.sh/uv/). Run every command from the root of the repository. This one
needs only the three public files of review scores named in [`data/`](data/):

```bash
uv sync
export REVIEW_PUBLIC=/path/to/review_scores
uv run python -I src/exclusion/calibrate.py
```

## License

MIT, for the code and the tables in `results/`. The source records keep the terms of their publishers.

## Contact

Haining Wang (hw56@iu.edu)
