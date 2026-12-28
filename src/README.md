# Scripts

One script per analysis. The first lines of each state its command, inputs and outputs. Folders are named in one place,
`paths.py`.

Run every command from the root of the repository, after `uv sync`. Scripts are started with `uv run python -I`, where
`-I` keeps packages installed elsewhere out of the run, and settings are environment variables before the command. The
shell scripts take another Python command from `PY`, for example `PY="python -P" bash src/local/planted_power.sh`.

A script rewrites its file in `results/`, so `git diff` shows at once whether a rerun changed anything. Only the run
times and the checksum of the input that `src/planted_power.py` records, and the last digits of some sums (from the 14th
on), can differ.

## With public files only

The inputs of the incentive calculation come from three published sets of review scores ([`data/`](../data/),
Section 1):

```bash
export REVIEW_PUBLIC=/path/to/review_scores
uv run python -I src/exclusion/calibrate.py             # results/exclusion/calib.json
```

## With the coded tables

Put the tables into `data/`. Each command takes seconds unless a time is given.

```bash
# Figs. 2, 4 and 5, Supplementary Fig. 1, Extended Data Figs. 4 and 5 and Extended Data Tables 3 and 4 (exceptions: data/, Section 4); about 20 minutes
bash src/local/from_tables.sh

# incentive
uv run python -I src/exclusion/directed.py              # gain at the funding line
uv run python -I src/exclusion/transfer.py              # chance of funding with and without the reviewer; 3 to 7 minutes
uv run python -I src/exclusion/sensitivity.py           # three variants of the calculation; 10 minutes

# use at NIH, the test by attendance
uv run python -I src/use_bands.py                       # wider bands of fit
uv run python -I src/use_seen_unseen.py data/nih/strategic/units.parquet results/nih/strategic/seen_unseen.csv    # new members
uv run python -I src/use_balance_fit.py                 # with earlier ties of the PI
uv run python -I src/use_labels_fixed.py                # both sets of co-PI institutions on the same applications
uv run python -I src/repeat_collab.py                   # a tie that is known to draw co-PIs
uv run python -I src/planted_signal.py                  # detection with the sample held fixed

# what the test for use can detect, in repeated samples; 20 minutes, four or five processes at a time
bash src/local/planted_power.sh
uv run python -I src/planted_power_table.py
uv run python -I src/planted_power_calibrate.py

# validation of the fit score
uv run python -I src/validation_table.py
```

## From the source records

[`build/README.md`](build/README.md) gives the order of all steps. It needs a local OpenAlex snapshot, a GPU and up to
220 GB of memory. Links between people and papers will differ slightly from those of the study
([`data/`](../data/), Section 5).

## Names in the code

| In names and columns | Meaning |
|---|---|
| `price` | Cost to the panel |
| `loophole`, `reachable`, `cand` | Opportunity: a candidate team member at the reviewer's institution |
| Route `A`, `B` | The collaborative tie, the institutional tie |
| Route `maxc`, `cmean`; `aimed` | The targeted institutional tie: the costliest institution with a candidate, and one of them at random |
| `target` | The highest-fit reviewer without a tie |
| `due`, `main` in `use_exante/` | The NIH test by earlier rosters (Fig. 4b, c), the NIH test by attendance |
| `Model 1`, `Model 2` in `use_exante/history` | The test by earlier rosters as in the main analysis, and further adjusted for funding and collaboration (Fig. 4b) |
| `listed` or `on`, `unseen` or `new`, `off` | By attendance: reviewers at the meeting who were also on a roster before the due date, reviewers at the meeting who were not, and former members. By earlier rosters: `on` is a standing seat in the year before the due date and `off` a last one one to three years before it |
| `COPI=B`, `COPI=A`; suffixes `_B`, `_A` | Reviewed institutions of co-PIs (the main analysis), and those with high confidence only |
| `UNIT=school`; suffix `_school` | The institutional tie counted by school, as NIH does; without it, by whole institution |
| `USE_PAST=1`; suffix `_past`, folder `work/out/open/` | The test for use with former members as the comparison, as in the paper |
| `USE_SYM=1`, `USE_ALL=1`; suffixes `_sym`, `_all` | The same with ties applied alike to both groups, and on all funded applications |
| `legacy` | Panels of three on every application with at least three reviewers without a tie |
| `transfer` in `exclusion/` | The weight of the unfavorable reviewer's deviation: 1 counts it in full; 0.33 is a sensitivity benchmark, a conditional lower bound (Supplementary Methods S6) |
| `fig4_*` in `exclusion/` | The curves of Fig. 3 |

`src/build/` turns the source records into working tables and holds the NIH and BBSRC analyses and `export.py`, which
fills `results/` and `data/`. The scripts for MRC, SNSF and UK use are in `src/` and `src/uk_unified/`, the incentive
calculation in `src/exclusion/` (the model is stated in `model.py`), and the exclusions made by outside co-PIs and the
sensitivity analyses in `src/supplementary/`.

**Random numbers.** Every seed is set in the scripts. It is 42, except 0 in `exclusion/calibrate.py`,
`exclusion/transfer.py` and the word-frequency vocabulary of `build/coi_common.py`, and where a script draws a sample to
check: 1 in `build/validate_full.py`, 5 and 11 in `build/copi_label.py`, and 7 in `build/copi_targets.py` and
`build/copi_evidence.py`.
