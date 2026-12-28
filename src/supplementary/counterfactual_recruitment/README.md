# Paired counterfactual recruitment comparison (NIH)

A funded R01 or R37 application with one co-PI at another institution could have recruited someone else. For each such
application the scripts build a comparable set: the observed co-PI and up to ten scientists whose papers of the five
years before the due date are most similar to the co-PI's. A recruitment strategy chooses a member of the set, the
standing reviewers tied to that member's institution become ineligible, and the three best-matched reviewers at the later
meeting lose part of their fit advantage. The strategies are compared on the same applications, sets, evaluations and
denominator (Fig. 4d). [PROTOCOL.md](PROTOCOL.md), an English rendering of the frozen protocol, holds the definitions,
which were fixed before any outcome of the comparison was computed. Tables go to
`results/supplementary/counterfactual_recruitment/`, application-level tables with person keys to
`work/out/supplementary/counterfactual_recruitment/`; the latter are not distributed.

| Strategy | Choice among the members of the set | Role |
|---|---|---|
| roster-blind | every member with the same chance (the exact average, nothing is drawn) | reference |
| designated target | every eligible standing reviewer of the earlier rosters is the target in turn; a member tied to the target, each with the same chance; without such a member, as roster-blind | primary comparison |
| roster-informed, T1 | the member predicted to cost the three best-matched reviewers of the earlier rosters the most fit | secondary comparison, a stress test of the rule |
| roster-informed, T2 | as T1; when no member reaches those three, the member tied to the highest-ranked reviewer within reach | sensitivity analysis |
| observed | the co-PI the application named | described, not compared |

| Script | Gives | Tables |
|---|---|---|
| `cluster/scan_works.py` * | papers since 2008 of every OpenAlex author linked to an NIH PI | (application-level) |
| `cluster/tables.py` * | award records of fiscal years 2009 to 2025, papers of the five years before each due date, the applications with one outside co-PI, the candidates at each due date | (application-level) |
| `cluster/link_prep.py`, `cluster/ack_scan.py`, `cluster/link3.py` * | author records for scientists who have none, by the rule of the paper's links (a paper that acknowledges the person's own award and carries the surname and first initial) | (application-level) |
| `cluster/embed_new.py`, `cluster/prep_emb.py` * | SPECTER2 vectors of the papers that have none; one matrix of vectors | (application-level) |
| `cluster/simf.py` * | similarity of every candidate to the observed co-PI; the 150 most similar per application | (application-level) |
| `cluster/dcheck2.py`, `cluster/diagf.py` | the minimum-panel condition; sample flow, split-half validation of the similarity measure, coverage | (application-level) |
| `cluster/floor_round.py` | the similarity floor, 16 values at full precision | (application-level) |
| `build_S.py` * | the comparable sets | (application-level) |
| `freeze_step.py` | the record written before any outcome: time and checksums of the sets, the floor, the school table, the sample and the programs | `freeze.json` |
| `choice_rules.py`, `test_rules.py` | the rules of every strategy for one evaluation; tests on hand-made and random cases, without data | |
| `outcome.py` | predicted and realized loss for every member of every set; all strategies, the descriptor D1, the diagnostic D2 and the checks, in one pass. `GATES=1` runs the checks of the wiring alone | `gates.json` |
| `estimate.py` | levels, differences and intervals | `estimates.csv`, `estimates.json` |
| `survey_check.R` | 16 of the ratios by linearization, study sections as clusters (R package `survey`) | `survey.csv` |
| `conditional_targeting.py` | [targets within reach](#targets-within-reach), added after the main comparison: runs `outcome.py` up to its main loop, then sums the losses of the designated-target and roster-blind strategies over the targets within reach | (application-level) |
| `conditional_estimates.py` | the two factors of the additional loss, with intervals and checks against the stored results | `conditional/` |

\* needs the OpenAlex snapshot, the ExPORTER files or a GPU. `base.py` names the folders and `cluster/link_common.py` is
shared. The scripts use the default work folder, `work/`.

**Reading the tables.** `estimates.csv` has one row per quantity, in blocks: `primary`, `secondary: stress test`,
`described`, four blocks for the designated target (all targets and three bands of the target's predicted rank; rows 1
to 7 are the seven results of PROTOCOL.md, Section 3.11), four `sensitivity:` blocks, `D1: reach by rank` and
`D2: choice classes`. `estimates.json` holds the same rows at full precision, with the counts and the program checks. A
loss is 100 × Σ loss / Σ fit advantage: both are averaged over the 40 evaluations of an application, then summed over
the 3,274 applications. `lo` and `hi` are the 2.5th and 97.5th percentiles over 2,000 resamples of the 285 study sections
(seed 42); one set of resamples serves every row, so a difference is taken inside each resample.

For a rank band, the value of an application is the mean over its evaluations that hold a target of the band. Ranks 1
to 3 and ranks 4 to 10 exist in every evaluation, so both bands use the 3,274 applications, the 130,960 evaluations, the
roster-blind loss and the fit advantage of the primary comparison. Ranks 11 or lower exist in 123,186 evaluations of
3,146 applications and have their own roster-blind loss and fit advantage.

T1 maximizes the predicted loss: it is a stress test of the rule, not an upper bound on a loss in practice. "Target made
ineligible" and "target displaced" follow from the rule applied to the rosters and are not recorded recusals. In the set
without the observed co-PI, an application without a substitute adds zero by construction.

## Targets within reach

This decomposition was added after the main comparison had been frozen and its results were known. It is not in
PROTOCOL.md or `freeze.json`. It changes nothing in the main comparison and uses the same comparable sets, scores, ties,
weights and resamples.

A target is within reach when at least one member of the comparable set, the observed co-PI included, is tied to it on
the rosters of the year before the due date. Whether the target attended the meeting, sat on the simulated panel, became
ineligible or caused a loss plays no part. When no member can reach the target, the designated-target and roster-blind
strategies are the same. The additional loss of the main comparison therefore equals the share of the fit advantage that
belongs to targets within reach times the additional loss for those targets.

Every target keeps its weight from the main comparison, and every loss is a ratio of weighted sums over the targets within
reach. The last column of `decomposition.csv` weights every application with a target within reach equally, which is a
different estimand.

| File in `conditional/` | Holds, for all targets and for ranks 1 to 3, 4 to 10, and 11 or lower |
|---|---|
| `conditional_targeting.csv` | the share of targets within reach, the loss under both strategies and their paired difference, and how often the target is disqualified and displaced, with 95% intervals (2,000 resamples of the 285 study sections, seed 42) |
| `decomposition.csv` | the two factors, their product and the additional loss of the main comparison |
| `counts.csv` | applications, study sections, evaluations and targets |
| `checks.json` | agreement with the stored results of the main comparison, and the identity in every resample |

## The record of the run

`freeze.json` is the record of the run reported in the paper and is kept as it was written.
Its `protocol_sha256` is the checksum of the frozen protocol, a document in Chinese that stays in the authors' archive;
`PROTOCOL.md` is an English rendering of it. `school_table.file` is the name the school table had then, and the program
checksums are those of the programs as they ran. `choice_rules.py`, `test_rules.py`, `survey_check.R` and
`cluster/link_common.py` are those programs byte for byte. The other 15 scripts of the run differ from them in comments
and docstrings and in the statements below, and in nothing else. The two `conditional_*.py` scripts came later and are not
in the record. Run with the package versions of `uv.lock`, they return the
comparable sets of the record row for row (`S_sha256_rows`) and `estimates.csv` byte for byte.

| Difference from the programs as run | Scripts |
|---|---|
| Folders are named once in `base.py` and imported, with the `import` and `sys.path` lines this takes, and every path follows the layout of this repository | all 15 |
| The outside co-PIs are read from `outside_co_pis/team.parquet` (rows with the role `outside`, one per application and person) instead of an export of those rows. The two agree row for row: 5,186 rows, 4,456 applications | `cluster/tables.py` |
| The dated evidence on co-PIs is read from four columns of `work/copi/copi_gap.parquet` instead of an export of those columns. The two agree row for row: 14,403 rows | `cluster/diagf.py` |
| An assertion that two copies of `src/school_units.py` were identical is left out, because the repository holds one copy. The record names the school table by its file name, and takes the program checksums from this folder and from `src/` | `freeze_step.py` |
| One school table is read, the one of `src/dept_base.py`, and its rows are compared with a checksum in `base.py`. The run read the same rows from a file of its own, repeated its checks on the table without the four institution names, and drew the sample again with them in a further script, `recheck_sample.py` | `build_S.py`, `freeze_step.py`, `outcome.py`, `cluster/tables.py`, `cluster/diagf.py` |
| Checks against the stored numbers of the earlier comparison that PROTOCOL.md names are left out, with the trial mode that used them | `outcome.py`, `freeze_step.py` |
| One query result is read with `fetchall()[0]` instead of `fetchone()`, as DuckDB 2 needs before the next table is registered | `cluster/tables.py` |

| In names and labels | Meaning |
|---|---|
| `S`, `k` | the comparable set; the largest number of substitutes (10; `k1` to `k50` in the width analysis) |
| `rb`, `dt`, `t1`, `t2`, `obs` | roster-blind, designated target, roster-informed T1 and T2, observed |
| `r1_3`, `r4_10`, `r11` | targets ranked 1 to 3, 4 to 10, 11 or lower among the eligible standing reviewers of the earlier rosters |
| `N`, `Z`, `P` | evaluations in which no listed reviewer is within reach; some are, none among the three best matches; at least one among the three |
| `D1`, `D2` | reach by rank, a descriptor of the design; the shares of N, Z and P and the agreement of two ways of choosing, a diagnostic |
| `adv` | fit advantage: the mean fit of the three best-matched reviewers minus the mean of all scored standing reviewers at the meeting |
| `mq` | the similarity measure of the protocol (Section 3.3); `top3`, `m10`, `m20` and `m50` were compared with it |
| `names` (`SCHOOL`, in `freeze.json`) | the school table with the four institution names of the award files read as listed institutions, now the only one |
| `strict` (`UNDATED`) | an award record without a notice date counts only if its fiscal year ended before the due date |
| `the existing program` (in messages) | the scripts of `src/` and of `supplementary/outside_co_pis/` whose statements are followed |

## Inputs

After the steps of [src/build/README.md](../../build/README.md) and `common_team.py`, `ties.py` and `due_ties.py` of
[`outside_co_pis/`](../outside_co_pis/README.md). Beside their tables the scripts read:

| Input | Where |
|---|---|
| ExPORTER project files, fiscal years 2010 to 2024 | `EXPORTER`: the 15 files that `data/sources.csv` lists under `$EXPORTER`, alone in their folder |
| ExPORTER project files, fiscal years 2009 and 2025 | `EXPORTER_ADDED`: the two files that `data/sources.csv` lists under `$EXPORTER_ADDED` (retrieved 2026-12-27), in a folder of their own |
| School table | `work/out/dept_rule/pi_dept.parquet` of `src/dept_base.py`. The SHA-256 of its rows as text (`school_rows` in `base.py`) is `c0fef2a15b7e7006d69ddf01884b720fad8e1ce1e3c0f444242da08a56e5e185` |
| OpenAlex snapshot | `OPENALEX`, as in `src/paths.py` |
| SPECTER2 | the model revisions of `src/build/embed_full.py` |

## Commands

```bash
D=src/supplementary/counterfactual_recruitment
T=work/out/supplementary/counterfactual_recruitment
export OPENALEX=/path/to/openalex EXPORTER=/path/to/exporter EXPORTER_ADDED=/path/to/exporter_2009_2025

# papers, award records, applications and candidates
for t in $(seq 0 15); do uv run python -I $D/cluster/scan_works.py $t 16; done
uv run python -I $D/cluster/tables.py

# author records for scientists who have none, then their papers and the tables again
uv run python -I $D/cluster/link_prep.py
ALLP=1 uv run python -I $D/cluster/link_prep.py
for t in $(seq 0 15); do LINKDIR=linkall uv run python -I $D/cluster/ack_scan.py $t 16; done
uv run python -I $D/cluster/link3.py
for t in $(seq 0 15); do NEW_LINKS=2 uv run python -I $D/cluster/scan_works.py $t 16; done
uv run python -I $D/cluster/tables.py

# vectors, similarity, sample and floor
for t in $(seq 0 7); do uv run python -I $D/cluster/embed_new.py $t 8; done                # GPU
uv run python -I $D/cluster/prep_emb.py
for t in 0 1 2 3; do MAXP=300 uv run python -I $D/cluster/simf.py $t 4; done               # GPU
uv run python -I $D/cluster/dcheck2.py
uv run python -I $D/cluster/diagf.py
uv run python -I $D/cluster/floor_round.py

# comparable sets and their record, then outcomes and estimates
UNDATED=strict OUT=freeze FREEZE=1 uv run python -I $D/build_S.py
# freeze_step.py writes $T/freeze/freeze.json; the record of the run in results/ is not rewritten
PROTOCOL_SHA256=$(shasum -a 256 $D/PROTOCOL.md | cut -c1-64) uv run python -I $D/freeze_step.py
uv run python -I $D/test_rules.py
uv run python -I $D/outcome.py                                                             # five minutes
uv run python -I $D/estimate.py
Rscript $D/survey_check.R $T/res/app_coded.csv $T/res/survey.csv

# targets within reach
uv run python -I $D/conditional_targeting.py $D/outcome.py $T/conditional                   # three minutes
uv run python -I $D/conditional_estimates.py $T/conditional/by_application.parquet $T/res/app_level.parquet $T/res/estimates.json results/supplementary/counterfactual_recruitment/conditional
```
