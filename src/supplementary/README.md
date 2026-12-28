# Supplementary analyses

The exclusions made by outside co-PIs, the unit of exclusion, two further comparisons of recruitment at NIH, the paired
counterfactual recruitment comparison, the three exclusions of Fig. 1a, four sensitivity analyses of the cost to the
panel at NIH and two checks of the main analysis.
They read stored tables of the main analysis and write only their own outputs. `text_counts.py` counts what the text of
the paper prints and no other table holds; it runs last ([src/build/README.md](../build/README.md), Section 12).
The first lines of each script define its samples, denominators and columns.

## Exclusions in funded applications, the unit of exclusion, and recruitment at NIH

These four folders have their own README with their scripts and commands.

| Folder | Question | Tables in `results/supplementary/` |
|---|---|---|
| [`outside_co_pis/`](outside_co_pis/README.md) | Which reviewers became ineligible because of co-PIs at other NIH institutions (Fig. 2b), and what did the panel lose? | `outside_co_pis/` |
| [`unit_of_exclusion/`](unit_of_exclusion/README.md) | What does the institutional tie cost when it is drawn at a smaller or a larger unit, at SNSF (Fig. 5a) and NIH, in which fields do actual co-applicants work, and how much of a roster can be named before the deadline? | `unit_of_exclusion/` |
| [`seats_and_sections/`](seats_and_sections/README.md) | Does recruitment from an institution change when it gains or loses a standing seat on the study section, and is it higher from institutions on the actual section than from those on the most similar one? | `seats_and_sections/` |
| [`counterfactual_recruitment/`](counterfactual_recruitment/README.md) | What does a panel stand to lose when an applicant recruits, among scientists whose research is comparable to the observed co-PI's, one who creates an institutional conflict with a designated reviewer, compared with recruiting without regard to the roster (Fig. 4d)? How often does such a scientist exist, and what is the loss when one does? | `counterfactual_recruitment/` |

## The cost to the panel at NIH

The panels hold the three highest-fit reviewers, and the institutional tie is counted by school (`UNIT=school`). Every
choice (who sits on the panel, which institution or reviewer is targeted) is made on one half of each reviewer's papers
and every loss is measured on the other half. Intervals resample study sections 5,000 times with seed 42 (2,000 times in
`known_at_due_date/foresight_temp.csv`, as for Fig. 5c), with one set of draws for all rows of a table, so a difference
is taken inside each draw.

| Folder | Question | Tables in `results/supplementary/` |
|---|---|---|
| `fit_by_rank/` | What does the panel lose when the reviewer ranked second or third by fit leaves alone, and what does that do to the applicant's chance of funding (Fig. 1a)? No intervals. | `fit_by_rank/` |
| `common_sample/` | What do the collaborative tie, the institutional tie and the targeted institutional tie cost on the same applications and with the same denominator? | `common_sample/` |
| `named_reviewer/` | An applicant names one reviewer from the rosters of the year before the due date (the first, second or third by fit, or one at random). How often does the reviewer's institution hold a candidate team member, is the reviewer listed at the meeting, on the panel, and removed from it? What does the panel lose? | `named_reviewer/` |
| `separate_papers/` | What does the targeted tie cost when the institution is chosen on a third set of papers that neither seats the panel nor measures the loss? | `separate_papers/` |
| `known_at_due_date/` | Under earlier rosters (Supplementary Fig. 1 and Fig. 5c), what does the targeted tie cost when the schools of reviewers and candidates, and the reviewers left out of the candidates, are also read from records dated before the due date? | `known_at_due_date/` |

## Checks of the main analysis

| Folder | Question | Tables in `results/supplementary/` |
|---|---|---|
| `review_cycle/` | RePORTER gives no review dates. For how many applications does the application number give the same review cycle as the award dates, and what are the NIH estimates on those applications? `strict.py` also asks that the number lie among those of its own kind. | `review_cycle/` |
| `coauthor_window/` | What are the opportunity and the cost at MRC and SNSF when a coauthored paper counts as a tie for five years instead of three? | `coauthor_window/` |

Both run the scripts of the main analysis unchanged, on fewer applications or on another coauthor flag.

## Commands

Run from the root of the repository, after the steps of [src/build/README.md](../build/README.md). The five shell
scripts make the per-application tables under `work/out/supplementary/`. They start as many processes as
`SLURM_CPUS_PER_TASK` says and were run with 180 GB of memory, `choices.sh` with 120 GB and `by_application.sh` with 96
GB (16 processes for `due_tiers.sh`, 24 for `by_application.sh`, which takes a minute, 32 for `choices.sh`, 48 for the
other two, up to 18 minutes each); `PY` names another Python command where uv is not installed. The Python commands
take seconds on a laptop unless a comment says otherwise.

```bash
ROUTES=work/out/panel_fit_routes_school/nih_by_application.parquet
SECTIONS=work/out/strategic_B/loophole_by_application.parquet
SUPP=work/out/supplementary
OUT=results/supplementary

bash src/supplementary/fit_by_rank/by_application.sh
uv run python -I src/supplementary/fit_by_rank/three_exclusions.py

uv run python -I src/supplementary/common_sample/common_sample.py $ROUTES $SECTIONS $OUT/common_sample

bash src/supplementary/named_reviewer/due_tiers.sh
bash src/supplementary/named_reviewer/named_pools.sh
uv run python -I src/supplementary/named_reviewer/named_full.py $SUPP/named_reviewer/pools_by_application.parquet $SECTIONS $OUT/named_reviewer
uv run python -I src/supplementary/named_reviewer/named_variants.py $SUPP/named_reviewer/pools_by_application.parquet $SECTIONS $OUT/named_reviewer/named_full_long.csv $OUT/named_reviewer

bash src/supplementary/separate_papers/three_parts.sh
cp $SUPP/separate_papers/third_summary.txt $OUT/separate_papers/
uv run python -I src/supplementary/separate_papers/parts_tables.py $SUPP/separate_papers/parts_by_application.parquet $ROUTES $SECTIONS results/nih/panel_fit/routes/foresight_temp.csv $OUT/separate_papers

bash src/supplementary/known_at_due_date/choices.sh  # also writes $OUT/known_at_due_date/foresight_temp.csv
uv run python -I src/supplementary/known_at_due_date/common_sample.py $ROUTES $SECTIONS $SUPP/known_at_due_date/by_application.parquet $OUT/common_sample/gradient_long.csv $OUT/known_at_due_date/common_sample.csv

uv run python -I src/supplementary/review_cycle/cycles.py
uv run python -I src/supplementary/review_cycle/same_cycle.py     # one minute
uv run python -I src/supplementary/review_cycle/strict.py

uv run python -I src/supplementary/coauthor_window/pairs.py mrc   # reads the papers of the fit stages; up to 64 GB
uv run python -I src/supplementary/coauthor_window/pairs.py snsf  # two minutes
uv run python -I src/supplementary/coauthor_window/five_years.py  # 15 minutes
```

The per-application tables hold application numbers and person keys and are not distributed. Coded copies of the tables
behind `common_sample/`, `named_reviewer/` and Fig. 2b (`outside_co_pis/`) are available on request
([data/README.md](../../data/README.md), Section 4).
`src/local/from_tables.sh` recomputes them from these copies, except Fig. 2b, which is the mean of two columns. The
others need the working tables.
