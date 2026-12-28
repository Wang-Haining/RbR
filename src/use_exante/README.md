# Recruitment at institutions with a reviewer in office (NIH)

Two tests share one model (`model.py`). **By earlier rosters** (Fig. 4b and the NIH row of Fig. 4c): an institution is
listed when it had a standing reviewer on the rosters of the year before the due date, and off-roster when its last
standing seat was one to three years before that date; nobody has to attend the review meeting. **By attendance**
(Extended Data Table 4): the listed institutions are those of the standing reviewers at the review meeting.
`units.py` forms both sets of institutions and `estimates.py` the first table; the scripts below need them and the steps
of [src/build/README.md](../build/README.md). Tables go to `results/nih/use_exante/`, application-level tables to
`work/out/use_exante/`.

| Script | Gives | Tables |
|---|---|---|
| `records.py` * | awards, schools and rosters before the due date | (application-level) |
| `all_funded.py` | both tests on every funded application | `all_funded` |
| `bands.py` | bands of fit, contrasts, covariates, review cycles, resamples | `bands`, `band_contrast`, `differences`, `covariates`, `resamples` |
| `items.py` | sample flow, raw rates, wider bands, earlier ties | `flow`, `items` |
| `balance.py` | balance on ten measures, and the tests with them added | `balance`, `balance_adjusted` |
| `blocking.py` | looser rules for the comparison institutions | `blocking` |
| `own_reviewers.py` | applications whose co-PI is a reviewer of the section | `own_reviewers`, `own_reviewers_counts` |
| `evidence.py`, `places.py` | co-PIs placed by records before the due date; other readings of the school | `evidence_*`, `places*`, `schools` |
| `members_by_label.py` *, `labels.py` | high-confidence institution labels only | `labels` |
| `detection_units.py`, `detection.py` *, `detection_table.py` | what the test by earlier rosters can detect | `detection/`, `detection`, `detection_calibrated` |
| `history_sources.py` *, `history_papers.py` * | awards, project costs, rosters and bylines behind the measures of the next rows | (application-level) |
| `section_groups.py` | the review group of every study section, closed ones included | `section_groups` |
| `history_measures.py` * | earlier funding strength, field expertise and collaboration network of every institution in the test | (application-level) |
| `history.py` | Fig. 4b: the test by earlier rosters without and with those measures (Models 1 and 2) | `history`, `history_change`, `history_units` |
| `fig4_numbers.py` | the main analysis of Fig. 4b, the NIH row of Fig. 4c and the unadjusted rates, from the units of the two tests alone | `fig4`, `upper_bound` |
| `table.py` | one table of every estimate | `table` |

\* needs the raw tables or the embeddings and a cluster; the others take up to a few minutes on a laptop.

```bash
C=src/supplementary/review_cycle; D=src/use_exante
for s in cycles strict; do uv run python -I $C/$s.py; done      # the review cycle of each application
uv run python -I $D/records.py                                  # cluster
for c in A B; do COPI=$c uv run python -I $D/members_by_label.py; done    # cluster
for s in all_funded bands items balance blocking own_reviewers evidence places labels fig4_numbers table; do
  uv run python -I $D/$s.py
done
uv run python -I $D/detection_units.py
for t in $(seq 0 19); do TASK=$t uv run python -I $D/detection.py; done    # cluster, up to 40 minutes each
TASK=table uv run python -I $D/detection.py
uv run python -I $D/detection_table.py                          # after src/planted_power_calibrate.py (src/README.md)
EXPORTER=/path/to/exporter uv run python -I $D/history_sources.py                       # cluster
for t in $(seq 0 15); do uv run python -I $D/history_papers.py scan $t 16; done         # cluster, 2 minutes each
uv run python -I $D/history_papers.py tables                                            # cluster
for s in section_groups history_measures history; do uv run python -I $D/$s.py; done
```

With the coded tables in `data/`, `history.py` recomputes both models of Fig. 4b and `fig4_numbers.py` the main analysis
of Fig. 4b and the NIH row of Fig. 4c, for example `COI_WORK=data/work uv run python -I src/use_exante/history.py`.

The bound in `upper_bound.csv` is on the net difference between the two groups, not on the share of applicants who
recruit to exclude a reviewer.
