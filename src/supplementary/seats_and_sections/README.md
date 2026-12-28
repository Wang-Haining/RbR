# Standing seats and similar study sections (NIH)

Two comparisons beside the main one at NIH. `seat_*` compares recruitment from an institution before and after it gains,
or loses, a standing seat on a study section. `section_*` compares institutions recently listed on the study section that
reviewed the application with those recently listed on the most similar section of the same integrated review group.
Tables go to `results/supplementary/seats_and_sections/`, application-level tables with person keys to
`work/out/supplementary/seats_and_sections/tables/`; the latter are not distributed.

| Script | Gives | Tables |
|---|---|---|
| `cluster/c0_tables.py` to `cluster/c4_pairs.py` * | applications, rosters, awards, project costs and bylines in compact form | (application-level) |
| `seat_events.py` | every gain and loss, its window and the matched institutions | `seat_events` |
| `seat_cells.py`, `seat_people.py` | recruitment by section, due date and institution; the reviewers behind each change | (application-level) |
| `cluster/c5_rosters.py` * | the three most similar sections; fit of the reviewers on their rosters (`neighbor`) and of those behind a gain or loss (`events`) | (application-level) |
| `seat_estimate.py` | the change in recruitment, by round and overall | `seat_estimates`, `seat_rounds` |
| `seat_gap.py` | the gap to the matched institutions before the change and after it | `seat_gap` |
| `seat_rank.py` | the change by the rank of the reviewer behind it, and ranks 1 to 3 minus ranks 4 and beyond | `seat_rank` |
| `seat_marks.py` | returns, moves and institutions seated elsewhere in the review group | `seat_marks` |
| `seat_panel.py` | one regression over all institutions at risk, sections and rounds | `seat_panel` |
| `seat_context.py`, `seat_precision.py`, `seat_checks.py` | awards and papers around the change; the smallest change that can be detected; agreement with the main comparison | `seat_context`, `seat_precision`, `seat_checks` |
| `section_units.py`, `section_members.py`, `measures.py`, `network.py` | institutions on either roster, with their funding, field and collaboration measures | (application-level) |
| `section_estimate.py` | match of the sections, counts and the adjusted differences; `_123` uses the three most similar sections | `section_match`, `section_counts`, `section_estimates` |

\* needs the raw tables or the embeddings and a cluster; the others run on a laptop. `base.py`, `seat_lib.py` and
`section_lib.py` are shared.

**Reading the tables.** `applications_before` and `applications_after` count pairs of application and institution, so an
application can count toward several changes. The rates are averages over changes, weighted by n0 n1 / (n0 + n1), and
differ from the ratio of the counts. For a gain, the matched institutions are not recently listed at any due date of the
window. For a loss, they are recently listed at every due date. The two sets of estimates therefore have different
comparisons. `lo` and `hi` resample the 37 review groups, `section_lo` and `section_hi` study sections, 2,000 draws, seed 42.

| In names and labels | Meaning |
|---|---|
| `entry`, `exit` | a gain and a loss of a standing seat |
| `lineage group` | integrated review group (`results/nih/use_exante/section_groups.csv`) |
| `others`; `not a member of the section` | without co-PIs who ever held a standing seat on the section, whose own applications go to another section |
| `A only`, `N only` | recently listed on the actual section only, on the similar section only |
| `test B`, `P2` | the main comparison, by earlier rosters; the comparison before and after a seat |
| `member` | a standing reviewer |

## Commands

After the steps of [src/build/README.md](../../build/README.md) and `src/use_exante/section_groups.py`. Two inputs come
from other folders and go to the application-level folder: `section_group.parquet` is `section_groups.csv` with the
columns `code`, `irg` and `how` (`assigned_by`), and `app_vectors.parquet` is `work/emb/specter2/apps.parquet`.
`measures.py` and `network.py` are run here with a table of units; without one they measure the institutions of the main
comparison, which takes these measures from `src/use_exante/` instead.

```bash
D=src/supplementary/seats_and_sections
uv run python -I $D/cluster/c0_tables.py                                                  # cluster, as the next four
for t in $(seq 0 15); do uv run python -I $D/cluster/c1_bylines.py $t 16; done            # OPENALEX
EXPORTER=/path/to/exporter uv run python -I $D/cluster/c2_exporter.py
uv run python -I $D/cluster/c3_history.py
uv run python -I $D/cluster/c4_pairs.py

for s in seat_events seat_cells seat_people; do uv run python -I $D/$s.py; done
for t in $(seq 0 7); do uv run python -I $D/cluster/c5_rosters.py events $t 8; done       # cluster
for t in $(seq 0 11); do uv run python -I $D/cluster/c5_rosters.py neighbor $t 12; done   # cluster
for s in seat_estimate seat_gap seat_rank seat_marks seat_panel seat_context seat_precision seat_checks; do uv run python -I $D/$s.py; done

for k in 1 2 3; do
  uv run python -I $D/section_units.py $k
  for t in 0 1 2 3; do uv run python -I $D/measures.py section_units_$k.parquet section_measures_${k}_$t.parquet $t 4; done
  uv run python -I $D/network.py section_units_$k.parquet section_network_$k.parquet
done
uv run python -I $D/section_members.py 1 2 3
uv run python -I $D/section_estimate.py 1
uv run python -I $D/section_estimate.py 1 2 3
```
