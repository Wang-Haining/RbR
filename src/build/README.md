# Rebuilding the results from the source records

This page gives the order in which the scripts of `src/` turn the public records of [`data/`](../../data/) into
`results/` and the coded tables. Nothing here is needed to read the results or to recompute them from the coded tables;
the [README of `src/`](../README.md) covers that. A rebuild gives slightly different links between people and papers, for
the reasons in Section 5 of [`data/`](../../data/).

## Before you start

Install the extra packages with `uv sync --extra build`, and have `pdftotext` (Poppler) on the path. Set the outside
locations:

```bash
export OPENALEX=/path/to/openalex                # the snapshot; holds data/parquet/works and data/parquet/authors
export REPORTER_AWARDS=/path/to/awards.parquet   # the two NIH start tables, Section 2 of data/README.md
export REPORTER_PI_LINKS=/path/to/pi_links.parquet
export EXPORTER=/path/to/exporter                # projects_2010.zip to projects_2024.zip
export REVIEW_PUBLIC=/path/to/review_scores      # Section 1 of data/README.md
```

Put the files of `data/sources.csv` at the paths it lists. The working tables go to `work/`, `work_bbsrc/`, `work_mrc/`
and `work_snsf/`. They name people, so keep them out of git:

```bash
mkdir -p work/{in,tmp,emb,copi,out/{snsf,panel_fit_routes_pub},uk_unified/{past,in/{bbsrc,mrc}}}
mkdir -p work_bbsrc/{in,out,out_pub} work_mrc/{in,out,fit/{in,out}} work_snsf/{out,fit/{in,out}}
```

The commands below run from the root of the repository and use a short form:

```bash
py() { uv run python -I "$@"; }
```

The settings before a command (`COPI`, `UNIT`, `USE_PAST` and others) and the folder names that follow from them are
explained under [Names in the code](../README.md#names-in-the-code). The first lines of each script name its settings and
the files it reads and writes. With `COI_DRY=300`, the scripts that need much memory make a small test run; set
`COI_WORK` to a test folder for it.

**Time and memory.** Most steps take minutes on a laptop. These need a large machine:

| Step | Cores | Memory | Time |
|---|---|---|---|
| `oa_authors_full` | 24 | 160 GB | 1.4 hours |
| `oa_works_full`, `collab_works` | 32 | 220 GB | 5 minutes each |
| `embed_full`, four shards for each of two models | 8 and a GPU | 96 GB | 12 minutes a shard on an H100 |
| `metrics_full`, `validate_full` | 16 | 220 GB | 40 to 50 minutes each |
| `split_scores`, `school_rule` | 8 | 200 GB | 25 minutes each |
| `strategic_full` | 8 | 100 GB (200 GB with the whole institution as the unit) | 10 to 25 minutes a run |
| `exante`, `exante_full_roster` | 4 | 150 GB | 12 and 26 minutes |
| `use_members`, `use_prior` | 8, 16 | 100 GB, 130 GB | 25 and 20 minutes |
| `panelfit_nih`, `panelfit_noisy`, `panelfit_team_check` | 48 | 180 GB | 70, 7 and 6 minutes |
| `collab_candidates`, `collab_distance`, `collab_timing`, `collab_aim` | 4 to 16 | 96 to 160 GB | 3 to 10 minutes each |
| `bbsrc_fit`, `mrc_fit`, `snsf_fit`: `match` and `works` | 8 | 64 GB | 4 to 18 minutes each |

`SLURM_CPUS_PER_TASK` sets the number of processes of the scripts that start several (4 without it). The requests to
public sites are spaced at one a second or slower, so the rosters and the UK award records take hours.

## 1. NIH rosters and awards

```bash
py src/build/scan_cids.py 100000 106100          # may be split: the ranges are independent
py src/build/committee_list.py
for s in 0 1 2 3 4 5 6 7; do py src/build/fetch_shard.py $s 8; done    # the parser is fetch_rosters.py
py src/build/assemble.py
py src/build/sep_share.py
py src/build/multi_pi_extract.py
py src/build/pi_org_extract.py
py src/build/rcdc_fetch.py
```

## 2. NIH institutions

Institution names are matched with the ROR service in two passes. `coi_common.py` and `copi_evidence.py` read every
file named `work/in/ror_cache*.json`, so the parts are moved away before the final answers take that name.

```bash
for s in 0 1 2 3; do py src/build/ror_full_shard.py $s 4 inst_strings.txt org_strings.txt; done    # or ror_full.py
py src/build/ror_merge.py first
for s in 0 1 2 3; do py src/build/ror_retry2.py $s 4; done
py src/build/ror_merge.py second
py src/build/ror_filter.py
mkdir -p work/in/ror_parts && mv work/in/ror_cache*.json work/in/ror_parts/
cp work/in/ror_final2.json work/in/ror_cache.json
py src/build/canon_build.py work/in/rosters.csv work/in/pi_org.parquet work/in/canon.json
py src/build/section_irg.py
py src/build/data_counts.py
```

## 3. NIH people, papers and fit scores

```bash
py src/build/oa_authors_full.py
py src/build/oa_pick_full.py
py src/build/check_match.py
py src/build/oa_works_full.py
for m in specter2 medcpt; do for s in 0 1 2 3; do py src/build/embed_full.py $m $s 4; done; done
py src/build/metrics_full.py                     # one row per application and reviewer of its meeting
py src/build/grant_ties_full.py
py src/build/validate_full.py
```

## 4. Institutions of NIH team members

The award records name an institution for about half of the co-PIs at the due date. For the others, a language model
chooses among the institutions that the co-PI's papers and awards support, and part of its choices is checked by hand.

```bash
py src/build/copi_gap.py
for k in "" known; do
  py src/build/copi_targets.py ${k:+$k}
  for t in $(seq 0 31); do py src/build/copi_works_scan.py $t 32 ${k:+$k}; done
  py src/build/copi_works_slim.py ${k:+$k}
  py src/build/copi_evidence.py ${k:+$k}
done
mkdir -p work/copi
cp work/out/{copi_cases,copi_cases_known}.jsonl work/out/{copi_works_slim,copi_works_slim_known,copi_gap}.parquet work/copi/
cp work/in/{canon,ror_cache}.json work/copi/
for k in "" --known; do for s in prep run merge; do py src/build/copi_label.py $s ${k:+$k}; done; done
py src/build/copi_review_package.py              # the workbook for the check by hand
py src/build/copi_final.py                       # reads the checked workbook and the notes to it from work/copi/
cp work/copi/copi_labels_final.parquet work/in/copi_labels.parquet
for c in rule B A; do COPI=$c py src/build/app_inst.py; done
```

The assignments behind the paper are in `data/nih/copi/copi_labels_final.parquet`, with codes in place of the NIH
profile numbers. The next steps join on the profile numbers, so a rebuild goes on with the labels of its own run.

## 5. NIH with the whole institution as the unit

These runs supply the starting tables of the analysis by school, the fits of the incentive calculation and the scores
from two halves of each reviewer's papers.

```bash
export COPI=B
py src/build/strategic_full.py
py src/build/exante_full_roster.py
py src/build/split_scores.py
py src/build/panel_fit.py
py src/build/exporter_alias.py                   # four institution names that ExPORTER spells differently
py src/dept_base.py                              # the school table
py src/build/collab_works.py
py src/build/collab_candidates.py
py src/build/collab_distance.py
USE_PAST=1 py src/build/strategic_full.py
USE_PAST=1 USE_ALL=1 py src/build/strategic_full.py
```

## 6. NIH by school, the main analysis

```bash
py src/school_rule.py
py src/build/school_target_flags.py src/school_rule.py
py src/build/distance_school.py work/out work/out/collab_school/distance_opportunity.csv
export UNIT=school
for c in B A; do COPI=$c py src/build/analysis_nih.py auto; done
py src/build/enrich_collab.py specter2
py src/build/panel_fit_temp.py
py src/build/rcdc_fit.py
py src/build/cross_fit.py
py src/build/exante.py
py src/build/exante_full_roster.py
export USE_PAST=1
for c in B A; do COPI=$c py src/build/strategic_full.py; done
py src/build/distance_benchmark.py work/out work/out/strategic_B/loophole_by_application.parquet work/out/collab_school/distance_benchmark.csv
USE_SYM=1 py src/build/strategic_full.py
USE_ALL=1 py src/build/strategic_full.py
py src/build/use_balance.py
py src/opportunity_rank.py nih
py src/build/collab_timing.py
py src/use_samples.py
py src/collab_timing_fit.py
py src/build/collab_aim.py
py src/collab_aim_joined.py
py src/build/use_flow_counts.py
```

The test for use with both groups read from the rosters before the due date:

```bash
USE_ALL=1 py src/build/use_members.py
py src/build/use_history.py
py src/use_exante/units.py
PAIRS=work/out/use_exante/pairs.parquet py src/build/use_prior.py
py src/use_exante/estimates.py
unset USE_PAST UNIT COPI
```

Two folders continue from here and give their own commands: [src/use_exante/](../use_exante/README.md) for the rest of
this test, with Fig. 4b and the NIH row of Fig. 4c, and
[src/supplementary/outside_co_pis/](../supplementary/outside_co_pis/README.md) for Fig. 2b, from which
[src/supplementary/counterfactual_recruitment/](../supplementary/counterfactual_recruitment/README.md) continues for
Fig. 4d. The baseline characteristics (Extended Data Table 1) follow the first of them:

```bash
py src/build/table1_counts.py work/out/use_exante/records/due_all_funded.parquet work/out/open/table1/table1.csv
```

## 7. BBSRC

```bash
for f in work_bbsrc/in/raw/*.pdf; do pdftotext -layout "$f" "${f%.pdf}.txt"; done
py src/build/bbsrc_apps.py
py src/build/bbsrc_rosters.py
py src/build/bbsrc_core.py
py src/build/bbsrc_pool.py
for s in match works embed price; do py src/build/bbsrc_fit.py $s; done
py src/build/bbsrc_split_scores.py
py src/build/bbsrc_opportunity.py
py src/build/bbsrc_opportunity_core.py
```

## 8. MRC

```bash
py src/mrc_rosters_fetch.py                      # writes the archived pages that data/sources.csv lists
py src/mrc_rosters.py
py src/mrc_outcomes.py
py src/mrc_deadlines.py
py src/mrc_gtr_fetch.py
py src/mrc_gtr_fetch.py pool
py src/mrc_apps.py
for s in match works embed use; do py src/mrc_fit.py $s; done
py src/mrc_opportunity.py
```

## 9. SNSF

```bash
py src/snsf_rosters_api.py                       # the list of members; snsf_rosters_fetch.py gets a file by its address
py src/snsf_rosters_parse.py
py src/snsf_units.py
py src/snsf_apps.py
for s in match works embed use valid; do py src/snsf_fit.py $s; done
py src/snsf_opportunity.py
SNSF_PAST=1 py src/snsf_use.py
```

## 10. Cost to the panel at the four funders

One half of each reviewer's papers chooses the panel and the institution, and the other half measures the loss.

```bash
for f in mrc snsf; do py src/funders_split_scores.py $f; py src/panelfit_funders.py $f; done
py src/panelfit_bbsrc.py
UNIT=school COPI=B py src/panelfit_nih.py
UNIT=school COPI=B py src/panelfit_noisy.py
UNIT=school COPI=B py src/panelfit_team_check.py
UNIT=school py src/panelfit_team_shares.py
UNIT=school py src/panelfit_edge.py
UNIT=school py src/panelfit_sums.py
UNIT=school py src/panelfit_benchmark.py
UNIT=school py src/panelfit_temp_split.py
UNIT=school py src/panelfit_foresight_temp.py
py src/panelfit_bbsrc_common.py
py src/snsf_breadth.py
N=work/out/panel_fit_routes_school; P=work/out/panel_fit_routes_pub
py src/panelfit_pc.py NIH $N/nih_by_application.parquet $N/nih_pc_table.csv
for f in BBSRC MRC SNSF; do
  k=$(echo $f | tr A-Z a-z); py src/panelfit_pc.py $f $P/${k}_by_application.parquet $P/${k}_pc_table.csv
done
```

## 11. Use at BBSRC and MRC

`src/uk_gtr_fetch.py` stores the people and organizations of every BBSRC award. The commands that follow it are in
[src/uk_unified/README.md](../uk_unified/README.md).

## 12. Tables, results and coded tables

`export.py tables` also codes tables of the supplementary analyses and of the NIH test by earlier rosters, so the shell
scripts of [src/supplementary/README.md](../supplementary/README.md), `src/use_exante/all_funded.py` and
`src/supplementary/outside_co_pis/counts.py` come first.

```bash
for f in bbsrc mrc snsf; do py src/opportunity_rank.py $f; done
py src/table1_funders.py work/out/table1/table1_funders.csv
UNIT=school py src/build/export.py tables        # data/, and the code book in work/
bash src/local/use_derived.sh
UNIT=school py src/build/export.py aggregates    # results/
```

What remains runs on `data/` and `results/`: the commands under
[With the coded tables](../README.md#with-the-coded-tables) and the tables of the supplementary analyses. Two programs
come last, because they count rows of the tables of all the others:

```bash
py src/flow_funders.py results/table1_funders/flow.csv     # Extended Data Fig. 2
py src/supplementary/text_counts.py                        # counts that the text prints; needs REVIEW_PUBLIC
```

`text_counts.py` also reads the two tables of the initial sample of the validation (`work/out/validate_seed_old/`), which
was drawn with another seed and is kept in the authors' archive.

## Comparing a rerun

- Sums over many rows can differ from the 14th digit on between machines and library versions.
- Parquet files written by different versions of pyarrow differ in bytes with equal content, and some tables come in no
  fixed order of rows. Compare them after sorting.
- Where two papers of a reviewer hold the same random number, NumPy sorts them in different orders on processors with
  and without AVX-512. In the half scores of NIH this changes one split of one reviewer.
