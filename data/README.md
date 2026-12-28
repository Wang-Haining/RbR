# Data

The study links public records. This page says where each comes from and which tables are available on request.

The repository holds no source records: the rosters name the members of review committees, some files are large, and the
terms of the publishers differ, so each source is given with its address and the date it was read.

## 1. Review scores

The incentive calculation (`src/exclusion/`) reads three public files. Put them in one folder under the names below and
set `REVIEW_PUBLIC` to that folder. All three were retrieved on 6 December 2026.

| File under `$REVIEW_PUBLIC` | Data set | Described in | What it supplies |
|---|---|---|---|
| `erosheva_nih/NIH-public-data_Erosheva-et-al.csv` | OSF, [doi:10.17605/OSF.IO/4D6RX](https://doi.org/10.17605/OSF.IO/4D6RX), file version 1 of 22 April 2020, [download](https://osf.io/download/8vjns/) | Erosheva et al. 2020, *Science Advances*, [doi:10.1126/sciadv.aaz4868](https://doi.org/10.1126/sciadv.aaz4868) | NIH: how reliable one reviewer's score is, how scores spread on the scale of 1 to 9, and how scores before and after discussion are related |
| `gallo2016/gallo2016_S1.csv` | S1 File, [doi:10.1371/journal.pone.0165147.s002](https://doi.org/10.1371/journal.pone.0165147.s002), 21 October 2016; the publisher serves it as `pone.0165147.s002.csv` | Gallo et al. 2016, *PLOS ONE*, [doi:10.1371/journal.pone.0165147](https://doi.org/10.1371/journal.pone.0165147) | An unnamed US funding program, reviewed by the American Institute of Biological Sciences: how the score and its noise change with a reviewer's expertise |
| `norway/grant_peer_review_241026.csv` | Kaggle, [doi:10.34740/kaggle/ds/5963279](https://doi.org/10.34740/kaggle/ds/5963279), version 1 of 2024; Kaggle asks for a free account | Hesselberg et al. 2026, *PLOS ONE*, [doi:10.1371/journal.pone.0356108](https://doi.org/10.1371/journal.pone.0356108) | Research Council of Norway: scores of external experts beside those of the panel on the same application |

The NIH file lists a review that belongs to two of its study groups once under each group. `src/exclusion/reviews.py`
keeps one row per application and reviewer.

## 2. Records read through a service or a snapshot

| Source | Address | Version or date read | Read by (`src/`) |
|---|---|---|---|
| NIH study-section rosters: 308 committees, 6,827 meetings, 2014 to 2026 | https://public.era.nih.gov/pubroster | 3 December 2026 | `build/scan_cids`, `build/fetch_shard` |
| NIH RePORTER, award records | https://api.reporter.nih.gov/v2/projects/search | 6 October 2026 | The two start tables described below |
| NIH RePORTER, project terms (RCDC) | the same address | 4 December 2026 | `build/rcdc_fetch` |
| OpenAlex snapshot, authors and works | `s3://openalex`, https://help.openalex.org/access/snapshot/ | Release of 25 June 2026 | `build/oa_authors_full`, `build/oa_works_full`, `build/copi_works_scan`, `build/collab_works`, `build/bbsrc_fit`, `mrc_fit`, `snsf_fit`, `snsf_apps`, `uk_unified/bbsrc_pairs`, `use_exante/history_papers`, `supplementary/seats_and_sections/cluster/c1_bylines` |
| Research Organization Registry, affiliation matching | https://api.ror.org/v2/organizations | 3 December 2026 | `build/ror_full`, `build/ror_retry2` |
| Gateway to Research, awards of BBSRC and MRC | https://gtr.ukri.org/gtr/api/ | 5 to 10 December 2026 | `build/bbsrc_apps`, `uk_gtr_fetch`, `mrc_gtr_fetch` |
| SPECTER2, base and proximity adapter | https://huggingface.co/allenai/specter2_base, https://huggingface.co/allenai/specter2 | Revisions `3447645e1def9117997203454fa4495937bfbd83` and `2081559630a80fc5851d8f798a05ba81e9468089` | `build/embed_full`, `build/bbsrc_fit`, `mrc_fit`, `snsf_fit`, `uk_unified/bbsrc_pairs` |
| MedCPT, article encoder | https://huggingface.co/ncbi/MedCPT-Article-Encoder | Revision `d05a736da4bb84ee4057b7f7999485be6ed85465` | `build/embed_full` |

**OpenAlex.** The public bucket holds one release at a time: the quarterly release replaces the one before it, so the
release of June 2026 can no longer be downloaded there. OpenAlex keeps dated archives for its paying members. A rebuild
from a later release gives slightly different matches of people and papers (Section 5).

**The two NIH start tables.** `REPORTER_AWARDS` and `REPORTER_PI_LINKS` were made with the public repository
https://github.com/Wang-Haining/zeitgeber:

| Table | Content | Made by |
|---|---|---|
| `REPORTER_AWARDS` (parquet, 278,303,730 bytes) | RePORTER records of new and renewal awards: R01 and R37 of fiscal years 2008 to 2026, other research and career awards of 2014 to 2026 | `python -m pulse.reporter` |
| `REPORTER_PI_LINKS` (parquet, 1,741,969 bytes) | Links from the PIs' RePORTER profile numbers to OpenAlex authors: 98,834 from papers that acknowledge the PI's own award, and 24,696 by name and institution among the last authors of bioRxiv and medRxiv preprints | `python -m pulse.pi_design link`, on the tables of `src/pulse/oa_dump.py` |

## 3. Source files

[`sources.csv`](sources.csv) has one row for each of the 429 files that were read as files: the path at which the scripts
expect it, its address, the date of the capture for archived pages, the date it was retrieved, its size and its SHA-256.
An address with `id_` after the date opens the archived page as it was captured.

| Group | Files | Publishers' pages |
|---|---|---|
| NIH | 17 ExPORTER project files (fiscal years 2010 to 2024 under `$EXPORTER`; 2009 and 2025 under `$EXPORTER_ADDED`, read only by `src/supplementary/counterfactual_recruitment/`) and the page that lists the standing study sections | https://reporter.nih.gov/exporter, https://grants.nih.gov/StudySections/StandingStudySections |
| BBSRC | 25 attendance lists, 13 workbooks of awarded grants, 74 archived pages of Research Committees A to E and 10 of the Pool of Experts | https://www.ukri.org/publications/research-committee-membership-bbsrc/, https://www.ukri.org/publications/awarded-research-grants/, Internet Archive |
| MRC | 154 archived membership pages of the four research boards (December 2016 to March 2023), 83 workbooks of funding decisions and 3 archived pages of closing dates | https://www.ukri.org/about-us/mrc/board-and-panel-membership/, https://www.ukri.org/publications/infections-and-immunity-board-funding-decisions/ and the same page of each other board, https://mrc.ukri.org/funding/deadlines/, Internet Archive |
| SNSF | 12 annual and Profile reports (2013 to 2024), 17 news items on elections to the Research Council, the list of members of the evaluation bodies and three open data files | https://www.snf.ch, https://data.snf.ch/datasets, Internet Archive |

BBSRC's closing dates are written out in `src/bbsrc_dates.py`, from the application-deadline pages of BBSRC
(https://bbsrc.ukri.org/funding/apply/deadlines/, archived copies) and UKRI.

**Terms the publishers state.** OpenAlex and ROR data are CC0. The SNSF Data Portal and the Norwegian review file are CC
BY-SA 4.0, and the S1 File of Gallo et al. is CC BY. Most content of the UKRI website is CC BY-NC-SA 4.0, with
the biographies and declarations of interest of board and panel members among the exceptions. The OSF project of the NIH
review file states no license.

## 4. Coded tables, on request

The coded tables hold the application-level data behind the estimates in the paper. Every application, meeting,
reviewer, investigator, award and institution is replaced by a code, and names of people, titles and abstracts are left
out. The other columns, among them study sections and due dates, are unchanged, so a statistic computed from these
tables equals the one computed from the working tables. `src/build/export.py tables` writes them, with `manifest.csv`,
which gives the rows, size and SHA-256 of each file. The code book is not distributed.

The tables are available for replication under the terms in the paper's Data availability statement. Put them into this
folder and run the commands under [With the coded tables](../src/README.md#with-the-coded-tables). Below, file names have
no suffix.

| Tables | One row is | They recompute | Public files also needed |
|---|---|---|---|
| `nih/panel_fit/panel_fit_by_application`, `nih/strategic_institution/` | An application: fit of its panel with and without the highest-fit reviewer | Fig. 3 | The review scores of Section 1 |
| `nih/validate_v1`, `nih/validate_v2` | An application and a measure of fit | Fig. 1c, Extended Data Fig. 3 | None |
| `work/out/panel_fit_routes_*/`, `work/out/strategic_B/`, `bbsrc/price_by_application` | An application, a way of forming the panel and a tie | Figs. 2a, 5b and 5c, Supplementary Fig. 1, Extended Data Table 3 | None |
| `work/out/supplementary/outside_co_pis/events_by_application` | An application: whether it has a co-PI at another institution, and whether that institution alone makes a reviewer on the meeting roster ineligible | Fig. 2b | None |
| `nih/named_reviewer/` | An application and a reviewer named from the rosters before the due date | Fig. 2c, Extended Data Fig. 5b, c | None |
| `work/out/use_exante/`, `work/out/use_members/` | An application and an institution on the rosters before the due date | Fig. 4b (main analysis), the NIH row of Fig. 4c, Extended Data Table 4 without most of its robustness rows | None |
| `work/out/use_exante/records/history` | The same pairs, with the institution's earlier funding, field and collaboration as differences from the mean of the application | Fig. 4b (both models), the further adjusted rows of Extended Data Table 4 and their Supplementary Table | None |
| `nih/strategic_all/`, `uk_use/`, `snsf/use_rows` | An application and the institution of a reviewer, committee member or council member | Fig. 4c for BBSRC and SNSF, the NIH test by attendance on all funded applications | None |
| `nih/strategic/`, `nih/copi_A/`, `nih/copi/` | An application and a reviewer's institution; a co-PI | The NIH test by attendance, what that test can detect | None |
| `nih/analysis/` | An application and a standing reviewer | Extended Data Fig. 4 | None |
| `nih/strategic/loophole_by_application`, `bbsrc/`, `mrc/` and `snsf/opportunity*`, `nih/collab/`, `work/out/school_rule*/` | An application and the candidate team members | Extended Data Fig. 5a (with `work/out/strategic_B/`, the study sections, for the NIH intervals), shares with a candidate | None |
| `nih/panel_fit/noisy_by_application`, `nih/panel_fit/temp_by_application`, `nih/exante*/`, `nih/rcdc/`, `bbsrc/apps`, `bbsrc/pairs` | An application | Checks in the Supplementary Information | None |

The share of applications with a candidate is the mean of `reachable` (NIH), `t_two` (BBSRC and MRC) or `target` (SNSF)
in the tables of opportunity. Fig. 2b is the mean of `d_main` (standing and temporary reviewers) and of `d_std_main`
(standing reviewers) over the rows of `events_by_application` with `a`, a co-PI at another institution. Three other
shares in the text are the mean of `temp_as_close` in `nih/strategic/loophole_by_application` (a temporary reviewer fits
at least as closely as the highest-fit reviewer, 37.4%), the mean of `d1` over the rows with `linked` in
`nih/collab/distance_calibration` (a co-PI had published with the team, 70.0%), and the share of rows with `no_ror` above
zero in `work/out/use_exante/records/history` (the institution has no ROR identifier, 8.6%). Fig. 1b, Extended Data
Fig. 1 and Extended Data Tables 1 and 2 count the source records, Figs. 1a and 5a need the working tables at NIH and
SNSF, and Fig. 4d needs those at NIH; `results/` holds their numbers.

The workbook in which 1,396 assignments of co-PIs to institutions were checked by hand names the co-PIs, so it stays with
the linked tables that are not distributed; `results/nih/copi/` holds its counts.

## 5. Linking people again

The links between reviewers, applicants, institutions and papers can be rebuilt from public sources with
[src/build/README.md](../src/build/README.md). A rebuild will not return exactly the same links, for five reasons:

1. **Sources change.** OpenAlex replaces its public snapshot every quarter, and the roster site, RePORTER, Gateway to
   Research and ROR are updated all the time.
2. **The NIH start tables come from another repository** (Section 2), and the links by name and institution depend on
   its list of preprints.
3. **The institutions of some co-PIs rest on judgment.** A language model read the papers and awards of each co-PI and
   proposed the institution at the due date (OpenAI Codex CLI, model `gpt-6.2-astra`, `src/build/copi_label.py`), and
   1,396 assignments were then checked by hand. Neither step returns exactly the same answers when repeated. The final
   assignments are in the coded table `nih/copi/copi_labels_final.parquet`.
4. **Rules made by hand** settle names that automatic matching misses. They are in the code: `src/bbsrc_orgs.py`,
   `src/snsf_units.py` and the lists `PATTERN` and `DUAL` of `src/uk_unified/uk_use_unified.py`.
5. **Some choices follow the order of the rows**, which DuckDB does not fix. When two OpenAlex authors fit a person
   equally well, the order can decide which one is kept. A paper goes into one random half or the other by its position in
   the table of papers. A new extraction may therefore keep another tied author and draw other halves.

The coded tables and `results/` hold the numbers of the study as they were computed.
