# Results

Every aggregate table and printed summary behind the paper. Files are named from this folder and scripts from
[`src/`](../src/), without the suffix.

| Item | Files | Written by |
|---|---|---|
| Fig. 1a, and the grays in Fig. 1c | `supplementary/fit_by_rank/` | `supplementary/fit_by_rank/` |
| Fig. 3 | `exclusion/fig4_severity.csv`, `exclusion/fig4_chance.csv` | `exclusion/transfer` |
| Fig. 1b | `nih/analysis/summary.txt`, `bbsrc/`, `mrc/`, `snsf/` | `build/analysis_nih`, `build/bbsrc_fit`, `mrc_opportunity`, `snsf_opportunity` |
| Fig. 1c, Extended Data Fig. 3 | `nih/validation_table.csv` | `build/validate_full`, `validation_table` |
| Fig. 2a, Extended Data Table 3 | `nih/panel_fit/routes/edge_table.csv`, `nih/panel_fit/routes/edge_sums.csv` (numerators and denominators of Fig. 2a), `nih/panel_fit/routes/foresight_temp.csv` (the rows with temporary reviewers) | `panelfit_nih`, `panelfit_bbsrc`, `panelfit_funders`, `panelfit_edge`, `panelfit_sums`, `panelfit_foresight_temp` |
| Fig. 2b | `supplementary/outside_co_pis/exclusions.csv` | `supplementary/outside_co_pis/exclusions` |
| Fig. 2c, Extended Data Fig. 5b, c | `supplementary/named_reviewer/` | `supplementary/named_reviewer/` |
| Fig. 4b | `nih/use_exante/history.csv` (`Model 1` is the main analysis, `Model 2` the further adjusted one), `nih/use_exante/history_units.csv` | `use_exante/history` |
| Fig. 4c (percentages: the row with the unit % of the listed rate, the columns named pct) | `nih/use_exante/fig4.csv` (NIH), `uk_use/strict_estimates.csv`, `snsf/use_estimates.csv` | `use_exante/fig4_numbers`, `uk_unified/uk_seen_unseen`, `snsf_use` |
| Fig. 4d (blocks `primary` and `designated target:`; the other blocks hold the stress test, the sensitivity analyses and the diagnostics) | `supplementary/counterfactual_recruitment/estimates.csv`, `supplementary/counterfactual_recruitment/estimates.json` (full precision and counts) | `supplementary/counterfactual_recruitment/outcome`, `supplementary/counterfactual_recruitment/estimate` |
| Targets within reach in the comparison of Fig. 4d (added after the main comparison) | `supplementary/counterfactual_recruitment/conditional/` | `supplementary/counterfactual_recruitment/conditional_targeting`, `supplementary/counterfactual_recruitment/conditional_estimates` |
| Fig. 5a | `supplementary/unit_of_exclusion/snsf_losses.csv`, `supplementary/unit_of_exclusion/snsf_candidates.csv` | `supplementary/unit_of_exclusion/snsf_same_start_table` |
| Fig. 5b | `nih/panel_fit/routes/bbsrc_core_common.csv` | `panelfit_bbsrc_common` |
| Fig. 5c | `nih/panel_fit/routes/foresight_temp.csv` | `panelfit_foresight_temp` |
| The NIH test by attendance, Extended Data Table 4 | `nih/strategic/`, `nih/strategic_all/seen_unseen.csv` | `build/strategic_full`, `local/use_derived.sh`, `use_seen_unseen` |
| Extended Data Fig. 1 | `nih/data/`, `nih/analysis/summary.txt`, `nih/use_exante/flow.csv`, `supplementary/named_reviewer/`, `supplementary/counterfactual_recruitment/estimates.json` | `build/sep_share`, `build/data_counts`, `build/analysis_nih`, `use_exante/items`, `supplementary/named_reviewer/`, `supplementary/counterfactual_recruitment/estimate` |
| Extended Data Fig. 2 | `table1_funders/flow.csv` | `flow_funders` |
| Extended Data Fig. 4 | `nih/analysis/fig_enrichment.csv`, `nih/analysis/fig_enrichment_collab.csv` | `build/analysis_nih`, `build/enrich_collab` |
| Extended Data Fig. 5a | `nih/strategic/loophole.csv`, `nih/collab/distance_opportunity.csv`, `nih/collab/distance_benchmark.csv`, `bbsrc/`, `mrc/`, `snsf/breadth_table.csv` | `build/strategic_full`, `build/distance_school`, `build/distance_benchmark`, `build/bbsrc_opportunity`, `mrc_opportunity`, `snsf_breadth` |
| Extended Data Tables 1 and 2 | `nih/table1/table1.csv`, `nih/use_exante/flow.csv`, `supplementary/outside_co_pis/counts_events.csv`, `table1_funders/table1_funders.csv` | `build/table1_counts`, `use_exante/items`, `supplementary/outside_co_pis/counts`, `table1_funders` |
| Extended Data Table 4 | `nih/use_exante/table.csv`, `nih/use_exante/history.csv` (further adjusted), `nih/use_exante/bands.csv`, `nih/use_exante/band_contrast.csv` and `nih/use_exante/all_funded.csv` (counts and contrasts) | `use_exante/table`, `use_exante/history`, `use_exante/bands`, `use_exante/all_funded` |
| Supplementary Fig. 1 | `supplementary/common_sample/` | `supplementary/common_sample/` |
| Supplementary table on the further adjustment | `nih/use_exante/history.csv`, `nih/use_exante/history_change.csv` | `use_exante/history` |
| Supplementary table by service at the meeting | `nih/use_exante/estimates.csv`, `nih/use_exante/bands.csv`, `nih/use_exante/differences.csv` | `use_exante/estimates`, `use_exante/bands` |
| Supplementary table on standing seats gained and lost | `supplementary/seats_and_sections/seat_estimates.csv`, `supplementary/seats_and_sections/seat_rank.csv`, `supplementary/seats_and_sections/seat_marks.csv`, `supplementary/seats_and_sections/seat_panel.csv` | `supplementary/seats_and_sections/seat_estimate`, `supplementary/seats_and_sections/seat_rank`, `supplementary/seats_and_sections/seat_marks`, `supplementary/seats_and_sections/seat_panel` |
| Supplementary table on the most similar study section | `supplementary/seats_and_sections/section_counts.csv`, `supplementary/seats_and_sections/section_estimates.csv`, `supplementary/seats_and_sections/section_estimates_123.csv`, `supplementary/seats_and_sections/section_match.csv` | `supplementary/seats_and_sections/section_estimate` |
| Supplementary table on reviewers made ineligible | `supplementary/outside_co_pis/exclusions.csv`, `supplementary/outside_co_pis/exclusions_first_three.csv` | `supplementary/outside_co_pis/exclusions` |
| Supplementary tables on ties by fit | `nih/analysis/robustness_by_measure.csv`, `nih/analysis/threshold_bands.csv` | `build/analysis_nih` |
| Supplementary table on high-confidence labels | `nih/use_exante/labels.csv`, `nih/copi_A/` | `use_exante/labels`, the NIH scripts with `COPI=A` |
| Supplementary table on detection | `nih/use_exante/detection.csv`, `nih/use_exante/detection/`, `nih/strategic/planted_power/` (by attendance) | `use_exante/detection`, `planted_power`, `planted_power_table`, `planted_power_calibrate` |

Numbers given only in the text come from these files and from the rest of the folder: `supplementary/outside_co_pis/`
(the applications in which an outside co-PI excluded a reviewer, and what that cost), `supplementary/unit_of_exclusion/`
(the tie drawn at the institute and at the university, where candidates come from, and the fields of actual
co-applicants), `supplementary/seats_and_sections/` (the gap in recruitment before and after a standing seat, and how
well the study sections match), `nih/use_exante/` (balance, blocking, other samples and other rosters for the NIH test), `nih/flow/`
(the sample of the test by attendance; `text_counts.csv` holds the counts that no other table holds), `nih/collab_timing/` (when PIs and reviewers first wrote together),
`opportunity_rank/` (opportunity for the reviewers ranked first to fourth), `nih/panel_fit/`
and `nih/rcdc/` (other panels and another measure of fit; in `nih/panel_fit/routes/benchmark_table.csv`, sample
`candidate`, the rows `labels exchanged` distribute the potential recruits at random, and the rows `rank only` are not
used in the paper), `nih/exante/` and `nih/exante_full/` (what is visible at the
due date), `nih/collab_aim/` (candidates through the collaborative tie), `nih/strategic_sym/` (the test for use with
ties applied alike to both groups), `nih/copi/` (institutions of co-PIs), `supplementary/separate_papers/` (the
institution chosen on papers that enter neither the panel nor the loss), `supplementary/known_at_due_date/`
(Supplementary Fig. 1 and Fig. 5c under earlier rosters, with schools and candidates read from records before the
due date), `supplementary/review_cycle/` (the NIH
estimates on applications that a second reading places in the same review cycle), `supplementary/coauthor_window/` (a
coauthorship window of five years at MRC and SNSF) and the remaining files of `exclusion/`.
