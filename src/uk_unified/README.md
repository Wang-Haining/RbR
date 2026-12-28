# The test for use at BBSRC and MRC

The comparison of the NIH test (`src/build/strategic_full.py`, section B) at the two UK councils: does a funded team
hold a member at the organization of a high-fit committee member more often when that committee member could be seen
before the deadline?

```bash
uv run python -I src/uk_unified/bbsrc_pairs.py match    # then works, embed and use: fit scores and shared papers, BBSRC
uv run python -I src/uk_unified/mrc_pairs.py            # the same table for the MRC boards
export UKU_PAST=1 UKU_OUT=work/uk_unified/past          # comparison with former members
uv run python -I src/uk_unified/uk_use_unified.py       # units.parquet, estimates.csv, summary.txt
uv run python -I src/uk_unified/uk_seen_unseen.py $UKU_OUT/units.parquet $UKU_OUT/seen_unseen_strict.csv --strict src/uk_unified/uk_use_unified.py --rows $UKU_OUT/strict_rows.parquet
uv run python -I src/uk_unified/uk_first_time_pool.py src/uk_unified/uk_seen_unseen.py $UKU_OUT/units.parquet src/uk_unified/uk_use_unified.py work_bbsrc/in/pool.csv $UKU_OUT/first_time_pool.csv
```

`src/build/export.py` copies the three tables to `results/uk_use/` (`past_estimates.csv`, `strict_estimates.csv` and
`first_time_pool.csv`). `bbsrc_pairs.py` and `mrc_pairs.py` read the stored tables of the fit pipelines
(`src/build/bbsrc_fit.py` and `src/mrc_fit.py`); the other three scripts run on a laptop in about a minute.

## What is compared

One row is an application and an organization with a committee member. The outcome is a team member at the
organization: a co-investigator employed there, or a second award of the same application led there (`coi`). `any`
adds research co-investigators and project partners, and `collab` counts collaborating organizations.

| Group | BBSRC (attendance list of each round) | MRC (dated copies of each board's page) |
|---|---|---|
| Listed | at the meeting, and at a meeting two to four rounds earlier | at the meeting, and on a copy of the page from the year before the closing date |
| New | at the meeting, without that | at the meeting, without that |
| Former (`off`) | not at the meeting, last there five to ten rounds earlier | on no list in force from a year before the closing date to the meeting, but on one that ended within the three years before it |

An organization with a listed member is listed, else new if it has a member at the meeting, else former. BBSRC holds
three rounds a year and printed no meeting dates before 2024, so its windows are counted in rounds. A member who is on
BBSRC's page of core members, or on MRC's board page, at the deadline is not former, nor is one shown on BBSRC's page
at any time from a year before the deadline to the meeting. Without `UKU_PAST=1` the comparison also takes members who
joined after the meeting.

## Rules

- **Applications.** Funded applications with a Gateway to Research record for every reference and a lead organization,
  at a meeting with at least five scored members of whom none is an applicant. MRC applications also need a dated meeting
  and an archived list of that membership year. The model keeps applications with a listed and a comparison organization.
- **Members.** One member is one name key (surname and first word of the first name) within a committee or board. The
  organization is the one on the list where the member appears. A former member who carries two different organizations
  in the window is left out.
- **Organizations.** A key is the sorted distinctive words of the name, with patterns for abbreviations and misspellings
  (`PATTERN`), lines that name two organizations (`DUAL`) and "Independent" as no organization. A line that names a unit
  "at the University of X" takes X when the line itself is unknown to Gateway to Research. Two corrections were made by
  hand: a roster line of BBSRC's round 2020RM3 with the first name in the place of the organization, and a line of an
  MRC list of 2017 that is keyed as the University of Manchester, where every later list has the same member.
- **MRC lists.** A list is in force from the date in its heading to the next archived list, and no later than the next
  31 March. A membership year without an archived list is unknown, and members whose departure it would hide are left out.
- **Applicants.** The principal investigator is at the lead organization of the award and a co-investigator at the
  employer in Gateway to Research. The lead organization itself is never a row.
- **Exclusions.** An organization leaves when a member of its group is an applicant placed elsewhere, or shares a paper
  of the three years before the deadline with an applicant placed elsewhere (papers of any size; `ex_20` counts papers of
  at most 20 authors).
- **Rank.** The rank by fit of the organization's best member among the scored members of the meeting, in bands of 1 to 3,
  4 to 10, 11 and beyond, and unscored.
- **Controls.** The number of principal investigators funded at the organization in the study's awards from the year
  before to the year after, and the number of papers behind the best member's score, each as zero and fifths of the
  positive values, separately at each council.
- **Model.** A linear probability model with application fixed effects and the terms listed x band, new x band and band.
  Intervals are percentiles over 2,000 resamples of meetings (seed 42). A year is 365 days. In `strict_estimates`, `pct`
  is the difference in the top band as a percentage of the observed rate at listed organizations, which is estimated
  again in every resample; it is empty when some resample holds no listed organization with an event.
- **Public pages.** A second comparison (`page` in the tables) reads listed and former members from the pages alone:
  BBSRC's core members and MRC's boards at the deadline.
- **First-time members** (`uk_seen_unseen.py --strict`). Listed members against new members whom no attendance list or
  page showed before the deadline.
