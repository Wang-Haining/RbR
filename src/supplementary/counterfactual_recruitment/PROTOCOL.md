# Paired counterfactual recruitment comparison: protocol v1.0

This file is an English rendering of the frozen protocol. The frozen original is written in Chinese and stays in the
authors' archive; `protocol_sha256` in `results/supplementary/counterfactual_recruitment/freeze.json` is the checksum of
that original, not of this file. The rendering carries over its question and hypotheses, protocol table, definitions and
order of the run, under the section numbers of the original, and cites figures by their numbers in the paper.

The original was closed, and its checksum taken, at 20:32 on 27 December 2026 (US Eastern time). The comparable sets
were frozen at 20:36, and the outcomes were computed after that, in one run. At the freeze, no loss, no frequency of
exclusion and no direction of effect under this design had been computed, and neither had the descriptor D1, the
diagnostic D2 or any quantity from which they can be derived. Every number in this text comes from papers, award
records, the structure of the rosters and counts of the sample. `freeze.json` holds the time and the checksums of the
comparable sets, the similarity floor, the school table, the sample and the programs.

The protocol was finalized before outcomes were calculated for this comparison and was not preregistered. An earlier
analysis of 329 applications examined recruitment choices across institutions using a different candidate pool. It
informed the design of the secondary analysis of predicted expertise loss.

## 1. Question and hypotheses

**Research question.** What does a panel stand to lose when an applicant seeks to exclude a particular reviewer, without
considering reviewer fit or the predicted loss of expertise?

**Primary hypothesis.** When an applicant recruits, among scientifically comparable collaborators, one who creates an
institutional conflict with a designated reviewer, the review panel loses more of its fit advantage than when the
applicant recruits without regard to the roster.

In testable form: among scientists whose research is comparable to the observed co-PI's, every eligible reviewer on the
rosters of the year before the due date is taken in turn as the reviewer the applicant wants excluded, and a member who
triggers the institutional conflict with that target is recruited (designated target). The primary comparison is how much
more of its fit advantage the panel of the later meeting loses than under recruitment without regard to the roster
(roster-blind).

**Secondary question, a stress test of the rule.** How much can the panel lose when the applicant uses the earlier
rosters to pick, from the same set, the member with the greatest predicted loss (roster-informed, T1)? T1 maximizes the
predicted loss. It does not stand for an applicant's motive, and its realized loss is not called an upper bound.

There is one primary comparison and one outcome. The observed recruitment is described and enters no comparison.

**How the results are read.**

- The primary estimate is designated target minus roster-blind: the difference between the two strategies in the pooled
  share of fit advantage lost, in percentage points, with a 95% interval.
- The point estimate and the interval are reported as they are. If the interval excludes zero, the size of the difference
  is reported. If it includes zero, no difference was detected, which is not read as equivalence. A negative difference
  is reported alike.
- Over all targets, part of a positive difference follows from the construction: every target is a reviewer on the
  earlier rosters, so the institution of a member who triggers the conflict always has a listed reviewer. The reading
  therefore rests on the size of the difference, on the share of targets for whom a recruit is available, on the share of
  targets made ineligible and on the differences between rank bands. "Greater than zero" is not itself a finding.
- Equal weights for targets are a transparent reference scenario. Reviewers whom applicants expect to be unfavorable are
  not assumed to be spread evenly over the roster.
- The secondary comparison, the sensitivity analyses and the diagnostics neither change the reading of the primary
  comparison nor rescue it. The rank bands are a secondary description.
- Everything that is computed is reported. No definition is changed, and no result is withheld, in the light of the
  results.

**Name.** Paired counterfactual recruitment comparison. What is kept from a trial protocol is its discipline:
eligibility, time zero, strategies, outcome, contrast and analysis are written down before any outcome is computed. Under
the designated-target strategy, "target made ineligible" and "target displaced from the panel" follow from the rule as
written. They are not observed recusals.

## 2. Protocol table

| Component | Hypothetical trial | Computed from the records |
|---|---|---|
| Question | What does a panel stand to lose when an applicant seeks to exclude a particular reviewer, without considering reviewer fit or the predicted loss of expertise? | |
| Eligibility | Applicants preparing an NIH R01/R37 application for a standing study section who will add one co-PI from another institution | Funded R01 and R37 applications with exactly one outside co-PI; the co-PI has an author record with 5 to 300 papers in the five years before the due date; the study section lists standing reviewers in the year before the due date; the minimum-panel condition of Section 3.7 holds. Neither the observed co-PI's institution nor a substitute's needs a listed reviewer. 3,274 applications, 285 study sections |
| Time zero | The recruitment decision, shortly before submission | The estimated due date. Papers, award records, the placement of substitutes and the rosters used for the choice are dated before it |
| Eligible substitutes | Scientists who could have been asked instead | Contact PIs of a new or renewed NIH research grant of the R series awarded in the five years before the due date, through any study section (Section 3.2); placed by their latest NIH project record before the due date at an institution on the study's list other than the applicant's; not on the team; not listed as a reviewer of the study section in the preceding year; an author record with 5 to 300 papers in the window. A median of about 27,000 per application |
| Comparable set | For each applicant, a list of scientists who could fill the co-PI's scientific role | The observed co-PI and the ten eligible substitutes most similar to the co-PI in research content (one covariate, Section 3.3), fewer when fewer pass the floor of Section 3.4 |
| Roster-blind strategy | Choose from the list without regard to who reviews | Every member of the set with equal probability; the exact expectation is computed |
| Designated-target strategy (primary comparison) | Choose from the same list a scientist whose recruitment creates an institutional conflict with a particular reviewer the applicant wants excluded | In each evaluation, every eligible standing reviewer on the rosters of the year before the due date is in turn the designated target. The recruit is drawn with equal probability among the members of the comparable set who are tied to the target on those rosters; when no member is, the recruit is drawn among all members, as under the roster-blind strategy. Neither a reviewer's fit rank nor a predicted loss enters the choice. Targets are weighted equally within an evaluation, and evaluations equally within an application (Section 3.11) |
| Roster-informed strategy T1 (secondary comparison, a stress test of the rule) | Choose from the same list the scientist whose institution's reviewers matter most to the panel, judged from the rosters of the preceding year | Using the rosters of the year before the due date and the selection papers, the applicant looks at the members of the comparable set whose recruitment would make one of the three best-matched eligible reviewers ineligible, and recruits the one whose recruitment is predicted to cost those three the most fit. The greatest predicted loss decides among these members even when it is exactly zero; members who share it are averaged with equal weight per person. When no member would make one of the three ineligible, all members of the set are averaged with equal weight per person |
| Roster-informed strategy T2 (sensitivity analysis) | | As T1, except when listed reviewers are within reach but none of them is among the three best matches. The applicant then recruits the member tied to the highest-ranked listed reviewer within reach; members tied to that reviewer, or to a reviewer within reach with the same score, are averaged with equal weight per person. When no listed reviewer is within reach, all members are averaged, as under T1 |
| Assignment | Randomized 1:1, unblinded | Both outcomes are computed for every application (paired). No assignment is observed and none is modeled |
| Follow-up | From the decision to the study-section meeting that reviews the application | The roster of the meeting in the application's review cycle |
| Outcome | Fit of the reviewers assigned to the application | Share of the panel's fit advantage lost (%): the three best-matched eligible standing reviewers at the meeting, with and without the reviewers of the chosen scientist's school (institutional tie only), measured on the other half of the reviewers' papers; 20 random splits, both directions |
| Contrast | Difference between arms in the mean outcome | Primary: designated target minus roster-blind. Secondary: roster-informed (T1) minus roster-blind. Each is a ratio of sums over applications, in percentage points of fit advantage. An application without a substitute stays in the analysis with a difference of zero |
| Analysis | Difference with an interval clustered by study section | 95% interval from 2,000 resamples of study sections (seed 42); a linearized ratio estimator clustered by study section (R package survey) as a cross-check |
| Shared by all strategies | | The comparable set, the valid evaluations, the panels and held-out papers at the meeting, the fit advantage in the denominator, and the resamples of study sections |
| Schools | | Every school (reviewers on both rosters, the observed co-PI, the substitutes, the retained team, and which institutions are split by school) is read from one school table, in which four institution names of the award files are read as the listed institutions (Section 3.8) |
| Results reported for the designated-target strategy | | (1) A recruit is available for the designated target. (2) The target attends: listed as a standing reviewer at the meeting. (3) The target is made ineligible at the meeting. (4) The target is displaced from the simulated three-reviewer panel. (5) The number of other reviewers made ineligible, the target not counted. (6) Fit advantage lost, split into the loss when the target was displaced and the loss when only other reviewers were displaced. (7) Designated target minus roster-blind, with a paired interval. The roster-blind strategy is evaluated on the same applications, evaluations, targets and denominators. Results (3) and (4) follow from the rule as written and are not observed recusals |
| Targets by predicted rank (secondary description) | | Rank among the eligible standing reviewers of the earlier rosters on the selection papers: 1 to 3, 4 to 10, 11 or lower. A band is evaluated in the evaluations in which it holds a target; an application's value is the mean over those evaluations (Section 3.11) |
| Tie created by a recruit | | A member of the comparable set and a reviewer are tied when they are at the same institution, unless the schools of both are known and differ (the rule used throughout the paper). Recruiting a member makes the reviewers tied to that member ineligible, on the earlier rosters used for the choice and at the meeting alike; no collaborative tie of any member is counted. A listed reviewer is within reach when some member is tied to the reviewer |
| Described, not compared | | The loss caused by the observed recruitment |
| Design descriptor | | Reach by rank: the share of applications in which the reviewer ranked first, second, or third among eligible standing reviewers on the earlier rosters is within reach, for the full comparable set and again without counting the reviewers of the observed co-PI's school |
| Diagnostics on the evaluations in the estimate | | Choice classes: no listed reviewer within reach; reviewers within reach but none among the three best matches; at least one among the three. In the last class, the share of evaluations in which every member with the greatest predicted loss is also tied to the highest-ranked reviewer within reach. The difference between the two rules is checked to arise only in the second class |
| Common to the descriptor and the diagnostics | | Values come from records before the due date. They are tallied on the applications and evaluations that enter the estimate, averaged within application and then across applications with equal weight. They use no fit or loss measured at the meeting, are computed after the width of the comparable set and the similarity floor are fixed, and do not enter the estimate |
| Sample attrition (diagnostic) | | The share of evaluations and of applications that fail the minimum-panel condition, and whether they fall in study sections with small rosters. The condition does not depend on the comparable set, and the diagnostic is not used to revise its width or the similarity floor |
| Assumptions | | The rule is applied as written; the panel is the three best-matched eligible standing reviewers; nothing else about the application or the meeting changes; a scientist with similar research could fill the same role; whether that scientist would agree is not modeled. Designated targets are weighted equally as a transparent reference scenario: reviewers whom applicants expect to be unfavorable are not assumed to be spread evenly over the roster |

Wherever the table speaks of the reviewers a recruit makes ineligible (the designated-target strategy, the two
roster-informed rules, the tie created by a recruit, the descriptor and the diagnostics), the tie is judged member by
member with the paper's school rule.

## 3. Definitions

### 3.1 Sample

| Step | Applications |
|---|---|
| Funded R01 and R37 applications with an outside co-PI | 4,456 |
| Exactly one outside co-PI | 3,815 |
| With an estimated due date | 3,812 |
| The co-PI has an OpenAlex author record | 3,682 |
| The co-PI has at least 5 papers in the five years before the due date | 3,594 |
| The co-PI's record holds no more than 300 papers in those five years | 3,541 |
| The study section lists standing reviewers in the year before the due date | 3,304 |
| The minimum-panel condition holds (Section 3.7) | 3,274 |

An outside co-PI is defined as in the paper: the co-PI's institution is on the study's list and differs from the
applicant's. Neither the observed co-PI's institution nor a candidate's needs a listed reviewer.

The last step depends on how schools are read. The flags of the main analysis that depend on schools were first
reproduced row by row from the school table without the four names (195,494 reviewer rows, no difference). The condition
was then evaluated with the school table of Section 3.8: of the 3,304 applications that pass the earlier steps, the same
3,274 meet it (none enters and none leaves), in 285 study sections.

### 3.2 Candidates (eligibility, not a matching variable)

A candidate meets all of the following.

1. In the five years before the due date, the candidate was the contact PI of a new or renewed (competing) NIH research
   grant of the R series, through any study section. The 18 activity codes are R01, R37, RF1, R35, RM1, RL1, R21, R33,
   R61, R03, R15, R16, R34, R56, R18, RC1, RC2 and RC4, all listed under Research and Development on NIH's page of
   activity codes. Left out are the K, F and T series; R25, R36, R38 and R90 (research training and career development on
   that page); R41 to R44 (small business); R13 (conferences); R24 and R28 (resources); R50 (staff scientists who are not
   PIs); R00 (the second phase of a career transition award); and RC3 (companies only).
2. The candidate's latest NIH project record of the five years before the due date (any type, as contact PI) places the
   candidate at an institution on the study's list other than the applicant's. When several records of the same day name
   different institutions, a record at a listed institution comes first, then the first institution name in alphabetical
   order. Four listed institutions appear in the ExPORTER files under another name (University of Utah, Northwestern
   University at Chicago, Harvard School of Public Health, Versiti Wisconsin) and are read as the same institution. The
   school follows the paper's school rule, from the candidate's own award records at that institution before the due
   date, read from the school table of Section 3.8. A record without a notice date is dated to the first day of its
   fiscal year and counts as a record before the due date only if that fiscal year ended before the due date. This holds
   for eligibility, institution and school alike.
3. The candidate is not on the application's team.
4. The candidate was not listed as a reviewer of the study section in the year before the due date. This is the only
   step that uses a roster. It removes the reviewers themselves and is the same for every strategy.
5. The candidate has an OpenAlex author record with 5 to 300 papers in the five years before the due date (articles and
   preprints with at most 50 authors, versions of one paper counted once). A record with more than 300 papers is most
   often several persons merged into one and is used neither for a candidate nor for a co-PI.

No matching variable is related to funding history. The observed co-PI is always in the set, whether or not the first
condition holds. In applications with exactly one outside co-PI, every other team member whose institution is known is at
the applicant's institution, so "other than the applicant's" is the same as "at no institution of the rest of the team".

### 3.3 The one matching variable: similarity of research content to the observed co-PI

Only papers of the five years before the due date are used, with the vectors of the paper (SPECTER2, title and
abstract). A paper the two scientists wrote together, in any of its versions, is left out on both sides. The measure is
directional: how well the candidate's papers cover the co-PI's.

> For each of the co-PI's papers, the mean cosine similarity with the three closest of the candidate's papers; the score
> is the average over the co-PI's papers. The number of the candidate's papers is limited only when the candidate has
> more papers than the co-PI: the score is then its expectation over random draws of as many of the candidate's papers as
> the co-PI has, computed exactly, so that a candidate is not favored for having published more. A candidate with as many
> papers as the co-PI, or fewer, is scored on all of them.

The expectation is exact. For one of the co-PI's papers, the cosine similarities with the candidate's n papers are
sorted, c(1) ≥ … ≥ c(n), and K is the number of the co-PI's papers. The expected mean of the three closest among K
papers drawn at random is Σ c(r)·w(r), with w(r) = (1/3)·Σ_{j=0,1,2} C(r−1, j)·C(n−r, K−1−j) / C(n, K). Nothing is
drawn, so the score has no random part.

Without the limit on the number of papers the measure favors scientists who publish more, and it finds substitutes less
well for co-PIs with few papers (split-half validation, `cluster/diagf.py`). Every candidate is scored by the definition,
without a coarse first pass. A pair in which either side has fewer than 3 papers left after joint papers are removed is
not scored (113 pairs, with about 29,000 candidates for each of the 3,274 applications).

### 3.4 Width of the set and floor

- The comparable set S is the observed co-PI and at most the 10 most similar eligible candidates.
- k = 10, and the floor is the 75th percentile: the candidate's similarity to the co-PI is at least the 75th percentile
  of the similarity between two scientists funded through the same study section. The percentile is taken among
  comparable pairs: the same band of the co-PI's number of papers (5–9, 10–19, 20–49, 50–300) and the same due years
  (2013–16, 2017–19, 2020–22, 2023–25).

| Papers of the co-PI | 2013–16 | 2017–19 | 2020–22 | 2023–25 |
|---|---|---|---|---|
| 5–9 | 0.8757 | 0.8801 | 0.8818 | 0.8844 |
| 10–19 | 0.8819 | 0.8840 | 0.8868 | 0.8877 |
| 20–49 | 0.8854 | 0.8865 | 0.8875 | 0.8912 |
| 50–300 | 0.8843 | 0.8866 | 0.8876 | 0.8926 |

  The 16 values in use are the stored ones at full precision (`floor_values` in `freeze.json`). The table prints them to
  four decimals for reading only: applied as printed, they would change the sets of 11 applications. They come from one
  sample (40 scientists at each due date, 172,685 pairs), which is not drawn again, not enlarged and not replaced by a
  single threshold.

  A floor at the 95th percentile would leave 28% of the applications without a substitute, and 15% of scientists would
  not pass it with the other half of their own papers.
- Coverage: 156 applications have no substitute, 34 have 1, 81 have 2 to 5, 64 have 6 to 9, and 2,939 (89.8%) have 10.
- k and the floor were set from the validation of the similarity measure and from coverage alone. They are not adjusted
  to any outcome.

### 3.5 Strategies

There are four: roster-blind (the reference), designated target (primary comparison, Section 3.11), and the two
roster-informed rules T1 (secondary comparison, a stress test of the rule) and T2 (sensitivity analysis). This section
gives the quantities the strategies share and the rules T1 and T2.

Quantities of one evaluation (one split of the reviewers' papers, one direction):

- **Earlier rosters.** The standing reviewers on the rosters of the study section in the year before the due date.
- **Eligible reviewer.** A reviewer scored on the selection half of the evaluation and, by the paper's rules, without a
  tie to the retained team (the team without the outside co-PI). Ties to the observed co-PI or to any member of S are not
  counted. The reviewer pool and the reviewer profiles are those of the application without the outside co-PI.
- **Rank.** The eligible reviewers of the earlier rosters are ranked by fit on the selection half. The **predicted
  panel** is the first three.
- **Reviewers tied to a member.** The reviewers who lose eligibility through an institutional tie when the member is
  chosen, by the paper's school rule: reviewers at the member's institution, unless the schools of both are known and
  differ. A member or a reviewer whose school is not known is tied; an institution with one unit counts as one school.
  Schools of members and of reviewers on the earlier rosters come from records before the due date, schools of reviewers
  at the meeting from records at the time of the meeting, as for the observed recruitment in the main analysis.
- **Within reach.** An eligible reviewer of the earlier rosters who is tied to at least one member of S.
- **Predicted loss of a member.** Zero when no reviewer tied to the member is in the predicted panel (decided by
  membership in the first three, without a subtraction). Otherwise the fall in the mean fit of the predicted panel on the
  selection half after these reviewers leave and the next ones move up.

Ties are judged member by member. A reviewer whose school is not known is within reach of every member at the same
institution, and a member whose school is not known reaches every reviewer of the institution. The predicted loss on the
earlier rosters and the loss at the meeting use the same rule for who loses eligibility.

Three classes of evaluations, defined by whether a reviewer within reach is in the predicted panel, not by whether a loss
is greater than zero:

| Class | Definition |
|---|---|
| N | no reviewer within reach |
| Z | reviewers within reach, none of them in the predicted panel |
| P | at least one reviewer within reach is in the predicted panel |

- The class belongs to the evaluation. Different splits of one application can fall in different classes.
- The class of an evaluation depends only on information before the due date: the set S, the earlier rosters and the
  scores on the selection half. The roster of the meeting only decides which applications and evaluations count (Section
  3.7).

The two rules:

| Class | T1 (secondary comparison) | T2 (sensitivity analysis) |
|---|---|---|
| N | all members of S, equal weight | as T1 |
| Z | all members of S, equal weight | the members tied to the highest-ranked reviewer within reach |
| P | among the members tied to a reviewer of the predicted panel, the one with the greatest predicted loss (also when it is exactly zero); equal weight per person among those who share it | as T1 |

- **Roster-blind.** One member of S with equal probability per person; the outcome is the exact average over S, without
  a draw.
- **Roster-informed, T1.** The choice rests on the predicted loss of fit of the three-reviewer panel alone. When no
  member can make a reviewer of the predicted panel ineligible (classes N and Z), no further preference for excluding
  higher-ranked reviewers is assumed, so T1 equals roster-blind in N and Z. T1 is a stress test of the rule: it maximizes
  the predicted loss, does not stand for an applicant's motive, and its realized loss is not called an upper bound.
- **Roster-informed, T2.** In class Z every member has a predicted loss of zero. The applicant then prefers to exclude
  the reviewer ranked higher on the earlier rosters, with a view to reviewers who may move up into the panel. T2 differs
  from T1 in class Z only. T2's realized loss is not presumed to be larger, and the two are not called a lower and an
  upper bound.
- Equal weight is always per person, not per school.
- The observed co-PI is a member of S and is treated like any other member under every strategy.
- Only the institutional tie follows from choosing a member. No collaborative tie of any member, the observed co-PI
  included, is counted.
- An application without an eligible substitute stays in the analysis: S holds the observed co-PI alone, every strategy
  gives the same value, and the difference is zero.

Rules of the implementation, which do not rely on continuous scores never being equal:

1. Reviewers with equal scores: the ranking uses a stable sort, so reviewers with exactly equal scores keep the order of
   the roster table. This only decides who forms the predicted panel.
2. Equality: two predicted losses, or two fits, that differ by at most 1e−12 are equal. Whether a predicted loss is zero
   follows from the definition above, not from comparing floating-point numbers. The maximum in class P is taken only
   among the members tied to a reviewer of the predicted panel.
3. Members who share the greatest predicted loss (class P): T1 and T2 alike average over all of them with equal weight
   per person. The number of such evaluations is reported in two kinds: the members leave the same three reviewers; they
   leave different panels with the same loss. Such ties do not require equal reviewer scores: two members tied to
   different sets of reviewers have the same predicted loss whenever they make the same reviewers of this roster
   ineligible.
4. Ties under T2 in class Z: when two reviewers within reach share the highest rank with equal scores, the members tied
   to either are averaged with equal weight per person.
5. More than one member chosen (for example several at one school): they are averaged with equal weight per person.
6. Zero at the meeting: when no eligible, scored standing reviewer at the meeting is tied to the chosen member, the
   realized loss is zero.
7. No panel of three can be formed: excluded before any choice by Section 3.7, and not handled here.

### 3.6 Outcome and estimation

- Outcome: fit advantage lost (%), as defined in the paper. The panel is the three best-matched eligible standing
  reviewers on the roster of the meeting; the loss is measured on the other half of the reviewers' papers; 20 random
  splits, both directions.
- Primary comparison: designated target minus roster-blind. Secondary comparison: T1 minus roster-blind. Numerator and
  denominator are first averaged over the evaluations of an application, then each is summed over applications, and the
  sums are divided; the unit is percentage points of fit advantage. The denominator is the fit advantage at the meeting
  before anyone is excluded.
- Also reported: T2 minus roster-blind (sensitivity analysis) and T2 minus T1. Every comparison uses the same sets S, the
  same applications and evaluations, the same values at the meeting, the same denominator and the same resamples.
- Intervals: 2,000 resamples of study sections, seed 42, one round only. All comparisons, widths, rank bands and
  supplementary analyses share these resamples. The linearized ratio estimator of the R package `survey` is run once as a
  cross-check.
- Program check: the difference between T2 and T1 must arise in class Z alone. The program asserts that the losses under
  the two rules are equal evaluation by evaluation in classes N and P, and reports where a difference comes from if they
  are not. The checks of the designated-target strategy are in Section 3.11. These are checks of the program and add no
  outcome or hypothesis.
- Reported with them: the level of each strategy with its 95% interval, and the level of the observed recruitment, as a
  description only. The share of applications in which T1 and roster-blind choose different members is one of the
  equivalent quantities of Section 3.10 and is computed only after the freeze.
- No ratio of two levels is used as a main result.

### 3.7 Minimum panel (valid evaluations shared by all strategies)

Which evaluations are valid is settled before any strategy chooses. It depends on the application and its two rosters
only, not on the set S or on k, and is shared by roster-blind, designated target, T1 and T2.

An evaluation (one split, one direction) is valid when both conditions hold:

1. At least 5 standing reviewers of the earlier rosters are scored on the selection half of the evaluation, and at least
   5 standing reviewers on the roster of the meeting are scored on both halves of the split.
2. On each of the two rosters, at least 3 eligible reviewers remain after the institution with the most eligible
   reviewers is removed as a whole. "Eligible" is counted here in the strictest way: no reviewer of the applicant's
   institution is eligible (by institution, not by school), and neither is a reviewer tied to the observed co-PI. A
   reviewer without an institution identifier is an institution alone.

An application enters the analysis when all 40 evaluations (20 splits, both directions) are valid. The sample is 3,274
applications, one denominator for every strategy and every k of the width analysis.

This guarantees a panel of three: a member makes the reviewers of at most one institution ineligible, so three reviewers
left after the largest institution is removed are enough for every member of S and every evaluation. Every k uses the
same applications and evaluations.

Attrition is a diagnostic only and is not used to revise k or the floor. It does not depend on S. The counts are the same
with either school table:

| | |
|---|---|
| Applications entering this step | 3,304, with 132,160 evaluations |
| Evaluations that are not valid | 310 (0.23%): 298 for the roster of the meeting alone, 10 for the earlier rosters alone, 2 for both |
| All 40 evaluations valid (in the analysis) | 3,274 applications |
| Some valid | 26 applications, with 18 to 38 valid evaluations |
| None valid | 4 applications |
| Applications removed | 30 (0.9%), in 21 study sections, 1 to 3 each; no study section loses all its applications |
| In study sections with small rosters | Yes. All 30 have at most 7 scored standing reviewers at the meeting (141 such applications, 21% removed); none with 8 or more is removed |

### 3.8 Time zero

| Information | Cut-off |
|---|---|
| Papers of the co-PI and of candidates | published before the due date, within the five years before it |
| A candidate's eligibility, institution and school | NIH project records of the five years before the due date; a record without a notice date counts only if its fiscal year ended before the due date |
| Rosters used for the choice | meetings of the year before the due date |
| Institution and school of the observed co-PI | the institution is the paper's checked assignment; the school is read, as in the main analysis, from the co-PI's own award records at that institution before the due date. The same for every strategy |
| Funding of the application; the roster of the meeting | after time zero; used only to define the sample and to compute the outcome |

**School table.** Every school in this comparison is read from one table: the school table in which the four
institution names are read as the listed institutions (its checksum is in `freeze.json`). It covers

- the reviewers on the earlier rosters and at the meeting;
- the observed co-PI;
- the substitutes;
- the retained team (contact PI and co-PIs at the applicant's institution);
- which institutions are split by school (237 instead of 236: the University of Utah is added).

How the table is read does not change. Reviewers, the observed co-PI and the retained team are read with the statements
of the main analysis, in which a record without a notice date is dated to the first day of its fiscal year. Substitutes
follow the stricter rule of Section 3.2. The flags on the applicant's side that depend on schools (between the retained
team and reviewers of the applicant's institution) are recomputed with the statements of the main analysis, after the
same program has reproduced the stored flags row by row from the school table without the four names. Which institution
a person is at does not change.

Compared with the school table without the four names, the differences among reviewers, observed co-PIs and retained
teams of the 3,274 applications are all at Northwestern and the University of Utah (asserted in the programs):

| | |
|---|---|
| Reviewer rows with another school | 713 standing on the earlier rosters, 558 standing at the meeting, 543 temporary at the meeting |
| Observed co-PIs with another school | 47 |
| Applications whose retained team has another school | 27 |
| Ties to the observed co-PI that change with it | 3 reviewer rows (2 applications), all from tied to not tied |
| Eligibility on the applicant's side that changes with it | 5 reviewer rows (4 applications, the applicant at one of the two institutions), all from not eligible to eligible |

Of the 30,161 places among the first ten substitutes, 576 have a school or an institution that differs from the reading
without the four names and with every undated record dated to the first day of its fiscal year; the two rules act
together in this count.

The institution of the observed co-PI was assigned from other evidence, part of which is dated after the due date. The
school of 562 observed co-PIs (17.2%) cannot be read from their own award records before the due date (586 with the
school table without the four names); by the paper's rule they are tied to the reviewers of every school of the
institution. Among the first ten substitutes this holds for 521 places (1.7%). These values are the same for every
strategy but enter the choices that depend on the roster; Section 3.9, item 4, addresses this.

### 3.9 Four supplementary analyses, each for a named doubt

Hierarchy: designated target minus roster-blind is the primary comparison (Section 3.11). T1 minus roster-blind is the
secondary comparison, a stress test of the rule. T2, D1 and D2 are auxiliary analyses and diagnostics. The four analyses
below are fixed, and no further rule is added.

1. **T2.** Does the applicant, at equal predicted loss, also prefer reviewers ranked higher? T2 is the rule of the
   targeted estimates elsewhere in the paper (Supplementary Fig. 1 and Fig. 5c). The rules are comparable, the levels
   are not. One reason: those analyses remove one unit at a time, and a reviewer whose school is not known is a unit
   alone; here ties are judged member by member, so reviewers of the same institution whose school is not known lose
   eligibility together with those of the member's school.
2. **Width.** k = 1, 3, 5, 10, 20, 50. A roster-informed choice takes a maximum over the set and grows with its width, so
   a reader needs to see where k = 10 lies.
3. **Candidates with an R01 or R37 only.** Author records cover scientists with other activity codes less well, and the
   award records of the last two due dates lack more than a month.
4. **The set without the observed co-PI** (every strategy chooses among substitutes only; the applications and the
   denominator are unchanged). The institution and school of the observed co-PI are established differently, which could
   steer a roster-informed choice. In this analysis every institution and school that enters a choice comes from NIH
   records before the due date, by one method. An application without a substitute then has nobody to choose and adds
   zero to the difference between two strategies; this zero is set by construction and is not read as a loss of zero.

Items 2 to 4 are run for T1 and roster-blind only. The designated-target strategy is computed on the main set (k = 10)
only, without a width analysis or other sensitivity analyses. None of the four changes the reading of the main result:
the primary comparison decides. Nothing else is added, and k, the floor and the matching definition are not adjusted to
any outcome.

### 3.10 Design descriptor D1 and diagnostic D2

Neither is an outcome. They do not change the primary or the secondary comparison, are not used to select the sample, and
use no fit, loss or panel of the meeting. Their values use only information before the due date (the set S, the earlier
rosters, the scores on the selection half). They are tallied on the applications and evaluations of the comparisons
(Section 3.7), which is the only place where the roster of the meeting acts.

**D1 (design descriptor): reach by rank.**

- For r = 1, 2, 3: 1 if the reviewer ranked r on the earlier rosters is within reach, 0 otherwise. Also: at least one of
  the first three is within reach.
- Each share in two versions: for the full set S, and without the school of the observed co-PI (reviewers tied to the
  observed co-PI are not counted).
- The denominator is every application in the analysis, averaged over its valid evaluations. An application in which no
  reviewer is within reach counts 0 and is not removed.
- Two shares among the first three are listed apart: reviewers at a listed institution whose school cannot be read (tied
  to every member at that institution), and reviewers at no institution of the study's list (tied to no member).
- Two counts with them: how many different schools S covers, and how many of these have a reviewer within reach. Schools
  are counted as written on the award records (a merged school counts once), and a member whose school is not known
  counts alone.

**D2 (diagnostic, on the valid evaluations): shares of the three classes and agreement of the two ways of choosing.**

- The shares of classes N, Z and P.
- Agreement in class P. Let r\* be the highest-ranked reviewer within reach; in class P it is in the predicted panel. An
  evaluation agrees when every member with the greatest predicted loss is tied to r\*: choosing by predicted loss then
  also makes r\* ineligible.
- Class P is split into two layers as a check, by the ties between members and reviewers themselves and not by how
  schools are merged into units. Layer 1: every reviewer within reach in the predicted panel is tied to the same members;
  this holds when there is only one such reviewer. The rest is layer 2. Agreement in layer 1 must be 100%: the chosen
  member is tied to at least one of these reviewers, hence to each of them, r\* included.
- With ties judged member by member, the sets of reviewers tied to members can be nested (the reviewers tied to a member
  whose school is not known include those tied to a member of the same institution whose school is known), so agreement
  is not phrased as "both choose the same school".
- This agreement is largely set by ranking and replacement and is not evidence of what applicants prefer.
- With institutional ties only, no agreement at the level of persons is reported.

**Program checks.** By definition, the share with at least one of the first three within reach (full set) equals the
share of class P; agreement in layer 1 is 100%; T1 equals roster-blind evaluation by evaluation in classes N and Z; T2
equals T1 evaluation by evaluation in classes N and P. Any inequality is an error of the program. These are checks of the
program and not evidence of applicants' behavior.

**Equivalent quantities.** Quantities from which D1 or D2 can be derived are likewise not computed or looked at before
the freeze. They include at least the share of applications in which the school of at least one member of S has a
reviewer on the earlier rosters, and the share of applications in which T1 and roster-blind choose different members.
They may be computed after the freeze, but not to choose k, the floor or any other parameter of the set.

**Aggregation.** Classes and 0/1 values are set at the level of the evaluation, averaged over the valid evaluations of an
application, then averaged over applications with equal weight. Intervals resample study sections. For the shares within
class P (agreement, agreement by layer, shared maxima), numerator and denominator are aggregated in this way and then
divided. Every application has 40 valid evaluations, so this equals the share among all P evaluations.

### 3.11 Designated-target strategy (primary comparison)

Question: What does a panel stand to lose when an applicant seeks to exclude a particular reviewer, without considering
reviewer fit or the predicted loss of expertise?

**Strategy.**

- Targets: in each evaluation, every eligible reviewer of the earlier rosters (Section 3.5) is in turn the designated
  target.
- Choice: one of the members of S tied to the target (ties as in Section 3.5, judged on the earlier rosters), with equal
  probability per person. Without such a member, one of all members of S with equal probability per person, which is
  roster-blind.
- The choice uses neither a reviewer's fit rank nor a predicted loss.
- Weights: targets weigh the same within an evaluation, and the 40 evaluations weigh the same within an application.
- The main estimate uses every eligible target. Targets are not selected by rank, by attendance, by whether they were
  excluded or by whether a recruit is available, and the sample is not selected by later attendance or by membership of
  the panel of three.
- The strategy is computed on the main set (k = 10) only.
- Equal weights for targets are a transparent reference scenario. Reviewers whom applicants expect to be unfavorable are
  not assumed to be spread evenly over the roster.

**Seven results.** Each has one value per target and is averaged over targets, evaluations and applications in turn.

1. **Recruit available for the designated target**: at least one member of S is tied to the target on the earlier
   rosters.
2. **Target attends**: the target is listed as a standing reviewer on the roster of the meeting (matched by person).
   Listed with it: attends and is eligible before the recruitment; listed at the meeting as a temporary reviewer only.
3. **Target made ineligible at the meeting**: the target attends, is eligible before the recruitment, and is tied to the
   chosen member (the same rule as in Section 3.5, judged at the meeting). Not limited to the panel of three.
4. **Target displaced from the simulated three-reviewer panel**: result 3 holds and the target is in the panel of three
   at the meeting. This corresponds to the last step of Fig. 2c.
5. **Number of other reviewers made ineligible**: among the standing reviewers eligible at the meeting before the
   recruitment (scored or not), those who lose eligibility through the chosen member, the target not counted, under both
   strategies. The number with the target is stored as well.
6. **Fit advantage lost**: the outcome of Section 3.6, in two parts that add up to the total.
   - Loss when the target was displaced: the loss in the cases in which the target leaves the panel of three. Other
     reviewers may be excluded in the same cases, so this is not read as the loss the target alone causes.
   - Loss when only other reviewers were displaced: the loss in all other cases.
7. **Designated target minus roster-blind**, with a paired interval. Over all targets this is the primary comparison.

Results 3 and 4 follow from the rule as written and are not observed recusals.

The corresponding roster-blind quantities use the same applications, evaluations and targets; only "the chosen member" is
replaced by all members of S with equal weight. Results 1 and 2 do not depend on the strategy.

**Rank bands (secondary description).** Targets are grouped by their predicted rank among the eligible reviewers of the
earlier rosters (selection half): 1 to 3, 4 to 10, 11 or lower.

- A band exists in an evaluation when the evaluation holds a target of the band. Within the evaluation the targets of the
  band weigh the same.
- Within an application, the evaluations in which the band exists weigh the same. An application enters a band when the
  band exists in at least one of its evaluations.
- Across applications: shares and numbers (results 1 to 5) are averaged with equal weight over the applications of the
  band. Losses (results 6 and 7) are ratios: numerator and denominator (the fit advantage of the same evaluations) are
  each averaged within the application, summed over the applications of the band, and divided.
- Roster-blind uses the same applications, evaluations and denominator.
- The number of applications and evaluations of each band is reported.
- By Section 3.7 every evaluation has at least 4 eligible reviewers of the earlier rosters, so the bands 1 to 3 and 4 to
  10 exist in every evaluation. The band 11 or lower exists only in evaluations with at least 11 eligible reviewers.

**Four further definitions.**

1. The share of targets ranked 1 to 3 for whom a recruit is available equals the mean of D1 at ranks 1, 2 and 3. It does
   not equal "at least one of the first three is within reach", which is the share of class P.
2. The number of other reviewers made ineligible leaves out the target under both strategies; the number with the target
   is stored as well.
3. The loss is split into the two parts of result 6, which add up to the total.
4. The identity of availability times conditional effect keeps weights and denominators consistent in the pooled ratio:
   difference = [Σ(share of targets with a recruit × fit advantage) ÷ Σ fit advantage] × [Σ difference in loss ÷ Σ(share
   of targets with a recruit × fit advantage)]. The first factor is weighted by fit advantage and differs from the
   equal-weight share of result 1. The identity is kept as a check and adds no analysis.

**Program checks.** Any of these failing is an error of the program.

- The share with a recruit available at ranks 1 to 3 equals the mean of D1 over the three ranks, application by
  application.
- The roster-blind loss and the fit advantage over all targets equal those of Section 3.6, application by application.
- Under both strategies the two parts of the loss add up to the total.
- Attends ≥ attends and is eligible ≥ made ineligible ≥ displaced from the panel of three.
- In an application without a substitute, every result of the designated-target strategy equals the roster-blind one.
- When every member is tied to the target, every result for that target equals the roster-blind one (checked in the
  tests of the rules).

**Difference from Fig. 2c.** Fig. 2c counts opportunity on 45,223 applications: the targets are the three highest-ranked
reviewers, the potential recruits are scientists funded through the same study section, the panel includes temporary
reviewers, and no loss is computed. Here there are 3,274 funded applications with one outside co-PI: recruits are limited
to the comparable set S, the targets are all eligible standing reviewers of the earlier rosters, and the loss of fit at
the meeting is computed. Shares from the two analyses cannot be compared directly.

## 4. Order of the run

1. The comparable set of every application is built by this protocol and recorded together with the protocol, the 16
   floor values, the checksum of the school table, the sample flow and the programs (`freeze.json`).
2. The panel program of the main analysis computes, for every member of S, the predicted loss and the loss at the
   meeting. The designated-target strategy, T1, T2, D1, D2, the four supplementary analyses and the program checks come
   from one run. The program first passes the checks of its wiring (flags, units and panels of the main analysis, and
   the three numbers of the earlier comparison, are reproduced one by one) and only then computes the quantities of this
   design.
3. The results are gathered in one application-level table without person keys. Study sections are resampled 2,000
   times (seed 42), in one round shared by all comparisons, and the linearized estimator of `survey` is run once in R as
   a cross-check.
4. There is one run. Results are reported whatever their direction. A program error found after the estimates have been
   seen is recorded (what, when, how large its effect) and is not silently rerun.
