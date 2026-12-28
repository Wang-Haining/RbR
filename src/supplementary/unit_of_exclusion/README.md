# The unit of exclusion

What the institutional tie costs when it is drawn at a smaller or a larger unit, on the same applications: institute
against university at SNSF (Fig. 5a), school against university at NIH; and how much of a roster can be named before
the deadline. Tables go to `results/supplementary/unit_of_exclusion/`.

At SNSF both levels start from the same panel, the one before any institutional exclusion, and divide by its fit
advantage. `snsf_reductions` gives each reduction from the university to the institute as a share of the university's
loss and in points of that advantage. `snsf_contrasts` gives what the choice of the unit adds: the targeted loss minus
the loss from a random choice among the same units, at each level.

Three more tables describe the targeted loss at SNSF, over all applications and with zero where no unit has a candidate.
`snsf_members_leaving` counts the members who leave with the targeted unit. `snsf_candidates` draws candidates from the
division, from the application's group of disciplines (27) or from its main discipline (152). `snsf_same_university`
limits the choice of the institute to the university that is targeted under the broader definition.

`snsf_co_applicants` gives the fields of actual co-applicants from another university, counted as applications and
persons. Of 573 such appearances, 151 were of a person who had led a project grant in the application's division that
started in the five years before the deadline, and the shares are of these 151. The other 422 are not classified. The
random shares are for another eligible person at the co-applicant's own university; one co-applicant's university has
none, which leaves 150.

`snsf_co_applicants_paired` sets the actual co-applicants against the random draw on the same 150 appearances, of 143
persons on 138 applications, and gives both shares, their difference in percentage points and their ratio. Each interval
resamples all 61 combinations of division and call deadline, 42 of which hold at least one of the 150. These shares are
background for the rows of `snsf_candidates`, not weights for them.

| Script | Gives | Tables |
|---|---|---|
| `snsf_same_start.py`, `snsf_same_start_table.py` | ordinary and targeted loss at the two levels, and the reductions | `snsf_pools`, `snsf_losses`, `snsf_reductions`, `snsf_contrasts`, `snsf_losses_by_placement`, `snsf_members_leaving`, `snsf_candidates`, `snsf_same_university` |
| `snsf_co_applicants.py` | fields of actual co-applicants from another university, against an eligible person drawn at random | `snsf_co_applicants`, `snsf_co_applicants_paired` |
| `snsf_levels.py`, `snsf_levels_table.py` | opportunity and members at the two levels | `snsf_levels` |
| `snsf_placement.py` | placement of members by dated grants against the workplace on record | `snsf_placement` |
| `nih_university.py` | school against university at NIH | `nih_university` |
| `foresight.py` | listed before the deadline and at the meeting, by funder | `foresight` |

```bash
D=src/supplementary/unit_of_exclusion
uv run python -I $D/snsf_levels.py                    # half an hour
uv run python -I $D/snsf_levels_table.py
for p in main record; do for i in 0 1 2 3 4 5; do PLACE=$p SHARD=$i/6 uv run python -I $D/snsf_same_start.py; done; done
for s in snsf_same_start_table snsf_co_applicants snsf_placement nih_university foresight; do
  uv run python -I $D/$s.py
done
```

The BBSRC comparison of Fig. 5b is not a calculation from the list known before the deadline alone: the institutions
that can be targeted are those of core members who were on the last archived page before the deadline and who attended
the meeting. `foresight` gives the share of the members on that page who attended.
