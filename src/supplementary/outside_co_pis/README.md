# Reviewers excluded through outside co-PIs (NIH)

Which reviewers became ineligible because of co-PIs at other institutions, and what that cost the panel. The
institutional tie is counted by school. `ties.py` starts from the 48,852 funded applications, of which 4,456 have such a
co-PI. Tables go to `results/supplementary/outside_co_pis/`, application-level tables to
`work/out/supplementary/outside_co_pis/`.

| Script | Gives | Tables |
|---|---|---|
| `ties.py` * | everyone at each meeting with every tie to the team, by team member | (application-level) |
| `panels.py` * | panels and their loss when the outside co-PIs' institutions leave | (application-level) |
| `counts.py` | applications and seats with a new exclusion | `counts_*` |
| `half_scores.py` | reviewers with fit scores on both halves of the papers | (application-level) |
| `exclusions.py` | Fig. 2b: new exclusions under each definition; seats, the three best-matched reviewers | `exclusions*` |
| `cost.py` | loss of the panel, and the part that temporary reviewers make good | `cost_*` |
| `base_rate.py` | mail reviewers, and the rate at other sections' meetings of the cycle | `mail`, `base_rate` |
| `to_the_panel.py` | from a listed institution with a co-PI to a loss of the panel | `path_*` |
| `due_ties.py` *, `common_team.py` * | ties before the due date and half scores, without the outside co-PIs, for [`counterfactual_recruitment/`](../counterfactual_recruitment/README.md) | (application-level) |

\* needs the raw tables or the embeddings and a cluster; the others take up to a few minutes on a laptop.

```bash
D=src/supplementary/outside_co_pis
for s in ties panels counts half_scores exclusions cost base_rate to_the_panel due_ties common_team; do
  uv run python -I $D/$s.py
done
```
