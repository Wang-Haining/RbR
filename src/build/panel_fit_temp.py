"""The cost of gaming to the panel when temporary reviewers on the roster can stand in.

    UNIT=school COPI=B uv run python -I src/build/panel_fit_temp.py

Set-up, ties, target and roster SD are those of panel_fit.py (the target is the best-fitting eligible standing
reviewer, and the SD and median are over scored standing reviewers). Here the panel is drawn from eligible
standing and temporary reviewers together. Two losses: (both) panel fit over standing and temporary reviewers,
before minus after the target's institution leaves; (fill) panel fit over standing reviewers before, minus
panel fit over standing and temporary reviewers after. Writes out/panel_fit{SFX}/temp_by_application.parquet
and temp_summary.txt; with UNIT=school the set-up of panel_fit.py counts the institutional tie by school and
the files go to out/panel_fit{SFX}_school/."""

# ruff: noqa: F821  (the names below come from the exec-loaded set-up)
from pathlib import Path

src = (Path(__file__).parent / "panel_fit.py").read_text()
exec(src.split('S = P[~P["temp"]')[0])  # set-up only

Sc = P[P["sim_specter2"].notna()].copy()
St = Sc[~Sc["temp"]]
n_st = St.groupby("project_num")["sim_specter2"].transform("size")
ranked = set(St.loc[n_st >= 5, "project_num"])
Sc = Sc[Sc["project_num"].isin(ranked)].sort_values(["project_num", "sim_specter2"], ascending=[True, False])


def top3(x):
    return float(x[:3].mean()) if len(x) >= 3 else np.nan


rows = []
for pn, X in Sc.groupby("project_num", sort=False):
    sim, el, cid, tmp = (
        X["sim_specter2"].to_numpy(),
        X["eligible_g"].to_numpy(),
        X["rev_cid"].to_numpy(),
        X["temp"].to_numpy(),
    )
    s = sim[~tmp]
    sd, med = s.std(ddof=1), np.median(s)
    es = el & ~tmp
    if not es.any():
        continue
    t = int(np.flatnonzero(es)[0])
    gone = (cid == cid[t]) if cid[t] else (np.arange(len(sim)) == t)
    b_s, a_s = top3(sim[es]), top3(sim[es & ~gone])
    b_all, a_all = top3(sim[el]), top3(sim[el & ~gone])
    rows.append(
        {
            "project_num": pn,
            "n_temp_eligible": int((el & tmp).sum()),
            "sd": sd,
            "loss_main": (b_s - a_s) / sd,
            "share_main": (b_s - a_s) / (b_s - med),
            "loss_both": (b_all - a_all) / sd,
            "share_both": (b_all - a_all) / (b_all - med),
            "loss_fill": (b_s - a_all) / sd,
            "share_fill": (b_s - a_all) / (b_s - med),
        }
    )
A = pd.DataFrame(rows)
A.to_parquet(OUT / "temp_by_application.parquet", index=False)


def dist(s, pct=False):
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    q = s.quantile([0.25, 0.5, 0.75])
    f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.2f}")
    return f"n {len(s)} | median {f(q[0.5])} | p25 {f(q[0.25])} | p75 {f(q[0.75])}"


ok = A["loss_main"].notna() & A["loss_both"].notna()
B = A[ok]
out = [
    f"ranked applications {len(A)} | with all three losses {len(B)} | with an eligible scored temporary "
    f"reviewer {100 * (B['n_temp_eligible'] > 0).mean():.1f}% | temporary reviewers per application, median "
    f"{B['n_temp_eligible'].median():.0f}"
]
for k, lab in (
    ("main", "standing reviewers only (main)"),
    ("both", "standing and temporary reviewers, before and after"),
    ("fill", "standing before, standing and temporary after"),
):
    out.append(
        f"{lab}: loss (roster SD) {dist(B['loss_' + k])} || share of fit advantage "
        f"{dist(B['share_' + k], True)} | positive {100 * (B['loss_' + k] > 0).mean():.1f}%"
    )
(OUT / "temp_summary.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
