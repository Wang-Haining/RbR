"""Supplementary decomposition of the designated-target result: the targets that a potential recruit could reach. Step 1 of 2, application-level sums.

    uv run python -I conditional_targeting.py PATH/outcome.py OUT_DIR

A target is within reach when at least one member of the comparable set (the observed co-PI included) is tied to it on the earlier rosters, judged from
records before the due date. This is `av` of choice_rules.designated. Attendance, membership of the panel, exclusion at the meeting and the size of any loss
play no part in it. The decomposition was added after the main comparison was frozen and its results were known; PROTOCOL.md does not contain it.

The program runs outcome.py, the program of the main comparison, up to its main loop. Pools, scores, ties, comparable sets and the checks of that program are
therefore the ones of the main comparison. The loop below evaluates only the designated-target and the roster-blind strategies on the main set. For every
band of targets it keeps the main quantities (compared with the stored table in step 2) and the same quantities counted only for targets within reach.

Weights are those of the main comparison: targets weigh the same within an evaluation and evaluations the same within an application. A quantity
restricted to targets within reach is the mean over ALL targets of the band of (within reach x quantity), so the weight of a target does not depend on how
many others are within reach.

Writes OUT_DIR/by_application.parquet (application numbers; not distributed)."""
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

PROGRAM, OUT = os.path.abspath(sys.argv[1]), sys.argv[2]
sys.argv = [PROGRAM]
sys.path.insert(0, os.path.dirname(PROGRAM))
text = open(PROGRAM, encoding="utf-8").read()
head = text[: re.search(r"^ROWS\b", text, re.M).start()]      # everything before the main loop; what follows writes files and is not run
g = {"__name__": "main_comparison", "__file__": PROGRAM}
exec(compile(head, PROGRAM, "exec"), g)
AP, SETUP, SG, EV, cr, pn = g["AP"], g["SETUP"], g["SG"], g["EV"], g["cr"], g["pn"]
meeting, earlier, tied = g["meeting"], g["earlier"], g["tied"]
assert len(EV) == 40 and list(g["APPS"]) == list(AP.index)

MAIN = ("k", "av", "att_el", "inel", "inel_rb", "disp", "disp_rb", "loss", "rb", "fa", "adv")      # recomputed with choice_rules.designated, compared in step 2
REACH = ("r", "r_adv", "r_loss", "r_rb", "r_att_el", "r_inel", "r_inel_rb", "r_disp", "r_disp_rb", "r_chance")
t0, rows, largest = time.time(), [], 0.0
for p in AP.index:
    z, s = SETUP[p], SG[p]
    m, d = z["m"], z["d"]
    mi, cidm, stm, mkm = s.m.to_numpy(), s.cid.to_numpy(), s.st.to_numpy(), s.mk.to_numpy()
    Td = np.stack([tied(c, int(a), int(b), z["cid_d"], z["s_d"], z["k_d"]) for c, a, b in zip(cidm, stm, mkm)])      # ties to the earlier rosters
    Tm = np.stack([tied(c, int(a), int(b), z["cid_m"], z["s_m"], z["k_m"]) for c, a, b in zip(cidm, stm, mkm)])      # ties at the meeting
    idx = cr.member_sets(mi, s.pos.to_numpy(), s.cpos.to_numpy())["k10"]
    where = {x: i for i, x in enumerate(pn.per_[m])}
    t_d = np.array([where.get(x, -1) for x in pn.per_[d]], dtype=np.int64)
    tmp_m, fm = pn.tmp_[m].astype(bool), z["fm"]
    acc = defaultdict(float)
    pair = {b: defaultdict(float) for b, _, _ in cr.BANDS}      # weight of each reviewer within reach, over the evaluations
    seen = {b: set() for b, _, _ in cr.BANDS}
    for j, a, b_ in EV:
        _, o, mea, before, mean = meeting(p, j, a, b_)
        _, od, _ = earlier(p, j, a)
        adv = before - mean
        tg = cr.target_arrays(t_d[od], fm, tmp_m, Tm, o)
        real = cr.member_losses(mea[o], Tm[:, o])[1]
        main = cr.designated(real, Td[:, od], idx, adv=adv, **tg)
        A, B, L = Td[:, od][idx].astype(float), tg["E"][idx].astype(float), real[idx].astype(float)
        c = A.sum(0)
        R = (c > 0).astype(float)
        W = np.where(c > 0, A / np.maximum(c, 1.0), 1.0 / len(idx))      # chance that a member is recruited when the column is the target
        D = B * tg["in3"].astype(float)
        largest = max(largest, float(np.abs((1.0 - R) * (L @ W - L.mean())).max()))      # out of reach the two strategies are one and the same
        q = {"r": R, "r_adv": R * adv, "r_loss": R * (L @ W), "r_rb": R * L.mean(), "r_att_el": R * tg["att_el"], "r_inel": R * (W * B).sum(0),
             "r_inel_rb": R * B.mean(0), "r_disp": R * (W * D).sum(0), "r_disp_rb": R * D.mean(0), "r_chance": R * c / len(idx)}
        for b, lo, hi in cr.BANDS:
            k = len(R[lo:hi])
            if not k:
                continue
            acc[b, "evaluations"] += 1
            acc[b, "evaluations_r"] += float(R[lo:hi].any())
            acc[b, "targets"] += k
            acc[b, "targets_r"] += float(R[lo:hi].sum())
            for x in MAIN:
                acc[b, x] += main[b][x]
            for x, v in q.items():
                acc[b, x] += float(v[lo:hi].mean())
            seen[b].update(od[lo:hi].tolist())
            for i in np.flatnonzero(R[lo:hi]):
                pair[b][int(od[lo:hi][i])] += adv / k
    row = {"project_num": p, "code": AP.loc[p, "code"]}
    for b, _, _ in cr.BANDS:
        ne = acc[b, "evaluations"]
        row |= {f"{b}_h": float(ne > 0), f"{b}_evaluations": ne, f"{b}_evaluations_r": acc[b, "evaluations_r"], f"{b}_targets": acc[b, "targets"],
                f"{b}_targets_r": acc[b, "targets_r"], f"{b}_reviewers": len(seen[b]), f"{b}_reviewers_r": len(pair[b]),
                f"{b}_square": sum((w / ne) ** 2 for w in pair[b].values()) if ne else 0.0}
        row |= {f"{b}_{x}": acc[b, x] / ne if ne else 0.0 for x in MAIN + REACH}
    rows.append(row)
T = pd.DataFrame(rows)
assert np.isfinite(T.select_dtypes("number").to_numpy()).all() and largest < 1e-12
os.makedirs(OUT, mode=0o700, exist_ok=True)
T.to_parquet(f"{OUT}/by_application.parquet", index=False)
print(f"loop {time.time() - t0:.0f}s | applications {len(T)}, study sections {T.code.nunique()} | largest difference between the strategies out of reach {largest:.1e}")
