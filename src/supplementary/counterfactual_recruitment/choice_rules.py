"""Choice rules of the paired counterfactual recruitment comparison (protocol v1.0, Sections 3.5, 3.10 and 3.11) for one evaluation. Pure functions, no data access.

Reviewers are given in rank order (best first) among the eligible ones; X[i, q] says that recruiting member i makes reviewer q ineligible."""
import numpy as np

K3, EPS = 3, 1e-12
KS = (1, 3, 5, 10, 20, 50)
SETS = ["k10", "k1", "k3", "k5", "k20", "k50", "r01", "nocopi"]
KEYS = (["t2", "cN", "cZ", "cP", "zdiff_in", "zdiff_out", "d1_1", "d1_2", "d1_3", "d1_any", "d1x_1", "d1x_2", "d1x_3", "d1x_any", "unk3", "noinst3", "n_units_reach",
         "p_agree", "p_l1", "p_l1_agree", "p_l2_agree", "p_chosen", "p_tie", "p_tie_same", "p_tie_diff"] + [f"{a}_{v}" for v in SETS for a in ("rb", "t1", "P")])
# the designated-target strategy: bands of the target's rank among the eligible standing reviewers of the earlier rosters (selection half), as slices of the rank order
BANDS = (("all", 0, None), ("r1_3", 0, 3), ("r4_10", 3, 10), ("r11", 10, None))
DTQ = ("k", "av", "att", "att_el", "att_tmp", "inel", "inel_rb", "disp", "disp_rb", "oth", "oth_rb", "tot", "tot_rb", "loss", "loss_tgt", "loss_oth", "rb", "rb_tgt", "rb_oth", "fa", "adv")
DKEYS = [f"dt_{b}_{q}" for b, _, _ in BANDS for q in DTQ] + [f"dth_{b}" for b, _, _ in BANDS]


def member_sets(m: np.ndarray, pos: np.ndarray, cpos: np.ndarray) -> dict:
    """Positions of the members of each comparable set. m: 0 for the observed co-PI; pos: place among the substitutes that pass the floor (1 = most similar,
    0 = not among the first 50); cpos: the same among substitutes with an R01 or R37 (0 = not among the first 10)."""
    co = m == 0
    out = {f"k{k}": np.flatnonzero(co | ((pos >= 1) & (pos <= k))) for k in KS}
    out["r01"] = np.flatnonzero(co | (cpos >= 1))
    out["nocopi"] = np.flatnonzero((pos >= 1) & (pos <= 10))
    return out


def member_losses(scores: np.ndarray, X: np.ndarray) -> tuple:
    """Fall of the mean of the first three scores when each member's reviewers leave and the next in rank move up.

    Returns hit (the member removes one of the first three; decided by membership, never by the size of the loss), loss (0.0 where hit is False, nan when
    fewer than three reviewers remain) and keep (member -> the three who remain, as positions in the rank order)."""
    hit = X[:, :K3].any(1)
    base = float(scores[:K3].mean())
    loss, keep = np.zeros(len(X)), {}
    for i in np.flatnonzero(hit):
        q = np.flatnonzero(~X[i])[:K3]
        if len(q) < K3:
            loss[i] = np.nan
            continue
        loss[i] = base - float(scores[q].mean())
        keep[int(i)] = tuple(int(x) for x in q)
    return hit, loss, keep


def choose(idx: np.ndarray, dv: np.ndarray, Xd: np.ndarray, in_panel: np.ndarray, pred: np.ndarray) -> tuple:
    """The members recruited under the two roster-informed rules.

    idx: positions of the members of the comparable set; dv: scores of the eligible earlier-roster reviewers in rank order; Xd: ties of members to
    these reviewers; in_panel, pred: hit and loss of member_losses on the earlier rosters.
    Returns (class, members under the main rule T1, members under the sensitivity rule T2, rank position of the highest-ranked reviewer within reach or -1).
    N: no reviewer within reach, all members. Z: reviewers within reach, none among the first three: T1 all members, T2 the members tied to the
    highest-ranked reviewer within reach (reviewers within reach with the same score count as that reviewer). P: a reviewer within reach among the first
    three: among the members who would make one of the three ineligible, those with the greatest predicted loss, also when that loss is exactly zero."""
    if not len(idx):
        return "N", idx, idx, -1
    reach = Xd[idx].any(0)
    if not reach.any():
        return "N", idx, idx, -1
    r0 = int(np.argmax(reach))
    if in_panel[idx].any():
        ii = idx[in_panel[idx]]
        if np.isnan(pred[ii]).any():
            return "P", ii[:0], ii[:0], r0
        ch = ii[pred[ii] >= pred[ii].max() - EPS]
        return "P", ch, ch, r0
    top = np.flatnonzero(reach & (np.abs(dv - dv[r0]) <= EPS))
    return "Z", idx, idx[Xd[idx][:, top].any(1)], r0


def target_arrays(t: np.ndarray, free_m: np.ndarray, tmp_m: np.ndarray, Tm: np.ndarray, o: np.ndarray) -> dict:
    """What recruiting each member does at the meeting to each designated target.

    t[q]: row of target q on the meeting roster, -1 when the target is not listed there; free_m, tmp_m: for every row of the meeting roster, eligible before
    the recruitment, and listed as a temporary reviewer; Tm[i, r]: member i is tied to the reviewer of row r; o: the rows of the eligible standing reviewers
    with half scores, in rank order (the first three are the simulated panel).
    Returns att (the target is listed as a standing reviewer), att_el (and is eligible before the recruitment), att_tmp (listed as a temporary reviewer only),
    E[i, q] (recruiting member i makes target q ineligible: att_el and tied), in3 (the target is one of the simulated three) and C[i] (the number of standing
    reviewers eligible before the recruitment whom recruiting member i makes ineligible, with or without half scores)."""
    here = t >= 0
    tt = np.where(here, t, 0)
    att = here & ~tmp_m[tt]
    att_el = att & free_m[tt]
    return {"att": att, "att_el": att_el, "att_tmp": here & tmp_m[tt], "E": Tm[:, tt] & att_el[None, :], "in3": att_el & np.isin(t, o[:K3]),
            "C": (Tm & (free_m & ~tmp_m)[None, :]).sum(1)}


def designated(real: np.ndarray, Xd: np.ndarray, idx: np.ndarray, E: np.ndarray, C: np.ndarray, att: np.ndarray, att_el: np.ndarray, att_tmp: np.ndarray,
               in3: np.ndarray, adv: float) -> dict:
    """The designated-target strategy in one evaluation (Section 3.11): every eligible standing reviewer of the earlier rosters is in turn the reviewer the
    applicant wants excluded. The recruit is drawn with equal chance among the members of the set tied to that reviewer on the earlier rosters; when no member
    is, among all members (the roster-blind choice). Neither the fit rank of a reviewer nor a predicted loss enters the choice.

    real[i]: realized loss of panel fit when member i is recruited; Xd[i, q]: member i is tied to target q on the earlier rosters (targets in rank order);
    idx: the members of the comparable set; E, C, att, att_el, att_tmp, in3: target_arrays; adv: the fit advantage of the evaluation.
    Returns {band: {quantity: mean over the targets of the band}} for the bands that hold a target. Quantities, per target, with `_rb` the same under the
    roster-blind choice: k number of targets; av a recruit is available; att, att_el, att_tmp; inel the target is made ineligible at the meeting; disp the
    target is displaced from the simulated three; oth the number of other reviewers made ineligible (the target not counted); tot the number of all
    reviewers made ineligible; loss the loss of panel fit, split into loss_tgt (the target is displaced; other reviewers may be displaced with it) and
    loss_oth (only other reviewers are displaced); rb the roster-blind loss with the same split; fa = av x adv, the fit advantage of the targets with a
    recruit (for the identity loss - rb = sum over these targets of their difference); adv."""
    A, B = Xd[idx].astype(float), E[idx].astype(float)
    L, Cm = real[idx].astype(float), C[idx].astype(float)
    n_m, n_t = A.shape
    c = A.sum(0)
    av = c > 0
    W = np.where(av, A / np.maximum(c, 1.0), 1.0 / n_m)            # W[i, q]: chance that member i is recruited when q is the designated target
    D = B * in3.astype(float)                                      # recruiting member i displaces target q from the simulated three
    q = {"av": av.astype(float), "att": att.astype(float), "att_el": att_el.astype(float), "att_tmp": att_tmp.astype(float),
         "inel": (W * B).sum(0), "inel_rb": B.mean(0), "disp": (W * D).sum(0), "disp_rb": D.mean(0),
         "oth": (W * (Cm[:, None] - B)).sum(0), "oth_rb": (Cm[:, None] - B).mean(0), "tot": Cm @ W,
         "loss": L @ W, "loss_tgt": (W * D * L[:, None]).sum(0), "loss_oth": (W * (1.0 - D) * L[:, None]).sum(0),
         "rb_tgt": (D * L[:, None]).mean(0), "rb_oth": ((1.0 - D) * L[:, None]).mean(0), "fa": av * float(adv)}
    same = {"tot_rb": float(Cm.mean()), "rb": float(L.mean()), "adv": float(adv)}       # the same for every target: not averaged, so that no rounding enters
    out = {}
    for b, lo, hi in BANDS:
        k = len(av[lo:hi])
        if k:
            out[b] = {"k": float(k), **{name: float(x[lo:hi].mean()) for name, x in q.items()}, **same}
    return out


def evaluation(v: np.ndarray, Xm: np.ndarray, dv: np.ndarray, Xd: np.ndarray, sets: dict, ukey: list, rev_unknown: np.ndarray, rev_noinst: np.ndarray,
               tgt: dict | None = None) -> tuple:
    """One evaluation of one application.

    v: measuring-half fit of the eligible standing reviewers at the meeting, in the order of their selection-half fit; Xm: ties of the members to them.
    dv: selection-half fit of the eligible standing reviewers of the earlier rosters, in rank order; Xd: ties of the members to them.
    sets: name -> positions of the members (member_sets); member 0 is the observed co-PI; "k10" is the set of the main analysis.
    ukey: one school unit per member; rev_unknown, rev_noinst: for the earlier-roster reviewers in rank order, whether the school is not known (institution
    on the study's list) and whether the reviewer is at no institution of the list.
    In class P the evaluation falls in layer 1 when every reviewer within reach among the first three is tied to the same members of the set (always so with
    one such reviewer), and in layer 2 otherwise. The layers are defined by the ties themselves, not by school units. In layer 1 the two ways of choosing
    agree by definition: a recruited member is tied to one of these reviewers, hence to each of them, the highest-ranked one included.
    tgt: target_arrays for the eligible earlier-roster reviewers in rank order, with "adv" the fit advantage of the evaluation; when given, the
    designated-target strategy is evaluated on the set of the main analysis (keys dt_<band>_<quantity>, and dth_<band> = 1 where the band holds a target).
    Returns (realized loss of the observed co-PI's recruitment, increments to the application's sums, counts of broken identities)."""
    inc, bad = {}, {"three_left_meeting": 0, "three_left_earlier": 0, "t1_not_blind_outside_P": 0, "t2_not_t1_outside_Z": 0, "reach_any_not_P": 0, "layer1_disagrees": 0,
                    "dt_split": 0, "dt_order": 0, "dt_blind": 0, "dt_reach_not_d1": 0}
    _, real, _ = member_losses(v, Xm)
    in_panel, pred, keep = member_losses(dv, Xd)
    bad["three_left_meeting"] = int(np.isnan(real).sum())
    bad["three_left_earlier"] = int(np.isnan(pred).sum())
    for name, idx in sets.items():
        if not len(idx):
            continue                      # nobody to recruit: every strategy loses nothing, and the denominator is unchanged
        cls, c1, c2, r0 = choose(idx, dv, Xd, in_panel, pred)
        rb = float(real[idx].mean())
        t1 = float(real[c1].mean()) if len(c1) else float("nan")
        inc["rb_" + name], inc["t1_" + name], inc["P_" + name] = rb, t1, float(cls == "P")
        bad["t1_not_blind_outside_P"] += int(cls != "P" and t1 != rb)
        if name != "k10":
            continue
        t2 = float(real[c2].mean()) if len(c2) else float("nan")
        inc["t2"], inc["c" + cls] = t2, 1.0
        inc["zdiff_in" if cls == "Z" else "zdiff_out"] = t2 - t1
        bad["t2_not_t1_outside_Z"] += int(cls != "Z" and t2 != t1)
        R3 = Xd[idx][:, :K3].any(0)
        bad["reach_any_not_P"] += int(bool(R3.any()) != (cls == "P")) + int((cls == "P") != (0 <= r0 < K3))
        R3x = R3 & ~Xd[0, :K3]
        for r in range(K3):
            inc[f"d1_{r + 1}"], inc[f"d1x_{r + 1}"] = float(R3[r]), float(R3x[r])
        inc["d1_any"], inc["d1x_any"] = float(R3.any()), float(R3x.any())
        inc["unk3"], inc["noinst3"] = float(rev_unknown[:K3].mean()), float(rev_noinst[:K3].mean())
        inc["n_units_reach"] = float(len({ukey[i] for i in idx if Xd[i].any()}))
        if tgt is not None:
            dt = designated(real, Xd, idx, **tgt)
            for b, x in dt.items():
                inc[f"dth_{b}"] = 1.0
                for qn, val in x.items():
                    inc[f"dt_{b}_{qn}"] = val
                bad["dt_split"] += int(abs(x["loss_tgt"] + x["loss_oth"] - x["loss"]) > EPS) + int(abs(x["rb_tgt"] + x["rb_oth"] - x["rb"]) > EPS)
                bad["dt_order"] += int(x["disp"] > x["inel"] + EPS or x["inel"] > x["att_el"] + EPS or x["att_el"] > x["att"] + EPS or x["disp_rb"] > x["inel_rb"] + EPS
                                       or x["inel_rb"] > x["att_el"] + EPS)
            bad["dt_blind"] += int(dt["all"]["rb"] != rb)                                       # the roster-blind loss is that of the main analysis
            bad["dt_reach_not_d1"] += int("r1_3" in dt and abs(dt["r1_3"]["av"] - float(R3.mean())) > EPS)   # reach at ranks 1 to 3 is the mean of D1 at ranks 1, 2 and 3
        if cls == "P":
            agree = bool(Xd[c1, r0].all()) if len(c1) else False
            cols = Xd[idx][:, :K3][:, R3]                # ties of the members of the set to the reviewers within reach among the three
            l1 = bool((cols == cols[:, :1]).all())       # the same members are tied to each of them
            inc["p_agree"], inc["p_l1"], inc["p_l1_agree"], inc["p_l2_agree"] = float(agree), float(l1), float(l1 and agree), float((not l1) and agree)
            bad["layer1_disagrees"] += int(l1 and not agree)
            inc["p_chosen"] = float(len(c1))
            if len(c1) > 1:
                same = len({keep[int(i)] for i in c1}) == 1
                inc["p_tie"], inc["p_tie_same"], inc["p_tie_diff"] = 1.0, float(same), float(not same)
    return float(real[0]), inc, bad
