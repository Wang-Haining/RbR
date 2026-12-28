"""Tests of choice_rules without data: hand-made cases, and random synthetic applications against a reference written independently with plain loops."""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # the folder of this file (the interpreter is run with -P)
import numpy as np
import choice_rules as cr

dv = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], dtype=np.float32)
def run(X, idx=None, d=dv):
    X = np.array(X, bool)
    idx = np.arange(len(X)) if idx is None else np.array(idx, int)
    hit, pred, keep = cr.member_losses(d, X)
    return cr.choose(idx, d, X, hit, pred), hit, pred, keep
F, T = False, True
(c, t1, t2, r0), *_ = run([[F] * 6, [F] * 6, [F] * 6])
assert c == "N" and list(t1) == [0, 1, 2] and list(t2) == [0, 1, 2] and r0 == -1
(c, t1, t2, r0), hit, pred, _ = run([[F] * 6, [F, F, F, F, T, F], [F, F, F, T, F, F]])
assert c == "Z" and list(t1) == [0, 1, 2] and list(t2) == [2] and r0 == 3 and not hit.any() and (pred == 0).all()
d3 = np.array([0.9, 0.8, 0.7, 0.6, 0.6, 0.4], dtype=np.float32)
(c, t1, t2, r0), *_ = run([[F] * 6, [F, F, F, F, T, F], [F, F, F, T, F, F]], d=d3)
assert c == "Z" and list(t2) == [1, 2]
(c, t1, t2, r0), hit, pred, keep = run([[T, F, F, F, F, F], [F, F, T, F, F, F], [F] * 6])
assert c == "P" and list(t1) == [0] and list(t2) == [0] and r0 == 0 and hit.tolist() == [True, True, False]
assert abs(pred[0] - (0.9 - 0.6) / 3) < 1e-6 and abs(pred[1] - (0.7 - 0.6) / 3) < 1e-6 and pred[2] == 0 and keep[0] == (1, 2, 3)
d5 = np.array([0.9, 0.8, 0.7, 0.7, 0.5, 0.4], dtype=np.float32)
(c, t1, t2, r0), hit, pred, _ = run([[F] * 6, [F, F, T, F, F, F], [F, F, F, F, T, F]], d=d5)     # a predicted loss of exactly zero still decides
assert c == "P" and pred[1] == 0.0 and list(t1) == [1] and list(t2) == [1]
(c, t1, t2, r0), *_ = run([[F, T, F, F, F, F], [F, T, F, F, F, F], [F] * 6])
assert c == "P" and list(t1) == [0, 1]
(c, t1, t2, r0), hit, pred, keep = run([[T, F, F, T, F, F], [T, F, F, F, F, F]])
assert c == "P" and list(t1) == [0] and r0 == 0 and pred[0] > pred[1] and keep[0] == (1, 2, 4)
(c, t1, t2, r0), *_ = run([[T, F, F, F, F, F]], idx=[])
assert c == "N" and len(t1) == 0 and len(t2) == 0
(c, t1, t2, r0), *_ = run([[T, F, F, F, F, F], [F, F, F, T, F, F], [F] * 6], idx=[1, 2])
assert c == "Z" and list(t1) == [1, 2] and list(t2) == [1] and r0 == 3
(c, t1, t2, r0), hit, pred, _ = run([[T, T, T, T, F, F]])
assert c == "P" and np.isnan(pred[0]) and len(t1) == 0
d11 = np.array([0.9, 0.9, 0.7, 0.6, 0.5, 0.4], dtype=np.float32)
(c, t1, t2, r0), hit, pred, keep = run([[T, F, F, F, F, F], [F, T, F, F, F, F]], d=d11)
assert c == "P" and list(t1) == [0, 1] and keep[0] != keep[1]
print("hand-made cases pass")

# the sets
m = np.array([0, 1, 2, 3, 4]); pos = np.array([0, 1, 2, 0, 11]); cpos = np.array([0, 0, 1, 2, 3])
s = cr.member_sets(m, pos, cpos)
assert list(s["k1"]) == [0, 1] and list(s["k3"]) == [0, 1, 2] and list(s["k10"]) == [0, 1, 2] and list(s["k20"]) == [0, 1, 2, 4] and list(s["k50"]) == [0, 1, 2, 4]
assert list(s["r01"]) == [0, 2, 3, 4] and list(s["nocopi"]) == [1, 2]
s0 = cr.member_sets(np.array([0]), np.array([0]), np.array([0]))
assert list(s0["k10"]) == [0] and len(s0["nocopi"]) == 0 and list(s0["r01"]) == [0]
assert set(s) == set(cr.SETS)
print("sets pass")

# a merged school (parts A and B) further down the list joins schools A and B into one unit of the unit table; the reviewer ranked first is in A, those ranked
# second and third in B; member 0 is in A, member 1 in B. Member 1 removes two of the three and is recruited, and is not tied to the reviewer ranked first.
# By the ties themselves this evaluation is in layer 2, so that layer 1 still agrees by definition.
A_, B_, AB_ = 1, 2, 3
revs = [(0, A_), (0, B_), (0, B_), (1, A_), (0, AB_), (1, B_)]
mems = [(0, A_), (0, B_)]
tie_ = lambda mm_, rr_: mm_[0] == rr_[0] and (mm_[1] & rr_[1]) != 0
X_ = np.array([[tie_(a, b) for b in revs] for a in mems], bool)
sets_ = cr.member_sets(np.array([0, 1]), np.array([0, 1]), np.array([0, 0]))
o_, inc_, bad_ = cr.evaluation(dv, X_, dv, X_, sets_, [(0, A_), (0, B_)], np.zeros(6, bool), np.zeros(6, bool))
assert inc_["cP"] == 1 and inc_["p_agree"] == 0 and inc_["p_l1"] == 0 and inc_["p_l2_agree"] == 0 and not any(bad_.values()), (inc_, bad_)
# with the reviewers ranked second and third at another institution, one reviewer is within reach among the three: layer 1, and the rules agree
revs2 = [(0, A_), (1, B_), (1, B_), (1, A_), (0, AB_), (0, B_)]
X2 = np.array([[tie_(a, b) for b in revs2] for a in mems], bool)
o_, inc_, bad_ = cr.evaluation(dv, X2, dv, X2, sets_, [(0, A_), (0, B_)], np.zeros(6, bool), np.zeros(6, bool))
assert inc_["cP"] == 1 and inc_["p_l1"] == 1 and inc_["p_agree"] == 1 and inc_["p_l1_agree"] == 1 and not any(bad_.values()), (inc_, bad_)
# two reviewers of different schools within reach among the three, both tied to the one member whose school is not known: the same members, layer 1
mems3 = [(0, None), (1, A_)]
tie3 = lambda mm_, rr_: mm_[0] == rr_[0] and (mm_[1] is None or (mm_[1] & rr_[1]) != 0)
revs3 = [(0, A_), (0, B_), (1, B_), (1, A_), (2, A_), (2, B_)]
X3 = np.array([[tie3(a, b) for b in revs3] for a in mems3], bool)
assert X3[0].tolist() == [True, True, False, False, False, False] and X3[1].tolist() == [False, False, False, True, False, False]
o_, inc_, bad_ = cr.evaluation(dv, X3, dv, X3, sets_, [(0, "?", 0), (1, A_)], np.zeros(6, bool), np.zeros(6, bool))
assert inc_["cP"] == 1 and inc_["p_l1"] == 1 and inc_["p_agree"] == 1 and not any(bad_.values()), (inc_, bad_)
print("layers by the ties themselves pass (merged school: layer 2; one reviewer within reach: layer 1; one member tied to all: layer 1)")

# ---------------------------------------------------------------- reference with plain loops
def tie(mem, rev):
    """the school rule: same institution unless the schools of both are known and share no part (a school is a set of parts, as a bit mask)"""
    return mem[0] == rev[0] and not (mem[1] is not None and rev[1] is not None and (mem[1] & rev[1]) == 0)
def ref_loss(scores, row):
    if not any(row[q] for q in range(3)):
        return 0.0, False, None
    rest = [q for q in range(len(scores)) if not row[q]][:3]
    if len(rest) < 3:
        return float("nan"), True, None
    return float(scores[:3].mean()) - float(scores[np.array(rest)].mean()), True, tuple(rest)
def reference(v, Xm, dv, Xd, sets, ukey, rev_unknown, rev_noinst):
    M = len(Xm)
    real = [ref_loss(v, Xm[i])[0] for i in range(M)]
    pl = [ref_loss(dv, Xd[i]) for i in range(M)]
    out = {}
    for name, idx in sets.items():
        idx = [int(i) for i in idx]
        if not idx:
            continue
        reach = sorted({q for q in range(len(dv)) for i in idx if Xd[i][q]})
        rb = float(np.mean([real[i] for i in idx]))
        if not reach:
            cls, c1, c2 = "N", idx, idx
        elif reach[0] < 3:
            cands = [i for i in idx if pl[i][1]]
            mx = max(pl[i][0] for i in cands)
            c1 = c2 = [i for i in cands if pl[i][0] >= mx - 1e-12]
            cls = "P"
        else:
            same_score = [q for q in reach if abs(float(dv[q]) - float(dv[reach[0]])) <= 1e-12]
            cls, c1, c2 = "Z", idx, [i for i in idx if any(Xd[i][q] for q in same_score)]
        t1, t2 = float(np.mean([real[i] for i in c1])), float(np.mean([real[i] for i in c2]))
        out["rb_" + name], out["t1_" + name], out["P_" + name] = rb, t1, float(cls == "P")
        if name != "k10":
            continue
        out["t2"], out["c" + cls] = t2, 1.0
        out["zdiff_in" if cls == "Z" else "zdiff_out"] = t2 - t1
        for r in range(3):
            out[f"d1_{r + 1}"] = float(r in reach)
            out[f"d1x_{r + 1}"] = float(r in reach and not Xd[0][r])
        out["d1_any"] = float(any(r in reach for r in range(3)))
        out["d1x_any"] = float(any(r in reach and not Xd[0][r] for r in range(3)))
        out["unk3"], out["noinst3"] = float(np.mean(rev_unknown[:3])), float(np.mean(rev_noinst[:3]))
        out["n_units_reach"] = float(len({ukey[i] for i in idx if any(Xd[i])}))
        if cls == "P":
            agree = all(Xd[i][reach[0]] for i in c1)
            l1 = len({tuple(bool(Xd[i][q]) for i in idx) for q in range(3) if q in reach}) == 1
            out["p_agree"], out["p_l1"], out["p_l1_agree"], out["p_l2_agree"], out["p_chosen"] = float(agree), float(l1), float(l1 and agree), float((not l1) and agree), float(len(c1))
            assert agree or not l1, "layer 1 must agree by definition"
            if len(c1) > 1:
                same = len({pl[i][2] for i in c1}) == 1
                out["p_tie"], out["p_tie_same"], out["p_tie_diff"] = 1.0, float(same), float(not same)
    return real[0], out

rng = np.random.default_rng(42)
seen = {"N": 0, "Z": 0, "P": 0, "tie": 0, "tie_diff": 0, "zero_P": 0, "l2": 0, "t2_ne_t1": 0}
n_ok = 0
while n_ok < 20000:
    n_inst = int(rng.integers(2, 6))
    def people(n, p_unknown, p_none=0.0):
        out = []
        for _ in range(n):
            if rng.random() < p_none:
                out.append((None, None)); continue
            out.append((int(rng.integers(0, n_inst)), None if rng.random() < p_unknown else int(rng.choice([1, 2, 3, 4, 6], p=[0.3, 0.3, 0.15, 0.15, 0.1]))))
        return out
    M = int(rng.integers(1, 8))
    mem = people(M, 0.25)
    nd, nm = int(rng.integers(4, 11)), int(rng.integers(4, 11))
    rd, rm = people(nd, 0.3, 0.1), people(nm, 0.3, 0.1)
    def scores(n):
        x = np.sort(rng.choice(np.round(np.linspace(0.5, 0.95, 12), 3), size=n, replace=True))[::-1] if rng.random() < 0.5 else np.sort(rng.random(n))[::-1]
        return x.astype(np.float32)
    dvv, vv = scores(nd), rng.random(nm).astype(np.float32)        # the measuring half is not sorted: its order is that of the selection half
    Xd = np.array([[tie(a, b) for b in rd] for a in mem], bool)
    Xm = np.array([[tie(a, b) for b in rm] for a in mem], bool)
    if (~Xd).sum(1).min() < 3 or (~Xm).sum(1).min() < 3:
        continue
    mm = np.arange(M)
    pos = np.concatenate([[0], rng.permutation(np.arange(1, M))]) if M > 1 else np.array([0])
    pos = np.where(rng.random(M) < 0.15, 0, pos); pos[0] = 0
    cpos = np.where(rng.random(M) < 0.5, mm, 0); cpos[0] = 0
    sets = cr.member_sets(mm, pos * int(rng.choice([1, 4, 9])), cpos)
    ukey = [(a[0], a[1]) if a[1] is not None else (a[0], "?", i) for i, a in enumerate(mem)]
    rev_unknown = np.array([b[0] is not None and b[1] is None for b in rd]); rev_noinst = np.array([b[0] is None for b in rd])
    o0, inc, bad = cr.evaluation(vv, Xm, dvv, Xd, sets, ukey, rev_unknown, rev_noinst)
    r0, ref = reference(vv, Xm, dvv, Xd, sets, ukey, rev_unknown, rev_noinst)
    assert o0 == r0 and set(inc) == set(ref), (sorted(set(inc) ^ set(ref)))
    assert all(inc[k] == ref[k] for k in inc), {k: (inc[k], ref[k]) for k in inc if inc[k] != ref[k]}
    assert not any(bad.values()), bad
    assert set(inc) <= set(cr.KEYS), sorted(set(inc) - set(cr.KEYS))
    n_ok += 1
    for c in "NZP":
        seen[c] += int(inc.get("c" + c, 0))
    seen["tie"] += int(inc.get("p_tie", 0)); seen["tie_diff"] += int(inc.get("p_tie_diff", 0)); seen["l2"] += int(inc.get("cP", 0) and not inc.get("p_l1", 0))
    seen["zero_P"] += int(inc.get("cP", 0) == 1 and inc["t1_k10"] != inc["rb_k10"] and False) ; seen["t2_ne_t1"] += int(inc.get("zdiff_in", 0) != 0)
assert min(seen["N"], seen["Z"], seen["P"], seen["tie"], seen["tie_diff"], seen["l2"], seen["t2_ne_t1"]) > 50, seen
print("20,000 random synthetic evaluations agree with the reference on every quantity | cases covered:", {k: v for k, v in seen.items() if k != "zero_P"})

# ================================================================ the designated-target strategy (Section 3.11)
# hand-made: three members, five targets on the earlier rosters, seven rows on the meeting roster
Xd_h = np.array([[T, F, F, F, F], [T, F, F, T, F], [F, F, F, F, F]])
t_h = np.array([0, 1, -1, 3, 4])                       # target 2 is not listed at the meeting
tmp_h = np.array([F, T, F, F, F, F, F])                # target 1 is listed as a temporary reviewer
free_h = np.array([T, T, T, F, T, T, T])               # target 3 is not eligible before the recruitment
o_h = np.array([2, 0, 5, 6])                           # eligible standing reviewers with half scores, in rank order; row 4 (target 4) has no half scores
Tm_h = np.array([[T, F, F, F, T, F, F], [T, F, F, T, F, T, F], [F, F, F, F, F, F, T]])
ta = cr.target_arrays(t_h, free_h, tmp_h, Tm_h, o_h)
assert ta["att"].tolist() == [T, F, F, T, T] and ta["att_el"].tolist() == [T, F, F, F, T] and ta["att_tmp"].tolist() == [F, T, F, F, F]
assert ta["in3"].tolist() == [T, F, F, F, F] and ta["C"].tolist() == [2, 2, 1]
assert ta["E"].astype(int).tolist() == [[1, 0, 0, 0, 1], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
real_h = np.array([0.2, 0.5, 0.0])
dt = cr.designated(real_h, Xd_h, np.arange(3), adv=0.1, **ta)
near = lambda a, b: abs(a - b) < 1e-12
rb_h = 0.7 / 3
assert set(dt) == {"all", "r1_3", "r4_10"} and dt["all"]["k"] == 5 and dt["r1_3"]["k"] == 3 and dt["r4_10"]["k"] == 2
a_ = dt["all"]
assert near(a_["av"], 2 / 5) and near(a_["att"], 3 / 5) and near(a_["att_el"], 2 / 5) and near(a_["att_tmp"], 1 / 5)
assert near(a_["inel"], (1 + 1 / 3) / 5) and near(a_["inel_rb"], (2 / 3 + 1 / 3) / 5) and near(a_["disp"], 1 / 5) and near(a_["disp_rb"], (2 / 3) / 5)
assert near(a_["oth"], (1 + 5 / 3 + 5 / 3 + 2 + 4 / 3) / 5) and near(a_["oth_rb"], (1 + 5 / 3 + 5 / 3 + 5 / 3 + 4 / 3) / 5)
assert near(a_["tot"], (2 + 5 / 3 + 5 / 3 + 2 + 5 / 3) / 5) and near(a_["tot_rb"], 5 / 3)
assert near(a_["loss"], (0.35 + rb_h + rb_h + 0.5 + rb_h) / 5) and near(a_["rb"], rb_h) and near(a_["loss_tgt"], 0.35 / 5) and near(a_["loss_oth"], (3 * rb_h + 0.5) / 5)
assert near(a_["rb_tgt"], (0.7 / 3) / 5) and near(a_["rb_oth"], rb_h - (0.7 / 3) / 5) and near(a_["fa"], 0.1 * 2 / 5) and near(a_["adv"], 0.1)
b_ = dt["r1_3"]
assert near(b_["av"], 1 / 3) and near(b_["inel"], 1 / 3) and near(b_["disp"], 1 / 3) and near(b_["loss"], (0.35 + 2 * rb_h) / 3) and near(b_["loss_tgt"], 0.35 / 3)
c_ = dt["r4_10"]
assert near(c_["av"], 1 / 2) and near(c_["inel"], (0 + 1 / 3) / 2) and near(c_["disp"], 0.0) and near(c_["loss"], (0.5 + rb_h) / 2) and near(c_["loss_tgt"], 0.0) and near(c_["oth"], (2 + 4 / 3) / 2)
# the observed co-PI alone: the designated-target strategy is the roster-blind one for every target
d1_ = cr.designated(real_h, Xd_h, np.array([1]), adv=0.1, **ta)
assert all(near(x["loss"], x["rb"]) and near(x["inel"], x["inel_rb"]) and near(x["disp"], x["disp_rb"]) and near(x["oth"], x["oth_rb"]) and near(x["tot"], x["tot_rb"])
           and near(x["loss_tgt"], x["rb_tgt"]) for x in d1_.values())
# every member tied to every target: every member is recruited with equal chance, as under the roster-blind choice
d2_ = cr.designated(real_h, np.ones((3, 5), bool), np.arange(3), adv=0.1, **ta)
assert all(near(x["loss"], x["rb"]) and near(x["inel"], x["inel_rb"]) and near(x["oth"], x["oth_rb"]) and x["av"] == 1.0 for x in d2_.values())
print("designated target: hand-made cases pass")

def ref_designated(real, tied_d, idx, targets, meeting, three, adv):
    """plain loops over persons. tied_d[i][q]: member i tied to target q on the earlier rosters; meeting: person -> (temporary, eligible before the recruitment,
    {members tied}); three: the persons of the simulated panel."""
    names = ("av", "att", "att_el", "att_tmp", "inel", "inel_rb", "disp", "disp_rb", "oth", "oth_rb", "tot", "tot_rb", "loss", "loss_tgt", "loss_oth", "rb", "rb_tgt", "rb_oth", "fa", "adv", "gain")
    pool_m = [x for x, (tmp, free, _) in meeting.items() if not tmp and free]
    per = []
    for q, x in enumerate(targets):
        r = dict.fromkeys(names, 0.0)
        tied = [i for i in idx if tied_d[i][q]]
        here = x in meeting
        tmp, free, who = meeting[x] if here else (False, False, set())
        r["av"], r["att"], r["att_el"], r["att_tmp"] = float(bool(tied)), float(here and not tmp), float(here and not tmp and free), float(here and tmp)
        r["fa"], r["adv"] = float(bool(tied)) * adv, adv
        for key, pool in (("", tied if tied else list(idx)), ("_rb", list(idx))):
            w = 1.0 / len(pool)
            for i in pool:
                hit = here and not tmp and free and i in who
                dis = hit and x in three
                n_other = sum(1 for y in pool_m if y != x and i in meeting[y][2])
                r["inel" + key] += w * hit; r["disp" + key] += w * dis; r["oth" + key] += w * n_other; r["tot" + key] += w * (n_other + int(hit))
                lk, tk, ok_ = ("loss", "loss_tgt", "loss_oth") if key == "" else ("rb", "rb_tgt", "rb_oth")
                r[lk] += w * real[i]; r[tk] += w * real[i] * dis; r[ok_] += w * real[i] * (not dis)
        rb_all = float(np.mean([real[i] for i in idx]))
        r["gain"] = (float(np.mean([real[i] for i in tied])) - rb_all) if tied else 0.0
        per.append(r)
    out = {}
    for b, lo, hi in cr.BANDS:
        sel = per[lo:hi]
        if sel:
            out[b] = {"k": float(len(sel)), **{k: float(np.mean([r[k] for r in sel])) for k in names}}
    return out

rng = np.random.default_rng(42)
seen = {"no_recruit": 0, "not_listed": 0, "temporary": 0, "listed_not_eligible": 0, "no_half_scores": 0, "displaced": 0, "band_11": 0, "no_band_4_10": 0, "negative_difference": 0, "one_member": 0}
n_ok = 0
while n_ok < 6000:
    n_inst = int(rng.integers(2, 9))
    M = int(rng.integers(1, 12))
    mi, ms = rng.integers(0, n_inst, M), rng.integers(0, 3, M)                 # institution and school of each member (school 0: not known)
    n_t = int(rng.integers(3, 26))
    targets = [f"p{i}" for i in range(n_t)]
    inst = {x: int(rng.integers(0, n_inst + 2)) for x in targets}              # two more institutions that hold no member
    extra = [f"n{i}" for i in range(int(rng.integers(3, 14)))]
    inst.update({x: int(rng.integers(0, n_inst + 2)) for x in extra})
    def ties(x, flip):
        """members tied to person x: same institution unless both schools are known and differ; the school of x is read anew for each roster"""
        sx = int(rng.integers(0, 3))
        return {i for i in range(M) if mi[i] == inst[x] and not (ms[i] and sx and ms[i] != sx) and rng.random() >= flip}
    tied_d = np.zeros((M, n_t), bool)
    for q, x in enumerate(targets):
        for i in ties(x, 0.0):
            tied_d[i, q] = True
    listed = [x for x in targets if rng.random() < 0.6] + extra
    listed = [listed[i] for i in rng.permutation(len(listed))]
    meeting = {x: (bool(rng.random() < 0.2), bool(rng.random() < 0.85), ties(x, 0.05)) for x in listed}
    scored = {x: bool(rng.random() < 0.85) for x in listed}
    rows = {x: r for r, x in enumerate(listed)}
    free_m = np.array([meeting[x][1] for x in listed]); tmp_m = np.array([meeting[x][0] for x in listed])
    Tm = np.array([[i in meeting[x][2] for x in listed] for i in range(M)], bool)
    elig = [r for r, x in enumerate(listed) if free_m[r] and not tmp_m[r] and scored[x]]
    if len(elig) < 4:
        continue
    o = np.array(elig)[rng.permutation(len(elig))]
    vv = rng.random(len(o)).astype(np.float32)
    dvv = np.sort(rng.random(n_t))[::-1].astype(np.float32)
    Xm = Tm[:, o]
    if (~tied_d).sum(1).min() < 3 or (~Xm).sum(1).min() < 3:
        continue
    _, real, _ = cr.member_losses(vv, Xm)
    adv = float(rng.random()) + 0.01
    t = np.array([rows.get(x, -1) for x in targets])
    ta = cr.target_arrays(t, free_m, tmp_m, Tm, o)
    pos = np.concatenate([[0], rng.permutation(np.arange(1, M))]) if M > 1 else np.array([0])
    pos = np.where(rng.random(M) < 0.15, 0, pos); pos[0] = 0
    sets = cr.member_sets(np.arange(M), pos, np.zeros(M, int))
    idx = sets["k10"]
    three = {listed[r] for r in o[:3]}
    ref = ref_designated(real, tied_d, [int(i) for i in idx], targets, meeting, three, adv)
    got = cr.designated(real, tied_d, idx, adv=adv, **ta)
    assert set(got) == set(ref), (set(got), set(ref))
    for b in got:
        for k in cr.DTQ:
            assert abs(got[b][k] - ref[b][k]) <= 1e-12, (b, k, got[b][k], ref[b][k])
        # the difference from the roster-blind choice arises only at targets with a recruit: mean over targets of (available) x (mean loss of the tied members - roster-blind loss)
        assert abs((got[b]["loss"] - got[b]["rb"]) - ref[b]["gain"]) <= 1e-12
    ukey = [(int(mi[i]), int(ms[i])) if ms[i] else (int(mi[i]), "?", i) for i in range(M)]
    o0, inc, bad = cr.evaluation(vv, Xm, dvv, tied_d, sets, ukey, np.zeros(n_t, bool), np.zeros(n_t, bool), tgt={**ta, "adv": adv})
    assert not any(bad.values()), bad
    assert set(inc) <= set(cr.KEYS) | set(cr.DKEYS), sorted(set(inc) - set(cr.KEYS) - set(cr.DKEYS))
    for b in got:
        assert inc[f"dth_{b}"] == 1.0 and all(inc[f"dt_{b}_{k}"] == got[b][k] for k in cr.DTQ)
    assert all(f"dth_{b}" not in inc for b, _, _ in cr.BANDS if b not in got)
    assert abs(inc["dt_r1_3_av"] - (inc["d1_1"] + inc["d1_2"] + inc["d1_3"]) / 3) <= 1e-12 and inc["dt_all_rb"] == inc["rb_k10"]
    if len(idx) == 1:
        assert all(abs(got[b]["loss"] - got[b]["rb"]) <= 1e-12 and abs(got[b]["inel"] - got[b]["inel_rb"]) <= 1e-12 and abs(got[b]["oth"] - got[b]["oth_rb"]) <= 1e-12 for b in got)
    n_ok += 1
    a_ = got["all"]
    seen["no_recruit"] += int(a_["av"] < 1); seen["not_listed"] += int((t < 0).any()); seen["temporary"] += int(a_["att_tmp"] > 0); seen["listed_not_eligible"] += int(a_["att"] > a_["att_el"])
    seen["no_half_scores"] += int(any(meeting[x][1] and not meeting[x][0] and not scored[x] for x in targets if x in meeting)); seen["displaced"] += int(a_["disp"] > 0)
    seen["band_11"] += int("r11" in got); seen["no_band_4_10"] += int("r4_10" not in got); seen["negative_difference"] += int(a_["loss"] < a_["rb"] - 1e-9); seen["one_member"] += int(len(idx) == 1)
assert min(seen.values()) >= 40, seen
print(f"designated target: {n_ok:,} random synthetic evaluations agree with a reference written with plain loops over persons, on every quantity and band | cases covered:", seen)
