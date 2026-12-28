"""Fit of standing reviewers to applications (cluster; one shard per job).

    uv run python -I src/supplementary/seats_and_sections/cluster/c5_rosters.py neighbor SHARD N
        for every application of the main comparison's population, the three study sections of the same review group whose recent awards are closest in
        text to those of the application's own section, and the reviewers their rosters show before T
    uv run python -I src/supplementary/seats_and_sections/cluster/c5_rosters.py events SHARD N
        for every application in the window of a gain or a loss, the listed reviewers and the reviewers behind the change, with their fit, whether or
        not they were listed at that due date

The set-up and the scoring functions are those of build/use_members.py, loaded without its main loop. Everything that decides a column is dated
before T."""

# ruff: noqa: E401, E402, E741, F401, F821, I001  (F821: names from the exec-loaded set-up)

import os, sys, time
from pathlib import Path

os.environ.update(COPI="B", UNIT="school", USE_PAST="1", USE_ALL="1", USE_SYM="0")
os.environ.pop("LAG", None)
MODE, SHARD, NSH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
SRC = Path(__file__).resolve().parents[3]
__file__ = str(SRC / "build" / "use_members.py")
sys.path[:0] = [str(SRC), str(SRC / "build")]
from paths import OUT

TABLES = OUT / "supplementary" / "seats_and_sections" / "tables"
text = Path(__file__).read_text()
CUT = "\non_by = {pn_: g_"
assert text.count(CUT) == 1
exec(text.split(CUT)[0])
O = TABLES / f"c5_{MODE}"
O.mkdir(parents=True, exist_ok=True)
G = pd.read_parquet(TABLES / "section_group.parquet").set_index("code")["irg"].to_dict()
NB = 3


def context(ap):
    """What score() and the ties need about an application, as in use_members.py."""
    due = np.datetime64(ap["due"], "D")
    pids = [int(i) for i in ap["all_pi_ids"] if i is not None and not pd.isna(i)]
    pnm = [lf_of(x.split("|")[1] or "", x.split("|")[0] or "") for x in ap["all_pi_names"]]
    cpi = int(ap["pi_id"])
    at = [ap["cid"] if i == cpi else ci.inst_at(i, np.datetime64(ap["due"]))[0] for i in pids]
    nl = {}
    for c_ in ap["ext"]:
        oth = [j for j, x in enumerate(at) if x != c_]
        ids_ = set().union(*[PI_OA.get(str(pids[j]), set()) for j in oth]) if oth else set()
        nl[c_] = (
            np.unique(np.concatenate([by_aid.get(x, empty) for x in ids_] + [empty])),
            {pnm[j] for j in oth} if len(pnm) == len(pids) else set(ap["pi_names"]),
        )
    shared_app = np.unique(np.concatenate([by_aid.get(x, empty) for x in ap["pi_oa"]] + [empty]))
    return due, pids, at, nl, shared_app, Aemb[row_of[ap["project_num"]]].astype(np.float32)


if MODE == "neighbor":
    pos_ = pd.read_parquet(TABLES / "pos.parquet", columns=["project_num", "when", "srg_key", "activity"])
    pos_ = pos_[pos_["activity"].isin(["R01", "R37"])].drop_duplicates("project_num")
    pos_ = pos_[pos_["srg_key"].isin(set(G)) & pos_["project_num"].isin(set(row_of.keys()))].copy()
    pos_["core"] = pos_["project_num"].str.extract(r"([A-Z]\d\d[A-Z]{2}\d{6})", expand=False)
    pw = pos_["when"].values.astype("datetime64[D]")
    pr = np.array([row_of[x] for x in pos_["project_num"]], dtype=np.int64)
    assert len(pr) > 30000, len(pr)
    ps = pos_["srg_key"].to_numpy()
    pc_ = pos_["core"].to_numpy()
    meet = {c: np.unique(v["date"].values.astype("datetime64[D]")) for c, v in r.groupby("code")}
    codes = sorted(set(G) & set(meet))
    cix = {c: i for i, c in enumerate(codes)}
    psi = np.array([cix.get(c, -1) for c in ps])
    core_rows = {}
    for i, c in enumerate(pc_):
        core_rows.setdefault(c, []).append(i)
    cent = {}

    def centroids(T):
        if T not in cent:
            m = (pw < T) & (pw >= T - TD(3 * 365, "D")) & (psi >= 0)
            E = Aemb[pr[m]].astype(np.float32)
            mu = E.mean(0)
            S = np.zeros((len(codes), E.shape[1]), np.float32)
            np.add.at(S, psi[m], E - mu)
            cent[T] = (S, np.bincount(psi[m], minlength=len(codes)), mu, m)
        return cent[T]

    rows, info = [], []
    ags = sorted(Aapps["agenda"].unique())[SHARD::NSH]
    X = Aapps[Aapps["agenda"].isin(set(ags))]
    say(f"applications of this shard {len(X)}")
    for k_, (_, ap) in enumerate(X.iterrows()):
        pn, code = ap["project_num"], ap["code"]
        due, pids, at, nl, shared_app, av = context(ap)
        T = due
        t1, t3s, t3 = T - TD(365, "D"), T - TD(3 * 365, "D"), T - TD(3 * 365 + 1, "D")
        T_ts, day_T = pd.Timestamp(T), int((T - ONE).astype(np.int64))
        if code not in cix:
            continue
        S, n, mu, m = centroids(T)
        S, n = S.copy(), n.copy()
        core = str(pn)[1:12] if str(pn)[0].isdigit() else str(pn)[:11]
        for i in core_rows.get(ap.get("core", core), core_rows.get(core, [])):
            if m[i]:
                S[psi[i]] -= Aemb[pr[i]].astype(np.float32) - mu
                n[psi[i]] -= 1
        o = cix[code]
        if n[o] < 10:
            info.append((pn, code, "", -1, np.nan, int(n[o]), 0, [], 0))
            continue
        U_ = S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
        cos = U_ @ U_[o]
        ok = [
            c
            for c in codes
            if c != code
            and G[c] == G[code]
            and n[cix[c]] >= 10
            and meet[c][0] <= t3s
            and ((meet[c] >= t1) & (meet[c] < T)).any()
        ]
        ok = sorted(ok, key=lambda c: -cos[cix[c]])[:NB]
        if not ok:
            info.append((pn, code, "", 0, np.nan, int(n[o]), 0, [], 0))
            continue
        cache = {}
        for nb, c2 in enumerate(ok, 1):
            dts, cds = code_rows[c2]
            info.append(
                (
                    pn,
                    code,
                    c2,
                    nb,
                    float(cos[cix[c2]]),
                    int(n[o]),
                    int(n[cix[c2]]),
                    sorted(set(cds[(dts >= t1) & (dts < T)]) - {""}),
                    len(ok),
                )
            )
            for p in sec_people.get(c2, []):
                hs = hist_std[(c2, p)]
                hs = hs[hs < T]
                if not len(hs) or hs[-1] < t3s:
                    continue
                ha = hist_any[(c2, p)]
                ha = ha[ha < T]
                dd, cc_, rr_ = seat[(c2, p)]
                cid_last, ror_last = cc_[dd < T][-1], rr_[dd < T][-1]
                stable = cid_near(p, T, t3s, T - ONE)
                sim, nprof, v, sh = at_due(p, cache, T - TD(5 * 365 + 1, "D"), T, shared_app, av)
                lfp = first_name_key(p)
                if cid_last in nl:
                    sh_ = v[np.isin(v, nl[cid_last][0])] if len(v) else empty
                    co_else = bool(len(sh_[wres[sh_] & (wdate[sh_] >= t3)]))
                    name_else = lfp in nl[cid_last][1]
                else:
                    co_else, name_else = bool(len(sh[wres[sh] & (wdate[sh] >= t3)])), lfp in ap["pi_names"]
                g_else = False
                for x_ in rev_pi.get(p, ()):
                    for j, y_ in enumerate(pids):
                        for s0_, e0_, gpn_ in joint.get((x_, y_), ()):
                            if (
                                gpn_ != pn
                                and s0_ < T_ts
                                and (pd.isna(e0_) or e0_ > T_ts - YEAR * 3)
                                and not (cid_last != "" and at[j] == cid_last and cid_last != ap["cid"])
                            ):
                                g_else = True
                sb_, mb_ = rev_before(p, cid_last, day_T)
                rows.append(
                    (
                        pn,
                        nb,
                        p,
                        bool(hs[-1] >= t1),
                        cid_last,
                        bool(stable),
                        int(sb_),
                        int(mb_),
                        sim,
                        nprof,
                        co_else,
                        name_else,
                        g_else,
                        bool(ror_last != "" and ror_last == ap["org_ror"]),
                        hs[-1],
                        ha[-1],
                    )
                )
        if k_ % 1000 == 0:
            say(f"{k_} applications, {len(rows)} members")
    pd.DataFrame(
        rows,
        columns=[
            "project_num",
            "nb",
            "person",
            "vis",
            "cid",
            "stable",
            "st_b",
            "mk_b",
            "sim",
            "n_prof",
            "co_else",
            "name_else",
            "g_else",
            "inst_ror",
            "last_standing",
            "last_any",
        ],
    ).to_parquet(O / f"members_{SHARD:02d}.parquet", index=False)
    pd.DataFrame(
        info,
        columns=["project_num", "code", "code2", "nb", "cosine", "n_own", "n_nb", "vis_cids_any", "usable"],
    ).to_parquet(O / f"apps_{SHARD:02d}.parquet", index=False)
if MODE == "events":
    ev = pd.read_parquet(TABLES / "seat_people.parquet")
    ev = {c: v for c, v in ev.groupby("code")}
    X = a[(a["cid"] != "") & a["code"].isin(set(ev))]
    ags = sorted(X["agenda"].unique())[SHARD::NSH]
    X = X[X["agenda"].isin(set(ags))]
    rows = []
    say(f"applications of this shard {len(X)}")
    for k_, (_, ap) in enumerate(X.iterrows()):
        pn, code = ap["project_num"], ap["code"]
        if pn not in row_of:
            continue
        T = np.datetime64(ap["due"], "D")
        e = ev[code]
        e = e[
            (e["first"].values.astype("datetime64[D]") <= T) & (e["last"].values.astype("datetime64[D]") >= T)
        ]
        if not len(e):
            continue
        due, pids, at, nl, shared_app, av = context(ap)
        extra = set(e["person"])
        cache = {}
        for p in sec_people.get(code, []):
            hs = hist_std[(code, p)]
            hs = hs[hs < T]
            listed = bool(len(hs) and hs[-1] >= T - TD(365, "D"))
            if not listed and p not in extra:
                continue
            sim, nprof, _, _ = at_due(p, cache, T - TD(5 * 365 + 1, "D"), T, shared_app, av)
            rows.append((pn, p, listed, p in extra, sim, nprof))
        if k_ % 1000 == 0:
            say(f"{k_} applications, {len(rows)} members")
    pd.DataFrame(rows, columns=["project_num", "person", "listed", "event", "sim", "n_prof"]).to_parquet(
        O / f"members_{SHARD:02d}.parquet", index=False
    )
say("shard done")
