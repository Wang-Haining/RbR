"""Similarity of every eligible scientist to the observed co-PI, under the candidate definitions of the matching covariate. No roster outcome and no review outcome is read.

    MAXP=300 uv run python -I simf.py SHARD NSHARDS   ->  simf/{top,apps,ref}-SHARD.parquet

Measures of how well candidate c covers the papers of scientist o (papers of the five years before the due date, joint papers left out):
  top3   mean over o's papers of the mean cosine with c's three closest papers, all of c's papers taking part
  mK     the same, but the three closest among a random sample of K of c's papers, in expectation (K = 10, 20, 50; all papers when c has at most K)
  mq     the same with K equal to the number of o's own papers (the candidate is scored at the co-PI's own scale of output); the measure of the protocol
Each is tested by split halves: half of o's papers as the query, the other half as one more candidate among all candidates.
Kept per application and measure: the 150 most similar eligible scientists, with their rank by the cosine of mean vectors (never used to select)."""
import math, os, sys, time
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import T
SH, NSH = int(sys.argv[1]), int(sys.argv[2])
MAXP = int(os.environ.get("MAXP", "300"))
MREF, KEEP = 40, 150
KS = (10, 20, 50)
NAMES = ("top3", "m10", "m20", "m50", "mq")
NEG = float("-inf")
dev = torch.device("cuda")
t0 = time.time()
def say(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)

LMAX = 512
def wtable(K):
    """w[n, r]: weight of the (r+1)-th largest of n values in the expected mean of the three largest of a random sample of K of them."""
    w = np.zeros((LMAX + 1, LMAX), dtype=np.float64)
    for n in range(3, LMAX + 1):
        if K is None or n <= K:
            w[n, :3] = 1 / 3
            continue
        tot = math.comb(n, K)
        for r in range(1, n + 1):
            v = sum(math.comb(r - 1, j) * math.comb(n - r, K - 1 - j) for j in range(3) if K - 1 - j >= 0)
            w[n, r - 1] = v / tot / 3
        assert abs(w[n].sum() - 1) < 1e-9, (n, K, w[n].sum())
    return torch.from_numpy(w.astype(np.float32)).to(dev)
_n = torch.arange(LMAX + 1, dtype=torch.float64, device=dev)[:, None]
_r = torch.arange(1, LMAX + 1, dtype=torch.float64, device=dev)[None, :]
def _lc(a, b):
    return torch.lgamma(a + 1) - torch.lgamma(b + 1) - torch.lgamma(a - b + 1)
_WK = {}
def wk(K):
    """the same table for any K, by log-gamma"""
    if K not in _WK:
        w = torch.zeros(LMAX + 1, LMAX, dtype=torch.float64, device=dev)
        for j in range(min(3, K)):
            ok = (_r <= _n) & (_r - 1 >= j) & (_n - _r >= K - 1 - j) & (_n > K)
            v = torch.exp(_lc((_r - 1).clamp(min=j), torch.tensor(float(j), device=dev)) + _lc((_n - _r).clamp(min=K - 1 - j), torch.tensor(float(K - 1 - j), device=dev)) - _lc(_n.clamp(min=K), torch.tensor(float(K), device=dev)))
            w += torch.where(ok, v, torch.zeros_like(v))
        w = w / 3
        small = (_n <= K) & (_n >= 3)
        w = torch.where(small.expand_as(w), torch.zeros_like(w), w)
        w[3 : K + 1, :3] = 1 / 3
        _WK[K] = w.float()
    return _WK[K]
WT = {"top3": wtable(None), **{f"m{K}": wtable(K) for K in KS}}
for K in (10, 20, 50):
    d = float((wk(K) - WT[f"m{K}"]).abs().max())
    assert d < 1e-5, (K, d)
for K in range(3, MAXP + 1):   # all tables before the large arrays, so that nothing small is allocated between them later
    wk(K)
say("log-gamma weight table agrees with the exact one for K = 10, 20, 50 | tables held", len(_WK))
FW = tuple(WT)
say("weight tables", {k: tuple(v.shape) for k, v in WT.items()})

os.makedirs(f"{T}/simf", exist_ok=True)
ids = pd.read_parquet(f"{T}/emb/all_ids.parquet")
N = len(ids)
E = torch.from_numpy(np.load(f"{T}/emb/all.npy")).to(dev)
pp = pd.read_parquet(f"{T}/tab/papers.parquet").merge(ids.loc[ids.found, ["work_id", "row"]], on="work_id")
pp["day"] = pp["d"].values.astype("datetime64[D]").astype(np.int64)
pp["tk"] = pd.factorize(pp["tkey"])[0]
pp = pp.sort_values(["pi_id", "day", "work_id"]).reset_index(drop=True)
upid, pidx = np.unique(pp["pi_id"].values, return_inverse=True)
KEY = pidx.astype(np.int64) * 1_000_000 + pp["day"].values
p_row, p_tk = pp["row"].values.astype(np.int64), pp["tk"].values.astype(np.int64)
pid2idx = pd.Series(np.arange(len(upid)), index=upid)
def window(pids, due):
    ix = pid2idx.reindex(pids).values
    ok = ~np.isnan(ix)
    k = np.where(ok, ix, 0).astype(np.int64) * 1_000_000
    lo, hi = np.searchsorted(KEY, k + due - 1825), np.searchsorted(KEY, k + due)
    return np.where(ok, lo, 0), np.where(ok, hi, 0)

CD = pd.read_parquet(f"{T}/tab/cands.parquet")
CD["dday"] = pd.to_datetime(CD["due"]).values.astype("datetime64[D]").astype(np.int64)
AP = pd.read_parquet(f"{T}/tab/apps.parquet")
AP["dday"] = AP["due"].values.astype("datetime64[D]").astype(np.int64)
dues = np.sort(AP["dday"].unique())
say("papers", len(pp), "| persons", len(upid), "| due dates", len(dues), "| MAXP", MAXP)
top_rows, app_rows, ref_rows = [], [], []
for di, due in enumerate(dues):
    if di % NSH != SH:
        continue
    cd = CD[(CD.dday == due) & CD.linked].reset_index(drop=True)
    lo, hi = window(cd.pi_id.values, due)
    n = hi - lo
    keep = (n >= 5) & (n <= MAXP)
    cd, lo, n = cd[keep].reset_index(drop=True), lo[keep], n[keep]
    Lp = np.maximum(8, 2 ** np.ceil(np.log2(n)).astype(np.int64))
    order = np.argsort(Lp, kind="stable")
    cd, lo, n, Lp = cd.iloc[order].reset_index(drop=True), lo[order], n[order], Lp[order]
    C = len(cd)
    idx_parts, tk_parts, buckets, o, c0 = [], [], [], 0, 0
    for Lb in np.unique(Lp):
        m = np.flatnonzero(Lp == Lb)
        cnt = n[m]
        rr = np.repeat(np.arange(len(m)), cnt)
        cc = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        srcp = np.repeat(lo[m], cnt) + cc
        ix = np.full((len(m), Lb), N, dtype=np.int64); tk = np.full((len(m), Lb), -1, dtype=np.int64)
        ix[rr, cc], tk[rr, cc] = p_row[srcp], p_tk[srcp]
        idx_parts.append(ix.reshape(-1)); tk_parts.append(tk.reshape(-1)); buckets.append((o, c0, len(m), int(Lb)))
        o += len(m) * int(Lb); c0 += len(m)
    idx_t = torch.from_numpy(np.concatenate(idx_parts)).to(dev)
    tk_t = torch.from_numpy(np.concatenate(tk_parts)).to(dev)
    pad_t = idx_t == N
    Eb = E[idx_t].float()
    cen = torch.nn.functional.normalize(torch.cat([Eb[o_ : o_ + Cb * Lb].view(Cb, Lb, 768).sum(1) for o_, _, Cb, Lb in buckets], 0), dim=1)
    c_pid, c_cid, c_lf = cd.pi_id.values, cd.cid.fillna("").values, cd.lf.fillna("").values
    sec_index = {}
    for i, v in enumerate(cd.secs.values):
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            for s_ in v:
                sec_index.setdefault(s_, []).append(i)
    sec_index = {k: np.array(v) for k, v in sec_index.items()}

    def raw(q_rows, q_tk, extra=None):
        """per candidate and query paper: the forward value of every forward measure; per candidate: joint-paper mask and valid papers"""
        Q = E[q_rows].float()
        nq = len(q_rows)
        S = Eb @ Q.T
        shared = torch.isin(tk_t, q_tk)
        bad = pad_t | shared
        S.masked_fill_(bad[:, None], NEG)
        M = torch.zeros(C, nq, dtype=torch.bool, device=dev)
        tabs = {**WT, **(extra or {})}
        nv, Tm = [], {k: [] for k in tabs}
        for o_, c_, Cb, Lb in buckets:
            blk = S[o_ : o_ + Cb * Lb].view(Cb, Lb, nq)
            sh = shared[o_ : o_ + Cb * Lb].view(Cb, Lb)
            hs = sh.any(1).nonzero().flatten()
            if len(hs):
                m_ = (tk_t[o_ : o_ + Cb * Lb].view(Cb, Lb)[hs][:, :, None] == q_tk[None, None, :]).any(1)
                M[c_ + hs] = m_
                blk[hs] = blk[hs].masked_fill(m_[:, None, :], NEG)
            nvb = (~bad[o_ : o_ + Cb * Lb]).view(Cb, Lb).sum(1)
            nv.append(nvb)
            srt = blk.sort(dim=1, descending=True).values
            srt = torch.where(torch.isfinite(srt), srt, torch.zeros_like(srt))
            for k in tabs:
                Tm[k].append(torch.einsum("clq,cl->cq", srt, tabs[k][nvb][:, :Lb]))
            del srt
        return S, M, torch.cat(nv), {k: torch.cat(v, 0) for k, v in Tm.items()}, bad

    def agg(Tm, M, cols=None):
        if cols is not None:
            Tm, M = Tm[:, cols], M[:, cols]
        Wt = (~M).float()
        npu = Wt.sum(1)
        return (Tm * Wt).sum(1) / npu.clamp(min=1), npu

    def profile_scores(Qq, Qp, tabs):
        """the measures for a profile given by its paper vectors Qp, against query papers Qq"""
        X = Qq @ Qp.T
        srt = X.sort(dim=1, descending=True).values
        npf = Qp.shape[0]
        return {k: float((srt * w[npf][None, :npf]).sum(1).mean()) for k, w in tabs.items()}

    # ---- reference pairs: scientists funded through the same study section, and any two scientists
    rng = np.random.default_rng([42, int(due)])
    has = np.array([v is not None and not (isinstance(v, float) and np.isnan(v)) and len(v) > 0 for v in cd.secs.values])
    qs_ = rng.choice(np.flatnonzero(has), size=min(MREF, int(has.sum())), replace=False)
    for qi in qs_:
        o_, c_, Cb, Lb = next(b for b in buckets if b[1] <= qi < b[1] + b[2])
        sl = slice(o_ + (qi - c_) * Lb, o_ + (qi - c_) * Lb + int(n[qi]))
        S, M, nvalid, Tm, bad = raw(idx_t[sl], tk_t[sl], {"mq": wk(int(n[qi]))})
        sc = {}
        for k in NAMES:
            sc[k], npu = agg(Tm[k], M)
        ok_t = (nvalid >= 3) & (npu >= 3)
        ok_t[qi] = False
        ok = ok_t.cpu().numpy()
        vals = {k: v.cpu().numpy() for k, v in sc.items()}
        same = np.unique(np.concatenate([sec_index[x] for x in cd.secs.values[qi]]))
        same = same[ok[same]]
        if len(same) > 60:
            same = rng.choice(same, 60, replace=False)
        allok = np.flatnonzero(ok)
        rnd = rng.choice(allok, min(60, len(allok)), replace=False)
        for kind, arr in (("same", same), ("rand", rnd)):
            for i in arr:
                ref_rows.append((int(due), kind, int(c_pid[qi]), int(c_pid[i]), int(n[qi]), int(n[i]), *(float(vals[k][i]) for k in NAMES)))
        del S, M, Tm

    # ---- applications
    ap = AP[(AP.dday == due) & AP.copi_linked].reset_index(drop=True)
    alo, ahi = window(ap.copi.values, due)
    for j, a in enumerate(ap.itertuples()):
        nq = int(ahi[j] - alo[j])
        rec = {"project_num": a.project_num, "dday": int(due), "n_q": nq, "n_cand": C, "scored": False}
        if nq < 5 or nq > MAXP:
            app_rows.append(rec); continue
        q_rows = torch.from_numpy(p_row[alo[j] : ahi[j]]).to(dev); q_tk = torch.from_numpy(p_tk[alo[j] : ahi[j]]).to(dev)
        rng = np.random.default_rng([42, int(due), j])
        perm = rng.permutation(nq)
        qh, ph = perm[: nq // 2], perm[nq // 2 :]
        KH = max(3, len(qh))
        S, M, nvalid, Tm, bad = raw(q_rows, q_tk, {"mq": wk(nq), "mqh": wk(KH)})
        full, npu = {}, None
        for k in NAMES:
            full[k], npu = agg(Tm[k], M)
        ok = ((nvalid >= 3) & (npu >= 3)).cpu().numpy()
        npu_np, nv_np = npu.cpu().numpy(), nvalid.cpu().numpy()
        cs = (cen @ torch.nn.functional.normalize(E[q_rows].float().sum(0), dim=0)).cpu().numpy()
        team = set(int(x) for x in a.team) if a.team is not None else set()
        ex = (c_pid == a.copi) | np.isin(c_pid, list(team)) | (c_cid == (a.app_cid or "~")) | np.isin(c_lf, list(a.listed) if a.listed is not None else [])
        el = ok & ~ex
        e_i = np.flatnonzero(el)
        cr = np.empty(len(e_i), dtype=np.int64); cr[np.argsort(-cs[e_i], kind="stable")] = np.arange(1, len(e_i) + 1)
        fn = {k: v.cpu().numpy() for k, v in full.items()}
        for k in NAMES:
            od = np.argsort(-fn[k][e_i], kind="stable")[:KEEP]
            for rk, t in enumerate(od, 1):
                i = e_i[t]
                top_rows.append((a.project_num, k, rk, int(c_pid[i]), float(fn[k][i]), int(n[i]), int(npu_np[i]), int(nv_np[i]), int(cr[t])))
        # split halves
        qh_t = torch.from_numpy(qh).to(dev)
        half, npuh = {}, None
        for k in NAMES:
            half[k], npuh = agg(Tm["mqh" if k == "mq" else k], M, qh_t)
        Qall = E[q_rows].float()
        me = profile_scores(Qall[qh_t], Qall[torch.from_numpy(ph).to(dev)], {**WT, "mq": wk(KH)})
        okh = ((nvalid >= 3) & (npuh >= 1)).cpu().numpy() & ~ex
        rec.update(scored=True, n_elig=int(el.sum()), n_elig_canon=int((c_cid[e_i] != "").sum()), n_excluded=int((ok & ex).sum()), n_undefined=int((~ok & ~ex).sum()),
                   n_shared_cands=int(M.any(1).sum()), n_qh=len(qh), n_ph=len(ph))
        for k in NAMES:
            h = np.sort(half[k].cpu().numpy()[okh])[::-1]
            rec[f"self_{k}"] = me[k]
            rec[f"rank_{k}"] = int(1 + (h > me[k]).sum())
            rec[f"h1_{k}"], rec[f"h10_{k}"], rec[f"hmed_{k}"] = float(h[0]), float(h[9]), float(np.median(h))
        app_rows.append(rec)
        del S, M, Tm
    say("due", di, "| candidates", C, "| applications", len(ap))
    del Eb, idx_t, tk_t, pad_t, cen
    torch.cuda.empty_cache()
pd.DataFrame(top_rows, columns=["project_num", "measure", "rank", "pi_id", "s", "n_cand", "n_copi_used", "n_cand_used", "cen_rank"]).to_parquet(f"{T}/simf/top-{SH}.parquet", index=False)
pd.DataFrame(app_rows).to_parquet(f"{T}/simf/apps-{SH}.parquet", index=False)
pd.DataFrame(ref_rows, columns=["dday", "kind", "q", "c", "n_q", "n_c", *NAMES]).to_parquet(f"{T}/simf/ref-{SH}.parquet", index=False)
say("done | applications scored", sum(r["scored"] for r in app_rows), "of", len(app_rows), "| reference pairs", len(ref_rows))
