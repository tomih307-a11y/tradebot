"""Origin-anchored discovery (rules: PREREG_ORIGIN_DISCOVERY.md, frozen before any run). DESCRIPTIVE: no trades, no costs.
Usage: momentum_origin.py run DATA_DIR OUT_DIR | plant DIR | selftest"""
import json, os, sys, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "research_pmo_touch_v2"))
import momentum_comparison as M, momentum_discovery as D
W = 96; LB = 32; GAP = 96; UPA = 8.0; INV = 1.0; NCTRL = 5; OFFS = [0, -4, -8, -16, -32, -96]
FEATS = ["bbw_ratio", "sq6", "sq_active_hours", "since_sq_end_bars", "pmo35_1h_z", "pmo35_1h_diff", "pmo35_1h_slope", "pmo35_1h_minprev", "pmo35_4h_z", "pmo35_4h_diff", "pmo35_4h_slope", "pmo35_4h_minprev",
         "fund_signed", "fund_z", "fund_chg3", "btc_ret96", "breadth16", "mkt_sq_share", "mkt_bbw_med", "btc_ret16"]
PRIMARY = [("BB", "bbw_ratio"), ("SQ6", "sq6"), ("PMO", "pmo35_1h_z"), ("Funding", "fund_signed"), ("Market", "mkt_sq_share")]
PMO_ONLY = {"pmo35_1h": (1, 35, 20, 10), "pmo35_4h": (4, 35, 20, 10)}

def run_len(b):
    """consecutive True run length ending at each bar (0 where False)"""
    out = np.zeros(len(b)); c = 0
    for i, v in enumerate(b): c = c + 1 if v else 0; out[i] = c
    return out
def since_true(b):
    idx = np.where(b, np.arange(len(b)), -1); idx = np.maximum.accumulate(idx); return np.where(idx >= 0, np.arange(len(b)) - idx, np.nan)

def load_all(datadir):
    data = {}
    for p in sorted(glob.glob(f"{datadir}/*.npz")):
        sym = os.path.basename(p)[:-4]; r = M.load(p)
        if r is None: continue
        k, f = r
        if ((k[:, 0] >= M.S_START) & (k[:, 0] < M.CUT2)).sum() < 90 * 96 or len(f) < 50: continue
        data[sym] = (k, f)
    return data

def market_panels(data, grid):
    sqs = {}; bbs = {}
    for sym, (k, f) in data.items():
        t = k[:, 0].astype(np.int64); F = D.base_feats(*(k[:, i] for i in range(6))); sqs[sym] = pd.Series(F["sq6"] >= 4, index=t).astype(float).where(~pd.Series(np.isnan(F["sq6"]), index=t)).reindex(grid); bbs[sym] = pd.Series(F["bbw_ratio"], index=t).reindex(grid)
    S = pd.DataFrame(sqs); B = pd.DataFrame(bbs); n = S.notna().sum(axis=1)
    return S.mean(axis=1).where(n >= 20).values, B.median(axis=1).where(n >= 20).values

def episodes(data, grid, panels):
    mkt_sq, mkt_bb = panels
    cl = pd.DataFrame({s: pd.Series(k[:, 4], index=k[:, 0].astype(np.int64)).reindex(grid) for s, (k, f) in data.items()}, index=grid); r16 = cl / cl.shift(16) - 1
    P = dict(btc96=(cl["BTC_USDT"] / cl["BTC_USDT"].shift(96) - 1).values, btc16=(cl["BTC_USDT"] / cl["BTC_USDT"].shift(16) - 1).values, breadth16=(r16.gt(0).sum(axis=1) / r16.notna().sum(axis=1).clip(lower=1)).where(r16.notna().sum(axis=1) >= 20).values)
    pos = {int(t): i for i, t in enumerate(grid)}; rng = np.random.default_rng(11); EP = []; CT = []
    for sym, (k, f) in data.items():
        t, o, h, l, c, v = (k[:, i] for i in range(6)); n = len(t); F = D.base_feats(t, o, h, l, c, v); gi = np.array([pos[int(x)] for x in t]); Ps = {key: P[key][gi] for key in P}; fts, fr = f[:, 0], f[:, 1]
        wk = pd.to_datetime(t, unit="s").strftime("%G-%V").values
        gapfree = np.zeros(n, bool); gapfree[: n - W - 1] = (t[W + 1:] - t[1: n - W]) == W * 900
        back = np.zeros(n, bool); back[LB - 1:] = (t[LB - 1:] - t[: n - LB + 1]) == (LB - 1) * 900
        valid = (t >= M.S_START) & (t < M.T_HI) & ~((t >= M.T_DEV_END) & (t < M.CUT1)) & gapfree & back
        sq_on = F["sq6"] >= 4; sq_on = np.where(np.isnan(F["sq6"]), False, sq_on); extra = dict(sq_active_hours=run_len(sq_on) / 4.0, since_sq_end_bars=since_true(sq_on), mkt_sq_share=mkt_sq[gi], mkt_bbw_med=mkt_bb[gi])
        for d in (1, -1):
            o_, h_, l_, c_ = D.frame(F, d); A = F["a1"]; m = M.rmin(l_, LB); cond = (h_ >= m + 2 * A) & np.isfinite(A); fresh = cond & ~np.r_[False, cond[:-1]]; fi = np.flatnonzero(fresh)
            lab = D.hit_label(h_, l_, m + UPA * A, m - INV * A); X = D.feats(F, d, fts, fr, Ps, PMO_ONLY); X.update(extra)
            starts = [j for q, j in enumerate(fi) if (q == 0 or j - fi[q - 1] > GAP) and valid[j]]
            if not starts: continue
            # origin: most recent occurrence of the lowest low in the LB bars ending at j
            org = np.array([j - int(np.argmin(l_[j - LB + 1: j + 1][::-1])) for j in starts]); starts = np.array(starts)
            row = dict(sym=np.repeat(sym, len(starts)), dir=np.repeat(d, len(starts)), t_j=t[starts], t_o=t[org], gap_oj=starts - org, launch=lab[starts].astype(int), wk=wk[starts], done_at_j=(c_[starts] - l_[org]) / (UPA * A[starts]), kind=np.repeat("ep", len(starts)))
            for ft in FEATS:
                for off in OFFS: idx = org + off; ok = idx >= 0; row[f"{ft}@{off}"] = np.where(ok, X[ft][np.clip(idx, 0, n - 1)], np.nan)
                row[f"{ft}@j"] = X[ft][starts]
            EP.append(pd.DataFrame(row))
            # matched controls: ordinary swing lows (lowest of +-8 bars) with no candidate within +-32 bars, same ISO week
            swl = pd.Series(l_).rolling(17, center=True, min_periods=17).min().values == l_
            near = pd.Series(cond.astype(float)).rolling(2 * LB + 1, center=True, min_periods=1).max().values > 0
            pool = swl & ~near & valid
            for q, j in enumerate(starts):
                cand = np.flatnonzero(pool & (wk == wk[j]))
                if len(cand):
                    pick = rng.choice(cand, min(NCTRL, len(cand)), replace=False); r2 = dict(sym=np.repeat(sym, len(pick)), dir=np.repeat(d, len(pick)), t_j=t[pick], t_o=t[pick], gap_oj=0, launch=-1, wk=wk[pick], done_at_j=np.nan, kind=np.repeat("ctrl", len(pick)), ep_t=t[j])
                    for ft in FEATS:
                        for off in OFFS: idx = pick + off; r2[f"{ft}@{off}"] = np.where(idx >= 0, X[ft][np.clip(idx, 0, n - 1)], np.nan)
                        r2[f"{ft}@j"] = np.nan
                    CT.append(pd.DataFrame(r2))
    E = pd.concat(EP + CT, ignore_index=True); E["split"] = np.where(E.t_j < M.T_DEV_END, "dev", "val"); return E

def auc_fast(x, y):
    m = np.isfinite(x); x = x[m]; y = y[m]; n1 = int(y.sum()); n0 = len(y) - n1
    if n1 < 20 or n0 < 20: return np.nan
    r = pd.Series(x).rank().values; return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def boot_auc(x, y, wk, B, seed=5):
    m = np.isfinite(x); x = x[m]; y = y[m]; wk = wk[m]; a0 = auc_fast(x, y)
    if np.isnan(a0): return a0, np.nan, np.nan, np.nan
    uw = pd.unique(wk); idx = {w: np.flatnonzero(wk == w) for w in uw}; rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        pick = np.concatenate([idx[w] for w in rng.choice(uw, len(uw))]); bs.append(auc_fast(x[pick], y[pick]))
    bs = np.array([b for b in bs if np.isfinite(b)]); lo, hi = np.percentile(bs, [2.5, 97.5]); p = min(1.0, 2 * min((bs <= .5).sum() + 1, (bs >= .5).sum() + 1) / (len(bs) + 1)); return a0, float(lo), float(hi), float(p)
def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for r, i in enumerate(o): run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj

def analyse(E, outdir, Bsec=300, Bprim=2000):
    os.makedirs(outdir, exist_ok=True); EPs = E[E.kind == "ep"]; CTs = E[E.kind == "ctrl"]; res = {}
    cnt = []
    for sp in ("dev", "val"):
        for d in (1, -1):
            e = EPs[(EPs.split == sp) & (EPs["dir"] == d)]; cnt.append(dict(split=sp, dir=d, episodes=len(e), launches=int(e.launch.sum()), fails=int((e.launch == 0).sum()), base_rate=float(e.launch.mean()), controls=int(((CTs.split == sp) & (CTs["dir"] == d)).sum()), weeks=int(e.wk.nunique()), gap_o_to_j_median=float(e.gap_oj.median()), gap_o_to_j_p90=float(e.gap_oj.quantile(.9)), done_at_j_median_launch=float(e[e.launch == 1].done_at_j.median()), done_at_j_median_fail=float(e[e.launch == 0].done_at_j.median())))
    pd.DataFrame(cnt).to_csv(f"{outdir}/origin_counts.csv", index=False)
    for sp in ("dev", "val"):
        rows = []
        for d in (1, -1):
            e = EPs[(EPs.split == sp) & (EPs["dir"] == d)]; c = CTs[(CTs.split == sp) & (CTs["dir"] == d)]
            for ft in FEATS:
                for off in OFFS + ["j"]:
                    col = f"{ft}@{off}"; a, lo, hi, p = boot_auc(e[col].values, e.launch.values, e.wk.values, Bsec); r = dict(split=sp, dir=d, feature=ft, offset=off, auc_vs_fail=a, lo=lo, hi=hi, p=p, n=int(e[col].notna().sum()), med_launch=float(e[e.launch == 1][col].median()), med_fail=float(e[e.launch == 0][col].median()))
                    if off != "j":
                        x = np.r_[e[e.launch == 1][col].values, c[col].values]; y = np.r_[np.ones((e.launch == 1).sum()), np.zeros(len(c))]; w = np.r_[e[e.launch == 1].wk.values, c.wk.values]; a2, lo2, hi2, p2 = boot_auc(x, y, w, Bsec); r.update(auc_vs_ctrl=a2, lo_ctrl=lo2, hi_ctrl=hi2, med_ctrl=float(c[col].median()))
                    rows.append(r)
        pd.DataFrame(rows).to_csv(f"{outdir}/origin_auc_{sp}.csv", index=False)
        prim = []
        for d in (1, -1):
            e = EPs[(EPs.split == sp) & (EPs["dir"] == d)]
            for g, ft in PRIMARY:
                a, lo, hi, p = boot_auc(e[f"{ft}@-8"].values, e.launch.values, e.wk.values, Bprim, seed=9); prim.append(dict(split=sp, group=g, feature=ft, dir=d, auc=a, lo=lo, hi=hi, p=p))
        P = pd.DataFrame(prim); P["p_holm"] = holm(P.p.values); P.to_csv(f"{outdir}/origin_primary_{sp}.csv", index=False)
    # terciles from Dev, applied to Val: launch rate by tercile for the primary features at -8
    rows = []
    for d in (1, -1):
        dv = EPs[(EPs.split == "dev") & (EPs["dir"] == d)]
        for g, ft in PRIMARY:
            col = f"{ft}@-8"; q = dv[col].quantile([1 / 3, 2 / 3]).values
            for sp in ("dev", "val"):
                e = EPs[(EPs.split == sp) & (EPs["dir"] == d)].copy(); e = e[e[col].notna()]; e["tb"] = np.where(e[col] <= q[0], "low", np.where(e[col] <= q[1], "mid", "high"))
                for tb, y in e.groupby("tb"): rows.append(dict(split=sp, dir=d, feature=ft, tercile=tb, cut_lo=float(q[0]), cut_hi=float(q[1]), n=len(y), launches=int(y.launch.sum()), rate=float(y.launch.mean())))
    pd.DataFrame(rows).to_csv(f"{outdir}/origin_terciles.csv", index=False)
    # market-wide vs idiosyncratic episodes: >=10% of the contracts start an episode in the same direction within +-8 bars of the origin
    rows = []; nsym = EPs.sym.nunique()
    for d in (1, -1):
        e = EPs[EPs["dir"] == d].copy(); b = (e.t_o // 900).astype(int); cnt = b.value_counts(); e["wide"] = [sum(cnt.get(x + j, 0) for j in range(-8, 9)) >= max(3, int(0.10 * nsym)) for x in b]
        for sp in ("dev", "val"):
            for wd, y in e[e.split == sp].groupby("wide"):
                a, lo, hi, p = boot_auc(y["bbw_ratio@-8"].values, y.launch.values, y.wk.values, Bsec); rows.append(dict(split=sp, dir=d, wide=bool(wd), episodes=len(y), launch_rate=float(y.launch.mean()), auc_bbw_ratio_m8=a, lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(f"{outdir}/origin_market_wide.csv", index=False)
    E.to_csv(f"{outdir}/origin_episodes_and_controls.csv.gz", index=False)

def run(datadir, outdir):
    os.makedirs(outdir, exist_ok=True); data = load_all(datadir); assert "BTC_USDT" in data; grid = np.arange(M.S_START - M.WARM, M.CUT2, 900); panels = market_panels(data, grid); E = episodes(data, grid, panels)
    json.dump(dict(symbols=len(data), rows=len(E)), open(f"{outdir}/origin_meta.json", "w")); analyse(E, outdir); print("done", len(E))

def plant(outdir, nsym=40, seed=7):
    """synthetic: long quiet stretch (returns x0.25 over 120 bars) before an up-drift on 50% of 'lows'; the other candidate lows follow ordinary noise. Pipeline must find low bbw_ratio before launches."""
    os.makedirs(outdir, exist_ok=True); t0 = M.S_START - M.WARM; n = (M.CUT2 - t0) // 900; tk = {}
    for i in range(nsym):
        nm = "BTC_USDT" if i == 0 else f"S{i}_USDT"; rng = np.random.default_rng(seed * 100 + i); vol = 0.0015 * np.exp(np.cumsum(rng.normal(0, 0.02, n)) * 0.1); r = rng.standard_t(4, n) * vol; v = rng.lognormal(0, 0.5, n)
        for p in rng.integers(2000, n - 400, 70): r[p - 120:p] *= 0.25; r[p:p + 30] += 0.006
        c = 100 * np.exp(np.cumsum(r)); o = np.r_[c[0], c[:-1]]; h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.0007, n))); l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.0007, n)))
        ts = np.arange(M.S_START - 86400, M.CUT2, 8 * 3600.0); np.savez_compressed(f"{outdir}/{nm}.npz", k=np.c_[t0 + np.arange(n) * 900.0, o, h, l, c, v], f=np.c_[ts, rng.normal(0.0001, 0.0003, len(ts))]); tk[nm] = 0.0004
    json.dump(dict(log={}, taker=tk), open(f"{outdir}/fetch_log.json", "w"))

def selftest():
    # holm + origin definition on a hand-built path
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]), holm([0.01, 0.04, 0.03])
    n = 400; l = np.full(n, 100.0); l[50] = 95.0; l[51] = 95.0; j = 60
    org = j - int(np.argmin(l[j - LB + 1: j + 1][::-1])); assert org == 51, org                                         # tie -> most recent occurrence
    x = np.r_[np.random.default_rng(1).normal(0, 1, 200) + 0.5, np.random.default_rng(2).normal(0, 1, 800)]; y = np.r_[np.ones(200), np.zeros(800)]; a = auc_fast(x, y); assert 0.55 < a < 0.7, a
    print(json.dumps(dict(holm_ok=True, origin_tie_ok=True, auc_sanity=round(a, 3))))

if __name__ == "__main__":
    if sys.argv[1] == "run": run(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "plant": plant(sys.argv[2])
    elif sys.argv[1] == "selftest": selftest()
