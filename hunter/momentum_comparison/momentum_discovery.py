"""Crypto Hunter - DESCRIPTIVE discovery study: what happens in MEXC USDT-perp 15m data BEFORE a strong price wave starts. NOT a backtest, no trades, no costs.
Usage: momentum_discovery.py run DATA_DIR OUT_DIR     (DATA_DIR = the npz files written by momentum_comparison.py fetch; nothing is downloaded here)
       momentum_discovery.py plant DIR                (writes SYNTHETIC data with a planted precursor, to prove the pipeline can detect one)
       momentum_discovery.py selftest                 (look-ahead truncation test on synthetic data)
Wave (fixed before any result): from bar s (closed), entry reference = open of s+1, A = ATR(14) of the last closed 1H candle at s. (superseded: see run()) UP wave if within the next 96 bars (24h) price reaches +8A BEFORE it touches -2A
(same-candle tie = fails). DOWN mirrored. Onset = first qualifying bar of a run; at most one onset per symbol/direction per 96 bars. Future data is used ONLY for this label; every feature uses candles closed at or before bar s."""
import json, os, sys, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "research_pmo_touch_v2"))
import momentum_comparison as M, pmo_lib as PL
W = 96; UPA, DNA = 8.0, 2.0; NCTRL = 5
OFFS = [-96, -48, -24, -12, -8, -4, -2, -1, 0, 1, 2, 4, 8]

def frame(F, d):
    """long-frame (DOWN mirrored: price' = -price, high'/low' swapped); ranges, ATR and volume are unchanged"""
    if d == 1: return F["o"], F["h"], F["l"], F["c"]
    return -F["o"], -F["l"], -F["h"], -F["c"]

def waves(o, h, l, a1):
    """label[s]: +6A before -2A inside the next W bars starting at open of s+1 (needs W consecutive bars)."""
    n = len(o); lab = np.zeros(n, bool); mfe = np.full(n, np.nan); mae = np.full(n, np.nan); IU = np.full(n, -1)
    from numpy.lib.stride_tricks import sliding_window_view as sw
    if n < W + 3: return lab, mfe, mae, IU
    H = sw(h[1:], W)[: n - W - 1]; Lw = sw(l[1:], W)[: n - W - 1]; e = o[1: n - W]; A = a1[: n - W - 1]; up = (e + UPA * A)[:, None]; dn = (e - DNA * A)[:, None]
    hu = H >= up; ld = Lw <= dn; iu = np.where(hu.any(1), hu.argmax(1), W + 1); idn = np.where(ld.any(1), ld.argmax(1), W + 1)
    ok = np.isfinite(A) & np.isfinite(e); lab[: n - W - 1] = ok & (iu < W) & (iu < idn)
    mfe[: n - W - 1] = (H.max(1) - e) / A; mae[: n - W - 1] = (e - Lw.min(1)) / A; IU[: n - W - 1] = np.where(iu < W, iu, -1); return lab, mfe, mae, IU

def pivots(x, n=3, low=True):
    r = pd.Series(x); f = (r.rolling(n, min_periods=n).min().shift(1) if low else r.rolling(n, min_periods=n).max().shift(1)); b = (r[::-1].rolling(n, min_periods=n).min().shift(1)[::-1] if low else r[::-1].rolling(n, min_periods=n).max().shift(1)[::-1])
    return np.flatnonzero((x < f.values) & (x < b.values)) if low else np.flatnonzero((x > f.values) & (x > b.values))

def pmo_feats(F, d, key):
    """PMO on 1H closes (or 4H); value at 15m bar i = last candle CLOSED at or before the close of i. z = scaled by the contract's own rolling std; signed into the wave direction."""
    t, o, h, l, c, v = F["t"], F["o"], F["h"], F["l"], F["c"], F["v"]; out = {}
    for nm, (tf, a, b, s) in key.items():
        step = 3600 * tf; hr = (t // step) * step; df = pd.DataFrame(dict(hr=hr, c=c)); g = df.groupby("hr"); cnt = g.c.size(); cl = g.c.last(); cl = cl[cnt == 4 * tf]
        if len(cl) < 60: out.update({f"{nm}_z": np.full(len(t), np.nan), f"{nm}_diff": np.full(len(t), np.nan), f"{nm}_slope": np.full(len(t), np.nan), f"{nm}_since_cross": np.full(len(t), np.nan), f"{nm}_since_zero": np.full(len(t), np.nan), f"{nm}_minprev": np.full(len(t), np.nan)}); continue
        p, sg = PL.pmo(cl.values, a, b, s); sd = pd.Series(p).rolling(250, min_periods=100).std().values; z = d * p / sd; dif = d * (p - sg) / sd; sl = d * (p - np.r_[np.full(3, np.nan), p[:-3]]) / sd
        sgn = np.sign(d * (p - sg)); cr = np.r_[False, (sgn[1:] > 0) & (sgn[:-1] <= 0)]; zg = np.sign(d * p); zc = np.r_[False, (zg[1:] > 0) & (zg[:-1] <= 0)]
        def since(ev): idx = np.where(ev, np.arange(len(ev)), -1); idx = np.maximum.accumulate(idx); return np.where(idx >= 0, np.arange(len(ev)) - idx, np.nan)
        mn = pd.Series(d * p / sd).rolling(100, min_periods=50).min().values
        k = np.searchsorted(cl.index.values.astype(float) + step, t + 900, side="right") - 1; ok = k >= 0; kk = np.where(ok, k, 0); m = lambda x: np.where(ok, x[kk], np.nan)
        out.update({f"{nm}_z": m(z), f"{nm}_diff": m(dif), f"{nm}_slope": m(sl), f"{nm}_since_cross": m(since(cr)), f"{nm}_since_zero": m(since(zc)), f"{nm}_minprev": m(mn)})
    return out
PMOS = {"pmo35_1h": (1, 35, 20, 10), "pmo4_1h": (1, 4, 20, 10), "pmo35_4h": (4, 35, 20, 10)}

def feats(F, d, fts, frates, P, pm):
    o, h, l, c = frame(F, d); v, a15, a1, n = F["v"], F["a15"], F["a1"], len(F["t"]); X = {}
    ret = lambda k: (c - M.sh(c, k)) / a1
    X["bbw_ratio"] = F["bbw_ratio"]; X["sq6"] = F["sq6"]; X["atr_ratio"] = a15 / M.rmean(a15, 96, 1)
    hi, lo = M.rmax(h, 96), M.rmin(l, 96); X["range24_atr"] = (hi - lo) / a1; X["pos24"] = (c - lo) / (hi - lo)
    X["dist_hi24_atr"] = (hi - c) / a1; X["dist_lo24_atr"] = (c - lo) / a1
    b = M.rmean(v, 96, 1); X["vr1"] = v / b; X["vr4"] = M.rmean(v, 4) / b; X["vr12"] = M.rmean(v, 12) / b; X["vr48_vs_3d"] = M.rmean(v, 48) / M.rmean(v, 288, 48)
    X["ret4"], X["ret16"], X["ret96"] = ret(4), ret(16), ret(96); X["bar_rng_a15"] = (h - l) / a15; X["bar_ret_a15"] = (c - o) / a15
    quiet_hv = ((v / b >= 1.5) & ((h - l) <= 0.7 * a15)).astype(float); X["absorb16"] = pd.Series(quiet_hv).rolling(16, min_periods=16).sum().values
    sgn = np.sign(c - o) * v; X["vol_pressure16"] = pd.Series(sgn).rolling(16, min_periods=16).sum().values / pd.Series(v).rolling(16, min_periods=16).sum().values
    prior_lo = M.rmin(l, 96, 8); recent_lo = M.rmin(l, 8); X["sweep8"] = ((recent_lo < prior_lo) & (c > prior_lo)).astype(float); X["sweep_depth_atr"] = np.where(recent_lo < prior_lo, (prior_lo - recent_lo) / a1, 0.0)
    # swing structure (fractal n=3, a pivot at p is known only at p+3)
    pl = pivots(l, 3, True); ph = pivots(h, 3, False); idx = np.arange(n)
    def last2(piv, arr):
        j = np.searchsorted(piv, idx - 3, side="right") - 1; ok = j >= 1; j2 = np.where(ok, j, 1); return np.where(ok, arr[piv[j2]], np.nan), np.where(ok, arr[piv[j2 - 1]], np.nan), np.where(j >= 0, idx - piv[np.where(j >= 0, j, 0)], np.nan)
    if len(pl) >= 3 and len(ph) >= 3:
        a, bb, since_l = last2(pl, l); X["hl"] = (a > bb).astype(float); X["last_swing_low_dist_atr"] = (c - a) / a1; X["bars_since_swing_low"] = since_l
        a, bb, since_h = last2(ph, h); X["hh"] = (a > bb).astype(float); X["bars_since_swing_high"] = since_h
    else:
        for k in ("hl", "last_swing_low_dist_atr", "bars_since_swing_low", "hh", "bars_since_swing_high"): X[k] = np.full(n, np.nan)
    # funding (settled at or before the close of bar s); signed so that > 0 = crowd positioned WITH the wave direction
    j = np.searchsorted(fts, F["t"] + 900, side="right") - 1; ok = j >= 0; jj = np.where(ok, j, 0); r = np.where(ok, frates[jj], np.nan)
    fm = pd.Series(frates).rolling(90, min_periods=30).mean().shift(1).values; fs = pd.Series(frates).rolling(90, min_periods=30).std().shift(1).values; r3 = np.r_[np.full(3, np.nan), frates[:-3]]
    X["fund_signed"] = d * r; X["fund_z"] = d * np.where(ok, (frates[jj] - fm[jj]) / fs[jj], np.nan); X["fund_chg3"] = d * np.where(ok, frates[jj] - r3[jj], np.nan)
    X["btc_ret96"] = d * P["btc96"]; X["btc_ret16"] = d * P["btc16"]; X["breadth16"] = P["breadth16"] if d == 1 else 1 - P["breadth16"]
    X.update(pmo_feats(F, d, pm)); return X

def base_feats(t, o, h, l, c, v):
    F = M.features(t, o, h, l, c, v); ht, ho, hh, hl, hc, hv = M.make_1h(t, o, h, l, c, v); sma = pd.Series(hc).rolling(20, min_periods=20).mean().values; sd = pd.Series(hc).rolling(20, min_periods=20).std(ddof=0).values
    bbw = 4 * sd / sma; ratio = bbw / pd.Series(bbw).rolling(168, min_periods=100).median().shift(1).values; k = np.searchsorted(ht + 3600, t + 900, side="right") - 1; ok = k >= 0
    F["bbw_ratio"] = np.where(ok, ratio[np.where(ok, k, 0)], np.nan); F["sq6"] = F["sq6"]; return F

def auc(x1, x0):
    x1 = x1[np.isfinite(x1)]; x0 = x0[np.isfinite(x0)]
    if len(x1) < 20 or len(x0) < 20: return np.nan
    r = pd.Series(np.r_[x1, x0]).rank().values; return float((r[: len(x1)].sum() - len(x1) * (len(x1) + 1) / 2) / (len(x1) * len(x0)))

def hit_label(h, l, up, dn):
    """label[j]: within bars j+1..j+W the high reaches up[j] BEFORE the low reaches dn[j] (same-candle tie = fails). Needs W bars after j."""
    from numpy.lib.stride_tricks import sliding_window_view as sw
    n = len(h); lab = np.zeros(n, bool)
    if n < W + 3: return lab
    H = sw(h[1:], W)[: n - W - 1]; Lw = sw(l[1:], W)[: n - W - 1]; hu = H >= up[: n - W - 1, None]; ld = Lw <= dn[: n - W - 1, None]
    iu = np.where(hu.any(1), hu.argmax(1), W + 1); idn = np.where(ld.any(1), ld.argmax(1), W + 1); ok = np.isfinite(up[: n - W - 1]) & np.isfinite(dn[: n - W - 1]); lab[: n - W - 1] = ok & (iu < W) & (iu < idn); return lab

def run(datadir, outdir):
    """Candidates (long frame): bar j whose HIGH is >= 2A above the lowest low of the last 32 bars (m), first such bar of the run (a '+2A bounce off an 8h low'). LAUNCH if, from j+1, price reaches m+8A before it touches m-1A within 24h; otherwise FAIL.
    Everything used as a feature is known at the close of j. The label uses the future only to classify."""
    os.makedirs(outdir, exist_ok=True); fl = json.load(open(f"{datadir}/fetch_log.json")); data = {}
    for p in sorted(glob.glob(f"{datadir}/*.npz")):
        sym = os.path.basename(p)[:-4]; r = M.load(p)
        if r is None: continue
        k, f = r
        if ((k[:, 0] >= M.S_START) & (k[:, 0] < M.CUT2)).sum() < 90 * 96 or len(f) < 50: continue
        data[sym] = (k, f)
    assert "BTC_USDT" in data; grid = np.arange(M.S_START - M.WARM, M.CUT2, 900)
    cl = pd.DataFrame({s: pd.Series(k[:, 4], index=k[:, 0].astype(np.int64)).reindex(grid) for s, (k, f) in data.items()}, index=grid)
    r16 = cl / cl.shift(16) - 1; P = dict(btc96=(cl["BTC_USDT"] / cl["BTC_USDT"].shift(96) - 1).values, btc16=(cl["BTC_USDT"] / cl["BTC_USDT"].shift(16) - 1).values, breadth16=(r16.gt(0).sum(axis=1) / r16.notna().sum(axis=1).clip(lower=1)).where(r16.notna().sum(axis=1) >= 20).values)
    pos = {int(t): i for i, t in enumerate(grid)}; rows = []; prof = []; rng = np.random.default_rng(11)
    series_names = ("vr1", "rng_a15", "ret_a15", "pmo_diff", "pos24", "atr_ratio", "vr12")
    for sym, (k, f) in data.items():
        t, o, h, l, c, v = (k[:, i] for i in range(6)); F = base_feats(t, o, h, l, c, v); gi = np.array([pos[int(x)] for x in t]); Ps = {key: P[key][gi] for key in P}; fts, fr = f[:, 0], f[:, 1]
        wk = pd.to_datetime(t, unit="s").strftime("%G-%V").values; n = len(t)
        gapfree = np.zeros(n, bool); gapfree[: n - W - 1] = (t[W + 1:] - t[1: n - W]) == W * 900
        valid_t = (t >= M.S_START) & (t < M.T_HI) & ~((t >= M.T_DEV_END) & (t < M.CUT1)) & gapfree
        for d in (1, -1):
            o_, h_, l_, c_ = frame(F, d); A = F["a1"]; m = M.rmin(l_, 32); cond = h_ >= m + 2 * A; cand = cond & ~np.r_[False, cond[:-1]] & valid_t & np.isfinite(A)
            lab = hit_label(h_, l_, m + UPA * A, m - 1.0 * A); X = feats(F, d, fts, fr, Ps, PMOS)
            ci = np.flatnonzero(cand); keep = []; last = -10 ** 9
            for j in ci:
                if j - last > 32: keep.append(j); last = j
            keep = np.array(keep, int)
            if len(keep) == 0: continue
            cc = pd.DataFrame({k_: v_[keep] for k_, v_ in X.items()}); cc["sym"] = sym; cc["t"] = t[keep]; cc["dir"] = d; cc["launch"] = lab[keep].astype(int); cc["si"] = keep; cc["kind"] = "cand"; rows.append(cc)
            # random baseline bars (not candidates), same ISO week as a launch, 5 per launch
            rb = []
            for j in keep[lab[keep]]:
                pool = np.flatnonzero(valid_t & ~cand & (wk == wk[j]))
                if len(pool): rb.append(rng.choice(pool, min(NCTRL, len(pool)), replace=False))
            if rb:
                rb = np.concatenate(rb); rr = pd.DataFrame({k_: v_[rb] for k_, v_ in X.items()}); rr["sym"] = sym; rr["t"] = t[rb]; rr["dir"] = d; rr["launch"] = -1; rr["si"] = rb; rr["kind"] = "random"; rows.append(rr)
            ser = dict(vr1=X["vr1"], rng_a15=X["bar_rng_a15"], ret_a15=X["bar_ret_a15"], pmo_diff=X["pmo35_1h_diff"], pos24=X["pos24"], atr_ratio=X["atr_ratio"], vr12=X["vr12"])
            for lbl, idxs in (("launch", keep[lab[keep]]), ("fail", keep[~lab[keep]]), ("random", rb if len(rb) else np.array([], int))):
                if len(idxs) == 0: continue
                pf = {"label": lbl, "dir": d, "t": t[idxs]}
                for nm_, arr in ser.items():
                    for off in OFFS: jj = idxs + off; okk = (jj >= 0) & (jj < n); pf[f"{nm_}@{off}"] = np.where(okk, arr[np.clip(jj, 0, n - 1)], np.nan)
                prof.append(pd.DataFrame(pf))
    E = pd.concat(rows, ignore_index=True); E["split"] = np.where(E.t < M.T_DEV_END, "dev", "val"); PR = pd.concat(prof, ignore_index=True); PR["split"] = np.where(PR.t < M.T_DEV_END, "dev", "val")
    E.to_csv(f"{outdir}/discovery_candidates_and_random.csv.gz", index=False); C = E[E.kind == "cand"]; R = E[E.kind == "random"]
    featcols = [c_ for c_ in E.columns if c_ not in ("sym", "t", "dir", "launch", "si", "kind", "split")]
    out = []
    for d in (1, -1):
        for sp in ("dev", "val"):
            e = C[(C.dir == d) & (C.split == sp)]; ln, fl_ = e[e.launch == 1], e[e.launch == 0]; rr = R[(R.dir == d) & (R.split == sp)]
            for fc in featcols: out.append(dict(dir=d, split=sp, feature=fc, n_launch=int(ln[fc].notna().sum()), n_fail=int(fl_[fc].notna().sum()), auc_vs_fail=auc(ln[fc].values, fl_[fc].values), auc_vs_random=auc(ln[fc].values, rr[fc].values), med_launch=float(ln[fc].median()), med_fail=float(fl_[fc].median()), med_random=float(rr[fc].median())))
    A = pd.DataFrame(out); A.to_csv(f"{outdir}/discovery_auc.csv", index=False)
    out = []
    for d in (1, -1):
        for sp in ("dev", "val"):
            e = PR[(PR.dir == d) & (PR.split == sp)]; ln, fl_, rn = e[e.label == "launch"], e[e.label == "fail"], e[e.label == "random"]
            for nm_ in series_names:
                for off in OFFS: out.append(dict(dir=d, split=sp, series=nm_, offset=off, auc_vs_fail=auc(ln[f"{nm_}@{off}"].values, fl_[f"{nm_}@{off}"].values), auc_vs_random=auc(ln[f"{nm_}@{off}"].values, rn[f"{nm_}@{off}"].values), med_launch=float(ln[f"{nm_}@{off}"].median()), med_fail=float(fl_[f"{nm_}@{off}"].median()), med_random=float(rn[f"{nm_}@{off}"].median())))
    pd.DataFrame(out).to_csv(f"{outdir}/discovery_offset_profile.csv", index=False)
    from sklearn.tree import DecisionTreeClassifier, export_text
    post(E, outdir, len(data))

def post(E, outdir, nsym):
    C = E[E.kind == "cand"]; featcols = [c_ for c_ in E.columns if c_ not in ("sym", "t", "dir", "launch", "si", "kind", "split")]
    from sklearn.tree import DecisionTreeClassifier, export_text
    clean = lambda df: df[featcols].replace([np.inf, -np.inf], np.nan).fillna(-999).values
    rules = []; txt = []
    for d in (1, -1):
        dv = C[(C.dir == d) & (C.split == "dev")]; vl = C[(C.dir == d) & (C.split == "val")]
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=0).fit(clean(dv), dv.launch.values)
        txt.append(f"dir={d}\n" + export_text(tree, feature_names=featcols)); ld, lv = tree.apply(clean(dv)), tree.apply(clean(vl))
        for leaf in np.unique(ld): md, mv = ld == leaf, lv == leaf; rules.append(dict(dir=d, leaf=int(leaf), n_dev=int(md.sum()), rate_dev=float(dv.launch.values[md].mean()), n_val=int(mv.sum()), rate_val=float(vl.launch.values[mv].mean()) if mv.sum() else np.nan, base_dev=float(dv.launch.mean()), base_val=float(vl.launch.mean())))
    pd.DataFrame(rules).to_csv(f"{outdir}/discovery_tree_leaves.csv", index=False); open(f"{outdir}/discovery_tree_rules.txt", "w").write("\n".join(txt))
    mw = []
    for d in (1, -1):
        O = C[(C.dir == d) & (C.launch == 1)][["t", "sym"]].copy(); O["bin"] = (O.t // 900).astype(int); cnt = O.groupby("bin").size(); need = max(3, int(0.10 * nsym))
        O["wide"] = [sum(cnt.get(b + j, 0) for j in range(-8, 9)) >= need for b in O.bin]; mw.append(dict(dir=d, launches=len(O), share_market_wide=float(O.wide.mean()), threshold_symbols=need))
    pd.DataFrame(mw).to_csv(f"{outdir}/discovery_market_wide.csv", index=False)
    meta = dict(symbols=nsym, candidates={f"{d}_{sp}": dict(n=int(((C.dir == d) & (C.split == sp)).sum()), launch_rate=float(C[(C.dir == d) & (C.split == sp)].launch.mean()), launches=int(C[(C.dir == d) & (C.split == sp)].launch.sum())) for d in (1, -1) for sp in ("dev", "val")}, definition=dict(bounce_atr=2, target_atr=UPA, invalid_atr=1, window_bars=W, low_lookback_bars=32)); json.dump(meta, open(f"{outdir}/discovery_meta.json", "w"), indent=1); print(json.dumps(meta, indent=1))

def plant(outdir, nsym=30, seed=3):
    """SYNTHETIC test data: random walk + planted precursor (12 quiet low-range bars, volume x3 in the last 4 bars, then a +8% drift over 20 bars). The pipeline must rank vol/compression features at the top."""
    os.makedirs(outdir, exist_ok=True); t0 = M.S_START - M.WARM; n = (M.CUT2 - t0) // 900; tk = {}
    for i in range(nsym):
        nm = "BTC_USDT" if i == 0 else f"S{i}_USDT"; rng = np.random.default_rng(seed * 100 + i); vol = 0.0015 * np.exp(np.cumsum(rng.normal(0, 0.02, n)) * 0.1); r = rng.standard_t(4, n) * vol; v = rng.lognormal(0, 0.5, n)
        for p in rng.integers(2000, n - 400, 60):
            r[p - 12:p] *= 0.3; v[p - 4:p] *= 3.0; r[p:p + 20] += 0.004 * np.ones(20)
        c = 100 * np.exp(np.cumsum(r)); o = np.r_[c[0], c[:-1]]; h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.0007, n))); l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.0007, n)))
        ts = np.arange(M.S_START - 86400, M.CUT2, 8 * 3600.0); np.savez_compressed(f"{outdir}/{nm}.npz", k=np.c_[t0 + np.arange(n) * 900.0, o, h, l, c, v], f=np.c_[ts, rng.normal(0.0001, 0.0003, len(ts))]); tk[nm] = 0.0004
    json.dump(dict(log={}, taker=tk), open(f"{outdir}/fetch_log.json", "w"))

def selftest():
    rng = np.random.default_rng(5); n = 5000; t, o, h, l, c, v = M.synth(1, n); F = base_feats(t, o, h, l, c, v); P = dict(btc96=np.zeros(n), btc16=np.zeros(n), breadth16=np.full(n, 0.5)); fts = np.arange(t[0] - 86400, t[-1] + 86400, 8 * 3600.0); fr = rng.normal(0.0001, 0.0003, len(fts)); bad = 0
    X = feats(F, 1, fts, fr, P, PMOS)
    for cut in (1500, 2777, 3333, 4444):
        F2 = base_feats(*(x[: cut + 1] for x in (t, o, h, l, c, v))); X2 = feats(F2, 1, fts, fr, {k_: v_[: cut + 1] for k_, v_ in P.items()}, PMOS)
        for k_ in X:
            a, b = X[k_][: cut + 1], X2[k_]; m = np.isfinite(a) & np.isfinite(b); bad += int((np.abs(a[m] - b[m]) > 1e-8 * (1 + np.abs(a[m]))).sum() + (np.isfinite(a) != np.isfinite(b)).sum())
    # hand-built wave label: flat then +7A within 96 bars -> UP wave from the flat bar; a -2A dip first -> no wave
    m_ = 400; o2 = np.full(m_, 100.0); h2 = o2 + 0.05; l2 = o2 - 0.05; a1 = np.ones(m_); h2[60] = 109.0; lab, mfe, mae, _ = waves(o2, h2, l2, a1); assert lab[10] and not lab[200], "wave label"
    l3 = l2.copy(); l3[30] = 97.0; lab3, _, _, _ = waves(o2, h2, l3, a1); assert not lab3[10] and lab3[31], "dip-first label"
    print(json.dumps(dict(feature_lookahead_mismatches=bad, wave_label_cases="ok"))); assert bad == 0

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run": run(sys.argv[2], sys.argv[3])
    elif cmd == "post":
        E = pd.read_csv(sys.argv[2]); E["split"] = np.where(E.t < M.T_DEV_END, "dev", "val"); post(E, sys.argv[3], int(sys.argv[4]))
    elif cmd == "plant": plant(sys.argv[2])
    elif cmd == "selftest": selftest()
