"""Early direction after Bollinger compression: Moving Averages + DMI/ADX (rules: PREREG_EARLY_DIRECTION.md, frozen before any run). DESCRIPTIVE: no trades, no costs.
Usage: early_dir.py run DATA_DIR OUT_DIR | selftest.  The sealed window 2026-09-23..11-29 is never read here."""
import json, os, sys, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "research_pmo_touch_v2"))
import momentum_comparison as M, momentum_discovery as D, momentum_origin as O, down_validation as DV, bb_pmo as BP
A_CUT = 0.651; QUIET = 16; WIN = 96; TFS = {"15m": 0.25, "1h": 1.0, "4h": 4.0}; OFFS = [0, -16, -32]
DIRF = ["ma_order", "ma_slope10", "ma_turn", "ma_pos", "di_diff", "di_diff_chg", "di_age"]; NONDIR = ["adx", "adx_slope", "ma_spread", "ma_spread_chg"]; ALLF = DIRF + NONDIR
PRICE = ["ret16", "ret32", "ret96"]; MAF = ["ma_order", "ma_slope10", "ma_turn", "ma_pos"]; DIF = ["di_diff", "di_diff_chg", "di_age"]
sgn = np.sign

def tf_ind(t, o, h, l, c, tfh):
    n = len(t); keys = ALLF
    if tfh == 0.25: H, L, C = h.astype(float), l.astype(float), c.astype(float); kmap = np.arange(n)
    else:
        step = int(3600 * tfh); g = pd.DataFrame(dict(hr=(t // step) * step, h=h, l=l, c=c)).groupby("hr"); a = g.agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("c", "size")); a = a[a.n == int(4 * tfh)]
        H, L, C = a.h.values, a.l.values, a.c.values; kmap = np.searchsorted(a.index.values.astype(float) + step, t + 900, side="right") - 1
    m = len(C); out = {k: np.full(n, np.nan) for k in keys}
    if m < 120: return out
    sma = lambda k: pd.Series(C).rolling(k, min_periods=k).mean().values; m5, m10, m30, m60 = sma(5), sma(10), sma(30), sma(60); atr = M.atr_of(H, L, C, 14)
    sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]
    up = np.r_[0, np.diff(H)]; dn = -np.r_[0, np.diff(L)]; pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pdi = 100 * M.wilder(pdm, 14) / atr; mdi = 100 * M.wilder(mdm, 14) / atr; dx = 100 * np.abs(pdi - mdi) / (pdi + mdi); adx = M.wilder(np.nan_to_num(dx), 14); dd = pdi - mdi
    flip = np.r_[True, sgn(dd[1:]) != sgn(dd[:-1])]; age = np.nan_to_num(since_t(flip), nan=0)
    s10 = (m10 - sh(m10, 3)) / atr; s60 = (m60 - sh(m60, 3)) / atr; spr = (np.maximum.reduce([m5, m10, m30, m60]) - np.minimum.reduce([m5, m10, m30, m60])) / atr
    feat = dict(ma_order=sgn(m5 - m10) + sgn(m10 - m30) + sgn(m30 - m60), ma_slope10=s10, ma_turn=sgn(s10) - sgn(s60), ma_pos=(C > m5).astype(float) + (C > m10) + (C > m30) + (C > m60) - 2,
                di_diff=dd, di_diff_chg=dd - sh(dd, 3), di_age=sgn(dd) * np.log1p(age), adx=adx, adx_slope=adx - sh(adx, 3), ma_spread=spr, ma_spread_chg=spr - sh(spr, 8))
    valid = np.isfinite(m60) & np.isfinite(s60) & np.isfinite(dd) & np.isfinite(adx) & (np.arange(m) >= 100); ok = kmap >= 0; kk = np.where(ok, kmap, 0)
    for k_ in keys: out[k_] = np.where(ok & valid[kk], feat[k_][kk], np.nan)
    return out
def since_t(ev): idx = np.where(ev, np.arange(len(ev)), -1); idx = np.maximum.accumulate(idx); return np.where(idx >= 0, np.arange(len(ev)) - idx, np.nan)

def symbol_rows(sym, k, ranges, rng):
    t, o_, h, l, c, v = (k[:, i] for i in range(6)); n = len(t); F = D.base_feats(t, o_, h, l, c, v); A = F["a1"]; bb = F["bbw_ratio"]; ti = t.astype(np.int64)
    I = {tf: tf_ind(t, o_, h, l, c, hrs) for tf, hrs in TFS.items()}
    ht, ho, hh, hl, hc, hv = M.make_1h(t, o_, h, l, c, v); sm = pd.Series(hc).rolling(20, min_periods=20).mean().values; sd = pd.Series(hc).rolling(20, min_periods=20).std(ddof=0).values; kk = np.searchsorted(ht + 3600, t + 900, side="right") - 1
    pctb = np.where(kk >= 0, ((hc - (sm - 2 * sd)) / (4 * sd))[np.where(kk >= 0, kk, 0)], np.nan)
    cond = np.where(np.isfinite(bb), bb < A_CUT, False); onset = cond & (pd.Series(bb).shift(1).rolling(QUIET, min_periods=QUIET).min().values >= A_CUT)
    nocomp = (pd.Series(cond.astype(float)).rolling(WIN + 1, min_periods=WIN + 1).max().values == 0) & np.isfinite(bb)
    gf = np.zeros(n, bool); gf[: n - WIN] = (t[WIN:] - t[: n - WIN]) == WIN * 900; wk = pd.to_datetime(t, unit="s").strftime("%G-%V").values
    def spl(i):
        for a, b, nm in ranges:
            if a <= ti[i] < b: return nm
        return None
    def row(kind, o):
        nm = spl(o)
        if nm is None or not gf[o] or not (np.isfinite(A[o]) and A[o] > 0) or o < 96 or not np.isfinite(pctb[o]): return None
        a = A[o]; c0 = c[o]; hs = h[o + 1: o + WIN + 1]; ls = l[o + 1: o + WIN + 1]; INF = 10 ** 6
        u8 = int(np.argmax(hs >= c0 + 8 * a)) if (hs >= c0 + 8 * a).any() else INF; d1 = int(np.argmax(ls <= c0 - a)) if (ls <= c0 - a).any() else INF
        d8 = int(np.argmax(ls <= c0 - 8 * a)) if (ls <= c0 - 8 * a).any() else INF; u1 = int(np.argmax(hs >= c0 + a)) if (hs >= c0 + a).any() else INF
        r = dict(sym=sym, kind=kind, t_o=int(ti[o]), wk=wk[o], split=nm, UP_L=int(u8 < d1), DN_L=int(d8 < u1), A=a, ret16=(c[o + 16] - c0) / a, ret96=(c[o + 96] - c0) / a, mfe96=(hs.max() - c0) / a, mae96=(c0 - ls.min()) / a, t_up1=u1 + 1 if u1 < INF else np.nan, t_dn1=d1 + 1 if d1 < INF else np.nan, pctB=pctb[o])
        for kx in (16, 32, 96): r[f"ret{kx}b"] = (c0 - c[o - kx]) / a
        for tf in TFS:
            for f_ in ALLF:
                for off in OFFS: r[f"{tf}_{f_}@{off}"] = I[tf][f_][o + off]
        return r
    rows = []; last = -10 ** 9
    for o in np.flatnonzero(onset):
        if o - last <= WIN: continue
        r = row("O", o)
        if r is not None: rows.append(r); last = o
    n_on = len(rows); elig = np.flatnonzero(nocomp & gf)
    if n_on and len(elig):
        last = -10 ** 9
        for o in np.sort(rng.choice(elig, min(n_on * 2, len(elig)), replace=False)):
            if o - last <= WIN: continue
            r = row("C", o)
            if r is not None: rows.append(r); last = o
            if sum(1 for x in rows if x["kind"] == "C") >= n_on: break
    return rows

def build(data, ranges, seed=11):
    rng = np.random.default_rng(seed); rows = []
    for sym, (k, f) in data.items(): rows += symbol_rows(sym, k, ranges, rng)
    E = pd.DataFrame(rows); E["half"] = E.sym.map(lambda s: sum(map(ord, s)) % 2); return E

def auc_week(x, y, wk, B, seed):
    m = np.isfinite(x); return O.boot_auc(x[m], y[m], wk[m], B, seed)
def score_logit(X, y, Xv_list):
    from sklearn.linear_model import LogisticRegression
    mu = X.mean(0); sd = X.std(0) + 1e-9; m = LogisticRegression(C=1.0, max_iter=500).fit((X - mu) / sd, y); return [m.decision_function((Z - mu) / sd) for Z in Xv_list]
def fit_scores(E, tf, d):
    """composite C per timeframe/direction: logistic on Dev only (ma_order, di_diff) -> frozen -> applied to every split"""
    y = f"{'UP' if d == 1 else 'DN'}_L"; cols = [f"{tf}_ma_order@0", f"{tf}_di_diff@0"]; O_ = E[E.kind == "O"]; dev = O_[(O_.split == "dev")].dropna(subset=cols); sc = np.full(len(E), np.nan)
    if dev[y].sum() < 30: return sc
    from sklearn.linear_model import LogisticRegression
    X = dev[cols].values; mu = X.mean(0); sd = X.std(0) + 1e-9; m = LogisticRegression(C=1.0, max_iter=500).fit((X - mu) / sd, dev[y].values); ok = E[cols].notna().all(axis=1).values
    sc[ok] = m.decision_function((E.loc[ok, cols].values - mu) / sd); return sc

def analyse(E, outdir, splits=("dev", "val"), Bp=2000, Bs=300):
    os.makedirs(outdir, exist_ok=True); w = lambda df, nm: df.to_csv(f"{outdir}/el_{nm}.csv", index=False); On = E[E.kind == "O"].copy()
    for tf in TFS:
        for d in (1, -1): E[f"{tf}_C_{'L' if d == 1 else 'S'}@0"] = fit_scores(E, tf, d)
    On = E[E.kind == "O"].copy(); Co = E[E.kind == "C"]
    cnt = E.groupby(["split", "kind"]).agg(n=("sym", "size"), weeks=("wk", "nunique"), syms=("sym", "nunique"), up_l=("UP_L", "sum"), dn_l=("DN_L", "sum")).reset_index(); w(cnt, "counts")
    br = []
    for sp in splits:
        a = On[On.split == sp]; b = Co[Co.split == sp]
        for nm in ("UP_L", "DN_L"):
            bw = DV.boot_rule(np.r_[a[nm].values, b[nm].values].astype(int), np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)], np.r_[a.wk.values, b.wk.values], 300, 3)
            br.append(dict(split=sp, label=nm, n_onset=len(a), rate_onset=a[nm].mean(), n_ctrl=len(b), rate_ctrl=b[nm].mean(), diff=bw["diff"], lo=bw["diff_lo"], hi=bw["diff_hi"]))
        br.append(dict(split=sp, label="NONE", n_onset=len(a), rate_onset=1 - ((a.UP_L + a.DN_L) > 0).mean(), n_ctrl=len(b), rate_ctrl=1 - ((b.UP_L + b.DN_L) > 0).mean()))
    w(pd.DataFrame(br), "baserates")
    # primary 18 tests
    prim = []
    for tf in TFS:
        for nm, col, sign in (("A_ma_order", f"{tf}_ma_order@0", None), ("B_di_diff", f"{tf}_di_diff@0", None), ("C_combo", None, None)):
            for d in (1, -1):
                y = "UP_L" if d == 1 else "DN_L"; colx = col if col else f"{tf}_C_{'L' if d == 1 else 'S'}@0"
                for sp in splits:
                    e = On[On.split == sp]; x = e[colx].values * d; a, lo, hi, p = auc_week(x, e[y].values, e.wk.values, Bp, 9)
                    prim.append(dict(split=sp, tf=tf, group=nm, dir="LONG" if d == 1 else "SHORT", auc=a, lo=lo, hi=hi, p=p, n=int(np.isfinite(x).sum()), launches=int(e.loc[np.isfinite(x), y].sum()), weeks=int(e.wk.nunique())))
    P = pd.DataFrame(prim); P["holm"] = np.nan
    for sp in splits: m = P.split == sp; P.loc[m, "holm"] = O.holm(list(P.loc[m, "p"]))
    w(P, "primary")
    key = ["tf", "group", "dir"]; dv = P[P.split == "dev"].set_index(key); vl = P[P.split == "val"].set_index(key); V = dv.join(vl, lsuffix="_dev", rsuffix="_val")
    V["dev_ok"] = (V.holm_dev < .05) & (V.auc_dev > .5); V["val_ok"] = (V.holm_val < .05) & (V.lo_val > .5) & ((V.auc_val - .5) >= .04) & (V.auc_val > .5)
    V["replicated"] = V.dev_ok & V.val_ok; V.reset_index().to_csv(f"{outdir}/el_replication.csv", index=False)
    # exploratory: all features, offsets, LONG/SHORT/DIR
    ex = []
    for tf in TFS:
        for f_ in ALLF:
            for off in OFFS:
                col = f"{tf}_{f_}@{off}"
                for sp in splits:
                    e = On[On.split == sp]; x = e[col].values
                    if f_ in DIRF:
                        for nm, y, sg_ in (("LONG", "UP_L", 1), ("SHORT", "DN_L", -1)):
                            a, lo, hi, p = auc_week(x * sg_, e[y].values, e.wk.values, Bs, 4); ex.append(dict(split=sp, tf=tf, feat=f_, off=off, test=nm, auc=a, lo=lo, hi=hi, n=int(np.isfinite(x).sum())))
                        la = e[(e.UP_L == 1) | (e.DN_L == 1)]; a, lo, hi, p = auc_week(la[col].values, la.UP_L.values, la.wk.values, Bs, 4); ex.append(dict(split=sp, tf=tf, feat=f_, off=off, test="DIR(UP_L vs DN_L)", auc=a, lo=lo, hi=hi, n=len(la)))
                    else:
                        yy = ((e.UP_L + e.DN_L) > 0).astype(int).values; a, lo, hi, p = auc_week(x, yy, e.wk.values, Bs, 4); ex.append(dict(split=sp, tf=tf, feat=f_, off=off, test="ANY_LAUNCH", auc=a, lo=lo, hi=hi, n=int(np.isfinite(x).sum())))
    w(pd.DataFrame(ex), "explore_auc")
    # calls: fixed deadbands, coverage, precision, recall, accuracy, move after call
    calls = []
    for tf in TFS:
        for sp in splits:
            e = On[On.split == sp]; mo = e[f"{tf}_ma_order@0"]; di = e[f"{tf}_di_diff@0"]
            rules = {"A_MA": (mo >= 2, mo <= -2), "B_DMI": (di >= 5, di <= -5), "C_both": ((mo >= 2) & (di >= 5), (mo <= -2) & (di <= -5))}
            for rn, (Ls, Ss) in rules.items():
                Ls = Ls.values & e[f"{tf}_ma_order@0"].notna().values; Ss = Ss.values & e[f"{tf}_ma_order@0"].notna().values; wk = e.wk.values
                for d, sig, y in (("LONG", Ls, e.UP_L.values), ("SHORT", Ss, e.DN_L.values)):
                    bw = DV.boot_rule(y, sig, wk, Bs, 6); dr = 1 if d == "LONG" else -1
                    mv = e[sig]; calls.append(dict(split=sp, tf=tf, rule=rn, dir=d, n_events=len(e), n_calls=int(sig.sum()), base=bw["base"], precision=bw["prec"], p_lo=bw["prec_lo"], p_hi=bw["prec_hi"], rate_nocall=bw["rate_nosig"], diff=bw["diff"], diff_lo=bw["diff_lo"], diff_hi=bw["diff_hi"], lift=bw["lift"], recall=bw["recall"], auc_binary=bw["auc"], auc_lo=bw["auc_lo"], auc_hi=bw["auc_hi"], mean_ret96=(dr * mv.ret96).mean() if len(mv) else np.nan, mean_mfe96=(mv.mfe96 if dr == 1 else mv.mae96).mean() if len(mv) else np.nan, mean_mae96=(mv.mae96 if dr == 1 else mv.mfe96).mean() if len(mv) else np.nan))
                nodir = float((~(Ls | Ss)).mean()); la = (e.UP_L.values == 1) | (e.DN_L.values == 1); called = (Ls | Ss) & la; acc = ((Ls & (e.UP_L.values == 1)) | (Ss & (e.DN_L.values == 1)))[called].mean() if called.sum() else np.nan
                calls.append(dict(split=sp, tf=tf, rule=rn, dir="BOTH", n_events=len(e), n_calls=int((Ls | Ss).sum()), no_direction_share=nodir, launches_called=int(called.sum()), direction_accuracy_among_launches=acc))
    w(pd.DataFrame(calls), "calls")
    # state share: how often the favourable state is present before launches vs other events (timing across timeframes)
    ss = []
    for tf in TFS:
        for off in OFFS:
            for sp in splits:
                e = On[On.split == sp]
                for rn, col, th in (("ma_order>=2/<=-2", f"{tf}_ma_order@{off}", 2), ("di_diff>=5/<=-5", f"{tf}_di_diff@{off}", 5)):
                    for d, y in ((1, "UP_L"), (-1, "DN_L")):
                        x = e[col] * d; ok = x.notna(); st = x >= th; ss.append(dict(split=sp, tf=tf, off=off, rule=rn, dir="LONG" if d == 1 else "SHORT", share_state_launch=st[ok & (e[y] == 1)].mean(), share_state_other=st[ok & (e[y] == 0)].mean(), n_launch=int((ok & (e[y] == 1)).sum())))
    w(pd.DataFrame(ss), "state_share")
    # stability for primary tests: time thirds and symbol halves
    stb = []
    for _, r in V.reset_index().iterrows():
        for sp in splits:
            e = On[On.split == sp].copy(); colx = f"{r.tf}_ma_order@0" if r.group == "A_ma_order" else (f"{r.tf}_di_diff@0" if r.group == "B_di_diff" else f"{r.tf}_C_{'L' if r['dir'] == 'LONG' else 'S'}@0"); d = 1 if r["dir"] == "LONG" else -1; y = "UP_L" if d == 1 else "DN_L"
            wks = sorted(e.wk.unique()); e["third"] = pd.cut(e.wk.map({w_: i for i, w_ in enumerate(wks)}), 3, labels=False)
            for nm, g in list(e.groupby("third")) + list(e.groupby("half")):
                x = g[colx].values * d; mm = np.isfinite(x)
                stb.append(dict(split=sp, tf=r.tf, group=r.group, dir=r["dir"], part=("third" if nm in (0, 1, 2) and g.third.nunique() == 1 and (g.half.nunique() > 1) else "half") + str(nm), auc=O.auc_fast(x[mm], g[y].values[mm]) if g[y].values[mm].sum() > 5 else np.nan, n=int(mm.sum())))
    w(pd.DataFrame(stb), "stability")
    # incremental information over price + Bollinger %B (Dev-fitted, Val-evaluated)
    inc = []; B0 = PRICE_COLS = [f"{p}b" for p in PRICE] + ["pctB"]
    for tf in TFS:
        groups = {"MA": [f"{tf}_{f}@0" for f in MAF], "DMI": [f"{tf}_{f}@0" for f in DIF], "MA+DMI": [f"{tf}_{f}@0" for f in MAF + DIF]}
        for d, y in ((1, "UP_L"), (-1, "DN_L")):
            for gn, gc in groups.items():
                cols1 = B0 + gc; need = cols1; dev = On[(On.split == "dev")].dropna(subset=need); val = On[(On.split == "val")].dropna(subset=need)
                if dev[y].sum() < 30 or val[y].sum() < 20: continue
                p0d, p0v = score_logit(dev[B0].values, dev[y].values, [dev[B0].values, val[B0].values]); p1d, p1v = score_logit(dev[cols1].values, dev[y].values, [dev[cols1].values, val[cols1].values])
                yv = val[y].values; wv = val.wk.values; idx = {w_: np.flatnonzero(wv == w_) for w_ in np.unique(wv)}; ks = list(idx); rng = np.random.default_rng(8); dl = []
                for _ in range(500):
                    ii = np.concatenate([idx[ks[j]] for j in rng.integers(0, len(ks), len(ks))]); 
                    if yv[ii].sum() > 0 and yv[ii].sum() < len(ii): dl.append(O.auc_fast(p1v[ii], yv[ii]) - O.auc_fast(p0v[ii], yv[ii]))
                inc.append(dict(tf=tf, dir="LONG" if d == 1 else "SHORT", group=gn, n_val=len(val), launches_val=int(yv.sum()), auc_base_val=O.auc_fast(p0v, yv), auc_full_val=O.auc_fast(p1v, yv), delta_val=O.auc_fast(p1v, yv) - O.auc_fast(p0v, yv), d_lo=np.percentile(dl, 2.5), d_hi=np.percentile(dl, 97.5), auc_base_dev=O.auc_fast(p0d, dev[y].values), auc_full_dev=O.auc_fast(p1d, dev[y].values)))
    w(pd.DataFrame(inc), "incremental")
    meta = dict(replicated=V[V.replicated].reset_index()[["tf", "group", "dir"]].to_dict("records"), n_primary=len(V)); json.dump(meta, open(f"{outdir}/el_meta.json", "w"), indent=1); print(json.dumps(meta, indent=1)); print(V.reset_index()[["tf", "group", "dir", "auc_dev", "holm_dev", "auc_val", "lo_val", "hi_val", "holm_val", "replicated"]].round(3).to_string(index=False))

def run(datadir, outdir):
    os.makedirs(outdir, exist_ok=True); data = O.load_all(datadir); ranges = [(M.S_START, M.T_DEV_END - 86400, "dev"), (M.CUT1, M.T_HI - 86400, "val")]; assert M.CUT2 <= BP.NEW_START + 4 * 86400 + 4 * 86400 and ranges[-1][1] <= BP.NEW_START
    E = build(data, ranges); E.to_csv(f"{outdir}/el_events.csv.gz", index=False); analyse(E, outdir)

def selftest():
    d = BP.synth(); k = d["S0"][0]; t, c = k[:, 0], k[:, 4]
    for tf, hrs in TFS.items():                                            # look-ahead: indicator values at bars <= cut unchanged when the future is removed
        full = tf_ind(t, k[:, 1], k[:, 2], k[:, 3], c, hrs); part = tf_ind(t[:9000], k[:9000, 1], k[:9000, 2], k[:9000, 3], c[:9000], hrs)
        for f_ in ALLF: assert np.allclose(full[f_][:9000 - 8], part[f_][:9000 - 8], equal_nan=True), (tf, f_)
        assert np.isfinite(part["di_diff"][:9000 - 8]).sum() > 100
    # hand check ma_order on a monotone rising series
    tt = 1_700_000_000 + np.arange(2000) * 900.0; cc = 100 + np.arange(2000) * 0.1; r = tf_ind(tt, cc, cc + 0.05, cc - 0.05, cc, 0.25); assert r["ma_order"][-1] == 3 and r["di_diff"][-1] > 5 and r["ma_pos"][-1] == 2
    cd = cc[::-1].copy(); r = tf_ind(tt, cd, cd + 0.05, cd - 0.05, cd, 0.25); assert r["ma_order"][-1] == -3 and r["di_diff"][-1] < -5
    E = build({f"S{i}": (d[f"S{i}"][0], d[f"S{i}"][1]) for i in range(8)}, [(int(t[3000]), int(t[-1]) - 40 * 86400, "dev"), (int(t[-1]) - 30 * 86400, int(t[-1]) - 3 * 86400, "val")]); assert {"O", "C"} <= set(E.kind) and (E.split == "val").sum() > 0, E.groupby(["kind", "split"]).size()
    O_ = E[E.kind == "O"]; a, lo, hi, p = auc_week(O_["15m_ma_order@0"].values, (O_.mfe96 > O_.mfe96.median()).astype(int).values, O_.wk.values, 200, 3); assert lo < 0.62 and hi > 0.38, (a, lo, hi)     # random walk: no direction info
    # exercise the whole analysis path on a label-randomised enlarged frame (no real effect expected)
    rng = np.random.default_rng(2); F = pd.concat([E] * 8, ignore_index=True); F["UP_L"] = (rng.random(len(F)) < 0.15).astype(int); F["DN_L"] = ((rng.random(len(F)) < 0.15) & (F.UP_L == 0)).astype(int)
    F["wk"] = [f"2026-{rng.integers(10, 40):02d}" for _ in range(len(F))]; import tempfile; tmp = tempfile.mkdtemp(); analyse(F, tmp, Bp=60, Bs=30)
    for nm in ("primary", "replication", "calls", "incremental", "stability", "state_share", "explore_auc", "baserates", "counts"): assert os.path.getsize(f"{tmp}/el_{nm}.csv") > 50, nm
    print("early_dir selftest ok", len(E))
if __name__ == "__main__":
    if sys.argv[1] == "run": run(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "selftest": selftest()
