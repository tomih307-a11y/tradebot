"""Bollinger-compression -> PMO multi-timeframe direction discovery (rules: PREREG_BB_PMO_DIRECTION.md, frozen before any run). DESCRIPTIVE: no trades, no costs.
Usage: bb_pmo.py run DATA_DIR OUT_DIR [discover|new] | selftest"""
import json, os, sys, glob
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as sw
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "research_pmo_touch_v2"))
import momentum_comparison as M, momentum_discovery as D, momentum_origin as O, pmo_lib as PL
A_CUT = 0.651; QUIET = 16; WIN = 96; CL = 0.5; HS = [3, 4, 8, 16, 96]; TFS = {"15m": 0.25, "1h": 1.0, "4h": 4.0, "1d": 24.0}; SMALL = ("15m", "1h", "4h")
NONE, UP, DOWN, TURN_UP, TURN_DOWN = 0, 1, 2, 3, 4
U = lambda *a: int(pd.Timestamp(*a, tz="UTC").timestamp())
NEW_START = U(2026, 9, 23); FETCH_END = U(2026, 12, 1); T_END = U(2026, 11, 29)
def since(ev): idx = np.where(ev, np.arange(len(ev)), -1); idx = np.maximum.accumulate(idx); return np.where(idx >= 0, np.arange(len(ev)) - idx, np.nan)

def tf_states(t, c, tfh):
    """per-15m-bar PMO state of one timeframe, using only timeframe candles CLOSED at or before the close of the 15m bar"""
    n = len(t)
    if tfh == 0.25: cl = c.astype(float); kmap = np.arange(n)
    else:
        step = int(3600 * tfh); g = pd.DataFrame(dict(hr=(t // step) * step, c=c)).groupby("hr"); cnt = g.c.size(); clS = g.c.last(); clS = clS[cnt == int(4 * tfh)]; cl = clS.values; kmap = np.searchsorted(clS.index.values.astype(float) + step, t + 900, side="right") - 1
    m = len(cl); out = {k: np.full(n, -1, np.int8) for k in ("dir", "rel", "above0", "gapup", "approach", "accel")}
    if m < 120: return out
    p, sg = PL.pmo(cl, 35, 20, 10); sd = pd.Series(p).rolling(250, min_periods=30 if tfh == 24 else 100).std().values; sh3 = lambda x: np.r_[np.full(3, np.nan), x[:-3]]
    gap = (p - sg) / sd; s = (p - sh3(p)) / sd; sp = sh3(s); valid = np.isfinite(s) & np.isfinite(sp) & np.isfinite(gap) & (np.arange(m) >= 70)
    up = s >= CL; dn = s <= -CL; dcode = np.where(up & (sp < 0), TURN_UP, np.where(dn & (sp > 0), TURN_DOWN, np.where(up, UP, np.where(dn, DOWN, NONE))))
    sgn = np.sign(gap); cross = np.r_[False, sgn[1:] * sgn[:-1] < 0]; sc = np.nan_to_num(since(cross), nan=9999); ag = np.abs(gap); shrink = ag < sh3(ag)
    rcode = np.where(shrink & (sc > 3), 1, np.where((sc <= 8) & ~shrink, 2, 0))        # 1 converge no cross, 2 diverge after cross
    raw = dict(dir=dcode, rel=rcode, above0=(p > 0).astype(int), gapup=(gap > 0).astype(int), approach=(np.abs(p) < np.abs(sh3(p))).astype(int), accel=((s - sp) > 0).astype(int))
    ok = (kmap >= 0); kk = np.where(ok, kmap, 0); vv = valid[kk] & ok
    for k, v in raw.items(): out[k] = np.where(vv, v[kk], -1).astype(np.int8)
    return out

def first_after(ev_idx, o, w=WIN):
    p = np.searchsorted(ev_idx, o, "right"); return int(ev_idx[p]) if p < len(ev_idx) and ev_idx[p] <= o + w else -1
def trans(b): return b & ~np.r_[False, b[:-1]]
def cooldown(idx, gap=QUIET):
    out = []; last = -10 ** 9
    for i in idx:
        if i - last >= gap: out.append(i); last = i
    return np.array(out, int)

def symbol_events(sym, k, ranges, rng, E_FRAC=4):
    t, o_, h, l, c, v = (k[:, i] for i in range(6)); n = len(t); F = D.base_feats(t, o_, h, l, c, v); A = F["a1"]; bb = F["bbw_ratio"]; ti = t.astype(np.int64)
    S = {tf: tf_states(t, c, hrs) for tf, hrs in TFS.items()}
    cond = np.where(np.isfinite(bb), bb < A_CUT, False); prev_ok = pd.Series(bb).shift(1).rolling(QUIET, min_periods=QUIET).min().values >= A_CUT; onset = cond & prev_ok
    nocomp = (pd.Series(cond.astype(float)).rolling(WIN + 1, min_periods=WIN + 1).max().values == 0) & np.isfinite(bb)
    gf = np.zeros(n, bool); gf[: n - WIN] = (t[WIN:] - t[: n - WIN]) == WIN * 900
    def inrange(i):
        for a, b, nm in ranges:
            if a <= ti[i] < b: return nm
        return None
    ev = {}
    for tf in SMALL + ("1d",):
        d_ = S[tf]["dir"]; ev[(tf, 1)] = np.flatnonzero(trans(d_ == TURN_UP)); ev[(tf, -1)] = np.flatnonzero(trans(d_ == TURN_DOWN))
    anyv = {d: np.unique(np.concatenate([ev[(tf, d)] for tf in SMALL])) for d in (1, -1)}
    d4, d1 = S["4h"]["dir"], S["1h"]["dir"]; d15 = S["15m"]["dir"]
    al = {1: trans(np.isin(d4, (UP, TURN_UP)) & np.isin(d1, (UP, TURN_UP))), -1: trans(np.isin(d4, (DOWN, TURN_DOWN)) & np.isin(d1, (DOWN, TURN_DOWN)))}
    al = {d: np.flatnonzero(x) for d, x in al.items()}
    rows = []; wk = pd.to_datetime(t, unit="s").strftime("%G-%V").values
    def snap(i, pre):
        r = {}
        for tf in TFS:
            for k_ in ("dir", "rel", "above0", "gapup", "approach", "accel"): r[f"{pre}{tf}_{k_}"] = int(S[tf][k_][i])
        return r
    def outc(i, d):
        if not (np.isfinite(A[i]) and A[i] > 0 and i + WIN < n and gf[i]): return None
        a = A[i]; hs = h[i + 1: i + WIN + 1]; ls = l[i + 1: i + WIN + 1]; cm = np.maximum.accumulate(hs); cn = np.minimum.accumulate(ls); c0 = c[i]; r = {}
        for hh in HS:
            r[f"ret{hh}"] = d * (c[i + hh] - c0) / a; up_, dn_ = (cm[hh - 1] - c0) / a, (c0 - cn[hh - 1]) / a; r[f"mfe{hh}"] = up_ if d == 1 else dn_; r[f"mae{hh}"] = dn_ if d == 1 else up_
        fav = (hs >= c0 + a) if d == 1 else (ls <= c0 - a); adv = (ls <= c0 - a) if d == 1 else (hs >= c0 + a); big = (hs >= c0 + 3 * a) if d == 1 else (ls <= c0 - 3 * a)
        f1 = int(np.argmax(fav)) + 1 if fav.any() else np.nan; a1_ = int(np.argmax(adv)) + 1 if adv.any() else np.nan; fb = int(np.argmax(big)) + 1 if big.any() else 10 ** 6
        r.update(t_fav1=f1, t_adv1=a1_, big=int(fb < (a1_ if np.isfinite(a1_) else 10 ** 6))); return r
    def add(kind, d, i, o, extra, st_o=None):
        nm = inrange(i)
        if nm is None or not gf[i]: return
        oc = outc(i, d)
        if oc is None: return
        r = dict(sym=sym, kind=kind, dir=d, t_o=int(ti[o]), t_i=int(ti[i]), delay=i - o, wk=wk[i], split=nm); r.update(oc); r.update(extra); r.update(snap(i, "i_")); r.update(snap(o, "o_")); rows.append(r)
    for o in np.flatnonzero(onset):
        if inrange(o) is None and not any(a <= ti[o] < b for a, b, _ in ranges): continue
        fl = {}
        for (tf, d), idx in ev.items(): j = first_after(idx, o); fl[f"first_{tf}_{'u' if d == 1 else 'd'}"] = (j - o) if j >= 0 else np.nan
        allnone = all(S[tf]["dir"][o] == NONE for tf in SMALL)
        for d in (1, -1):
            add("O", d, o, o, dict(allnone=int(allnone), **fl))
            j = first_after(anyv[d], o)
            if j >= 0:
                firsts = [tf for tf in SMALL if first_after(ev[(tf, d)], o) == j]; nagree = sum(int(S[tf]["dir"][j] in ((UP, TURN_UP) if d == 1 else (DOWN, TURN_DOWN))) for tf in SMALL); nconf = sum(int(S[tf]["dir"][j] in ((DOWN, TURN_DOWN) if d == 1 else (UP, TURN_UP))) for tf in SMALL)
                add("B", d, j, o, dict(first_tf="+".join(firsts[::-1]), n_agree=nagree, n_conf=nconf, **fl))
            j = first_after(al[d], o)
            if j >= 0: add("D", d, j, o, dict(first_tf="align2", **fl))
        # control anchors (no compression in the previous 96 bars), same count as onsets
    elig = np.flatnonzero(nocomp & gf & np.array([inrange(i) is not None for i in range(n)]))
    if len(elig):
        for o in rng.choice(elig, min(int(onset.sum()), len(elig)), replace=False):
            fl = {}
            for (tf, d), idx in ev.items(): j = first_after(idx, o); fl[f"first_{tf}_{'u' if d == 1 else 'd'}"] = (j - o) if j >= 0 else np.nan
            add("C", 1, o, o, fl)
    for d in (1, -1):
        for kind, idxs in (("E", anyv[d]), ("ED", al[d])):
            idxs = idxs[nocomp[idxs] & gf[idxs]]; idxs = cooldown(idxs); idxs = idxs[rng.random(len(idxs)) < 1.0 / E_FRAC]
            for j in idxs:
                if inrange(j) is None: continue
                nagree = sum(int(S[tf]["dir"][j] in ((UP, TURN_UP) if d == 1 else (DOWN, TURN_DOWN))) for tf in SMALL); add(kind, d, j, j, dict(n_agree=nagree))
    # weekly baseline of raw up-returns over all valid bars
    base = []
    ok = np.array([inrange(i) is not None for i in range(n)]) & np.isfinite(A) & (A > 0)
    for hh in HS:
        r = np.full(n, np.nan); good = np.zeros(n, bool); good[: n - hh] = (t[hh:] - t[: n - hh]) == hh * 900; r[: n - hh] = (c[hh:] - c[: n - hh]) / A[: n - hh]; m_ = ok & good & np.isfinite(r)
        g = pd.DataFrame(dict(wk=wk[m_], r=r[m_])).groupby("wk").r.agg(["sum", "count"]).reset_index(); g["h"] = hh; base.append(g)
    return rows, pd.concat(base)

def boot_stat(groups, B, seed, stat):
    """groups: list of (values, weeks). week-cluster bootstrap of stat(list of per-group (sum,n) arrays over resampled weeks)."""
    wks = np.unique(np.concatenate([g[1] for g in groups])); wi = {w: i for i, w in enumerate(wks)}; T = []
    for v, w in groups:
        s = np.zeros(len(wks)); nn = np.zeros(len(wks)); ix = np.array([wi[x] for x in w], int); np.add.at(s, ix, v); np.add.at(nn, ix, 1); T.append((s, nn))
    pt = stat([(s.sum(), nn.sum()) for s, nn in T]); rng = np.random.default_rng(seed); res = []
    for _ in range(B):
        r = rng.integers(0, len(wks), len(wks)); res.append(stat([(s[r].sum(), nn[r].sum()) for s, nn in T]))
    res = np.array(res, float); res = res[np.isfinite(res)]; p = min(1.0, 2 * min((np.sum(res <= 0) + 1) / (len(res) + 1), (np.sum(res >= 0) + 1) / (len(res) + 1))) if len(res) else np.nan
    return pt, (np.percentile(res, 2.5) if len(res) else np.nan), (np.percentile(res, 97.5) if len(res) else np.nan), p
mean1 = lambda g: g[0][0] / g[0][1] if g[0][1] else np.nan
meand = lambda g: (g[0][0] / g[0][1] if g[0][1] else np.nan) - (g[1][0] / g[1][1] if g[1][1] else np.nan)

def add_excess(E, base):
    b = base.groupby(["wk", "h"])[["sum", "count"]].sum(); b = (b["sum"] / b["count"]).to_dict()
    for hh in HS: E[f"exc{hh}"] = E[f"ret{hh}"] - E["dir"] * np.array([b.get((w, hh), np.nan) for w in E.wk])
    return E

def primary(E, splits, B=2000):
    rows = []
    for sp in splits:
        e = E[E.split == sp]
        for d in (1, -1):
            g = lambda kind: e[(e.kind == kind) & (e["dir"] == d)].dropna(subset=["exc8"])
            Bk, Dk, Ek, EDk = g("B"), g("D"), g("E"), g("ED")
            for nm, a, b in (("P1", Bk, None), ("P2", Dk, None), ("P3", Bk, Ek), ("P4", Dk, EDk)):
                gr = [(a.exc8.values, a.wk.values)] + ([(b.exc8.values, b.wk.values)] if b is not None else [])
                if len(a) == 0 or (b is not None and len(b) == 0): rows.append(dict(split=sp, test=nm, dir=d, n1=len(a), n2=0 if b is None else len(b), est=np.nan, lo=np.nan, hi=np.nan, p=np.nan, weeks=0)); continue
                est, lo, hi, p = boot_stat(gr, B, 17, mean1 if b is None else meand)
                rows.append(dict(split=sp, test=nm, dir=d, n1=len(a), n2=0 if b is None else len(b), est=est, lo=lo, hi=hi, p=p, weeks=int(a.wk.nunique())))
    R = pd.DataFrame(rows); R["holm"] = np.nan
    for sp in splits:
        m = (R.split == sp) & R.p.notna(); R.loc[m, "holm"] = O.holm(list(R.loc[m, "p"]))
    R["gate"] = (R.n1 >= 150) & (R.weeks >= 8); return R

def descr(E, outdir, Bsec=300):
    os.makedirs(outdir, exist_ok=True); w = lambda df, nm: df.to_csv(f"{outdir}/{nm}.csv", index=False)
    cnt = E.groupby(["split", "kind", "dir"]).agg(n=("sym", "size"), weeks=("wk", "nunique"), syms=("sym", "nunique")).reset_index(); w(cnt, "bp_counts")
    rows = []
    for (sp, kind, d), g in E.groupby(["split", "kind", "dir"]):
        if kind == "C": continue
        for hh in HS:
            x = g.dropna(subset=[f"exc{hh}"]); 
            if len(x) < 30: continue
            est, lo, hi, p = boot_stat([(x[f"exc{hh}"].values, x.wk.values)], Bsec, 5, mean1)
            rows.append(dict(split=sp, kind=kind, dir=d, h=hh, n=len(x), mean_ret=x[f"ret{hh}"].mean(), hit=(x[f"ret{hh}"] > 0).mean(), mean_exc=est, lo=lo, hi=hi, mfe=x[f"mfe{hh}"].mean(), mae=x[f"mae{hh}"].mean()))
    w(pd.DataFrame(rows), "bp_outcomes")
    tt = []
    for (sp, kind, d), g in E[E.kind.isin(["O", "B", "D", "E", "ED"])].groupby(["split", "kind", "dir"]): tt.append(dict(split=sp, kind=kind, dir=d, n=len(g), big_rate=g.big.mean(), med_t_fav1=g.t_fav1.median(), share_fav1=g.t_fav1.notna().mean(), med_t_adv1=g.t_adv1.median(), share_adv1=g.t_adv1.notna().mean(), med_delay_onset_to_event=g.delay.median(), q25=g.delay.quantile(.25), q75=g.delay.quantile(.75)))
    w(pd.DataFrame(tt), "bp_timing")
    q1 = []
    for sp, g in E.groupby("split"):
        on = g[(g.kind == "O") & (g["dir"] == 1)]; ct = g[g.kind == "C"]
        for tf in TFS:
            for d, sfx in ((1, "u"), (-1, "d")):
                col = f"first_{tf}_{sfx}"; a = on[col].notna().astype(float).values; b = ct[col].notna().astype(float).values
                if len(a) < 30 or len(b) < 30: continue
                est, lo, hi, p = boot_stat([(a, on.wk.values), (b, ct.wk.values)], Bsec, 6, meand)
                q1.append(dict(split=sp, tf=tf, change=("up" if d == 1 else "down"), n_onset=len(a), n_ctrl=len(b), p_onset=a.mean(), p_ctrl=b.mean(), diff=est, lo=lo, hi=hi, med_delay_onset=on[col].median(), med_delay_ctrl=ct[col].median()))
    w(pd.DataFrame(q1), "bp_q1_precede")
    ft = E[E.kind == "B"].groupby(["split", "dir", "first_tf"]).agg(n=("sym", "size"), med_delay=("delay", "median"), hit8=("ret8", lambda s: (s > 0).mean()), exc8=("exc8", "mean"), exc16=("exc16", "mean"), big=("big", "mean"), med_t_fav1=("t_fav1", "median")).reset_index(); w(ft, "bp_first_tf")
    ag = E[E.kind.isin(["B", "E"])].groupby(["split", "kind", "dir", "n_agree"]).agg(n=("sym", "size"), hit8=("ret8", lambda s: (s > 0).mean()), exc8=("exc8", "mean"), exc16=("exc16", "mean"), big=("big", "mean")).reset_index(); w(ag, "bp_agreement")
    st = []
    O_ = E[E.kind == "O"]
    for tf in TFS:
        for col in ("dir", "rel"):
            for (sp, d, s_), g in O_.groupby(["split", "dir", f"o_{tf}_{col}"]):
                if len(g) < 40 or s_ < 0: continue
                st.append(dict(split=sp, tf=tf, feature=col, state=int(s_), dir=d, n=len(g), exc16=g.exc16.mean(), exc96=g.exc96.mean(), big_rate=g.big.mean()))
    w(pd.DataFrame(st), "bp_onset_state")

def build(data, ranges, seed=11):
    rng = np.random.default_rng(seed); rows = []; base = []
    for sym, (k, f) in data.items():
        r, b = symbol_events(sym, k, ranges, rng); rows += r; base.append(b)
    E = pd.DataFrame(rows); E = add_excess(E, pd.concat(base)); on = np.sort(E[(E.kind == "O") & (E["dir"] == 1)].t_o.values)
    lo_ = np.searchsorted(on, E.t_o.values - 7200, "left"); hi_ = np.searchsorted(on, E.t_o.values + 7200, "right"); E["wide"] = (hi_ - lo_ - 1) >= 16; return E

def run(datadir, outdir, mode="discover"):
    os.makedirs(outdir, exist_ok=True)
    if mode == "new":
        M.S_START = NEW_START; M.CUT1 = NEW_START; M.T_DEV_END = NEW_START; M.CUT2 = FETCH_END; M.T_HI = T_END; M.WARM = 20 * 86400; ranges = [(NEW_START, T_END - 86400, "new")]; splits = ["new"]
        data = {}
        for p in sorted(glob.glob(f"{datadir}/*.npz")):
            r = M.load(p)
            if r is not None and ((r[0][:, 0] >= M.S_START) & (r[0][:, 0] < M.CUT2)).sum() >= 30 * 96: data[os.path.basename(p)[:-4]] = r
    else:
        ranges = [(M.S_START, M.T_DEV_END - 86400, "dev"), (M.CUT1, M.T_HI - 86400, "val")]; splits = ["dev", "val"]; data = O.load_all(datadir)
    E = build(data, ranges); E.to_csv(f"{outdir}/bp_events.csv.gz", index=False); descr(E, outdir); R = primary(E, splits); R.to_csv(f"{outdir}/bp_primary.csv", index=False)
    wd = []
    for (sp, kind, d, wide), g in E[E.kind.isin(["B", "D"])].groupby(["split", "kind", "dir", "wide"]): wd.append(dict(split=sp, kind=kind, dir=d, wide=bool(wide), n=len(g), exc8=g.exc8.mean(), hit8=(g.ret8 > 0).mean()))
    pd.DataFrame(wd).to_csv(f"{outdir}/bp_wide.csv", index=False); json.dump(dict(symbols=len(data), events=int(len(E)), mode=mode), open(f"{outdir}/bp_meta.json", "w")); print(R.round(3).to_string())

def synth(n=14000, seed=1, nsym=8):
    rng = np.random.default_rng(seed); out = {}
    for s in range(nsym):
        t = 1_700_000_000 + np.arange(n) * 900; vol = 0.002 * np.exp(np.cumsum(rng.normal(0, 0.05, n)) * 0.3 - 0.0); r = rng.normal(0, 1, n) * vol * (1 + 0.8 * np.sin(np.arange(n) / 500))
        c = 100 * np.exp(np.cumsum(r)); o = np.r_[c[0], c[:-1]]; hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.0005, n))); lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.0005, n))); out[f"S{s}"] = (np.c_[t, o, hi, lo, c, np.ones(n)], np.zeros((0, 2)))
    return out
def selftest():
    data = synth(); k = data["S0"][0]; t, c = k[:, 0], k[:, 4]; cut = 9000
    for tf, hrs in TFS.items():                                           # look-ahead: states at bars <= cut must not change when the future is removed
        cut = 13500 if hrs == 24 else 9000; full = tf_states(t, c, hrs); part = tf_states(t[:cut], c[:cut], hrs)
        for key in full: assert np.array_equal(full[key][:cut - 8], part[key][:cut - 8]), (tf, key)
        assert (part["dir"][:cut - 8] >= 0).sum() > 100, tf
    assert (tf_states(t, c, 1.0)["dir"] >= 0).sum() > 5000
    ranges = [(int(t[3000]), int(t[-1]) - 50 * 86400, "x")]; E = build(data, ranges); assert {"O", "B", "C", "E"} <= set(E.kind), set(E.kind)
    assert (E[E.kind == "B"].delay > 0).all() and (E[E.kind == "B"].t_i > E[E.kind == "B"].t_o).all()
    e = E[(E.kind == "B") & (E.split == "x")]; assert len(e) > 10
    est, lo, hi, p = boot_stat([(e.exc8.dropna().values, e.wk[e.exc8.notna()].values)], 400, 2, mean1); assert lo < 0.3 and hi > -0.3, (est, lo, hi)   # random walk: no directional information
    pl = pd.DataFrame(dict(v=np.r_[np.full(200, 0.3), np.full(200, 0.0)] + np.random.default_rng(1).normal(0, 0.2, 400), w=np.r_[np.repeat(np.arange(20), 10), np.repeat(np.arange(20), 10)]))
    est, lo, hi, p = boot_stat([(pl.v[:200].values, pl.w[:200].values.astype(str)), (pl.v[200:].values, pl.w[200:].values.astype(str))], 400, 3, meand); assert lo > 0.2 and p < 0.01, (est, lo, p)
    R = primary(E.assign(split="x"), ["x"], 200); assert len(R) == 8
    print("bb_pmo selftest ok", len(E))
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "run": run(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "discover")
    elif c == "selftest": selftest()
