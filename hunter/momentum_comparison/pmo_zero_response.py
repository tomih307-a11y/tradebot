"""PMO zero-cross price response (rules: PREREG_PMO_ZERO_CROSS_RESPONSE.md, frozen before any run). DESCRIPTIVE: no strategy, no entries/exits, no profitability claim.
Usage: pmo_zero_response.py run DATA_DIR OUT_DIR | selftest.  Dev and Val only; the sealed window 2026-09-23..11-29 is never read here."""
import json, os, sys
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as SW
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "research_pmo_touch_v2"))
import momentum_comparison as M, momentum_origin as O, bb_pmo as BP, pmo_lib as PL

CFG = {"L4": dict(len1=4, len2=20, sig=10, scale=10.0), "L12": dict(len1=12, len2=20, sig=10, scale=10.0), "L35": dict(len1=35, len2=20, sig=10, scale=10.0)}
assert len({tuple((k, v) for k, v in c.items() if k != "len1") for c in CFG.values()}) == 1 and len({c["len1"] for c in CFG.values()}) == 3   # settings differ in len1 only
HZ = [1, 2, 4, 8, 16, 32]; K = max(HZ); FWD = 96; MASK = 100; COOL = 16; NB = 5; EXC = 32; FEE = 0.08; BARS = 900
UPG = {(-1, -1): "UA", (-1, 1): "UB", (1, 1): "UC", (1, -1): "UD"}      # key (state4H, state1H)
DNG = {(1, 1): "DA", (1, -1): "DB", (-1, -1): "DC", (-1, 1): "DD"}
GRP = ["UA", "UB", "UC", "UD", "DA", "DB", "DC", "DD"]; EARLY = ["UA", "UB", "DA", "DB"]; LABELS = GRP + ["ALL8", "EARLY4"]; VIEWS = ["all", "cd", "dropped"]
DAYB = 96.0

# ---------------------------------------------------------------- indicator states (closed candles only)
def pmo15(c, cfg):
    p = PL.pmo(c, cfg["len1"], cfg["len2"], cfg["sig"], cfg["scale"], "tv")[0].copy(); p[:MASK] = np.nan; return p
def htf_state(t, c, tfh, cfg):
    """+1/-1 (PMO>0 / <=0) of the last CLOSED tfh-hour candle, mapped onto the 15m grid; NaN where unknown (first MASK candles)."""
    n = len(t); ti = t.astype(np.int64); step = int(3600 * tfh); g = pd.DataFrame(dict(hr=(ti // step) * step, c=c)).groupby("hr"); a = g.agg(c=("c", "last"), n=("c", "size")); a = a[a.n == int(4 * tfh)]
    if len(a) < MASK + 5: return np.full(n, np.nan)
    p = PL.pmo(a.c.values, cfg["len1"], cfg["len2"], cfg["sig"], cfg["scale"], "tv")[0].copy(); p[:MASK] = np.nan
    st = np.where(np.isfinite(p), np.where(p > 0, 1.0, -1.0), np.nan); km = np.searchsorted(a.index.values + step, ti + BARS, side="right") - 1
    return np.where(km >= 0, st[np.where(km >= 0, km, 0)], np.nan)
def crosses(p):
    prev = np.r_[np.nan, p[:-1]]; return (prev <= 0) & (p > 0), (prev >= 0) & (p < 0)          # NaN comparisons are False

# ---------------------------------------------------------------- forward / backward measures for every bar (both directions)
def fwd_arrays(t, h, l, c, A):
    n = len(c); pad = lambda x: np.r_[x, np.full(K, np.nan)]
    Hw = SW(pad(h), K)[1:n + 1]; Lw = SW(pad(l), K)[1:n + 1]; Cw = SW(pad(c), K)[1:n + 1]; Hmx = np.fmax.accumulate(Hw, axis=1); Lmn = np.fmin.accumulate(Lw, axis=1)
    Hb = SW(np.r_[np.full(31, np.nan), h], 32); Lb = SW(np.r_[np.full(31, np.nan), l], 32)
    gb32 = np.zeros(n, bool); gb32[32:] = (t[32:] - t[:-32]) == 32 * BARS; c16 = np.r_[np.full(16, np.nan), c[:-16]]; c32 = np.r_[np.full(32, np.nan), c[:-32]]
    out = {}
    for d in (1, -1):
        if d == 1: favT = Hw >= (c + A)[:, None]; advT = Lw <= (c - A)[:, None]; fe = Hmx - c[:, None]; ae = c[:, None] - Lmn
        else: favT = Lw <= (c - A)[:, None]; advT = Hw >= (c + A)[:, None]; fe = c[:, None] - Lmn; ae = Hmx - c[:, None]
        fe = np.maximum(fe, 0); ae = np.maximum(ae, 0)
        ft = np.where(favT.any(1), favT.argmax(1) + 1, 999); at = np.where(advT.any(1), advT.argmax(1) + 1, 999); r = dict(ft=ft, at=at)
        for hz in HZ:
            ret = d * (Cw[:, hz - 1] - c); r[f"r{hz}"] = ret / A; r[f"p{hz}"] = ret / c * 100; r[f"mfe{hz}"] = fe[:, hz - 1] / A; r[f"mae{hz}"] = ae[:, hz - 1] / A
            r[f"mfep{hz}"] = fe[:, hz - 1] / c * 100; r[f"maep{hz}"] = ae[:, hz - 1] / c * 100
            fT = ft <= hz; aT = at <= hz; both = fT & aT; cat = np.zeros(n, np.int8); cat[fT & ~aT] = 1; cat[~fT & aT] = 2; cat[both & (ft < at)] = 3; cat[both & (ft > at)] = 4; cat[both & (ft == at)] = 5; r[f"cat{hz}"] = cat
        r["pre16"] = d * (c - c16) / A; r["pre32"] = np.where(gb32, d * (c - c32) / A, np.nan)
        if d == 1: ext = (c - Lb.min(1)) / A; since = Lb[:, ::-1].argmin(1)
        else: ext = (Hb.max(1) - c) / A; since = Hb[:, ::-1].argmax(1)
        r["dist32"] = np.where(gb32, ext, np.nan); r["bars32"] = np.where(gb32, since.astype(float), np.nan); out[d] = r
    return out

def cooldown(idx, cool=COOL):
    acc = np.zeros(len(idx), bool); last = -10 ** 9
    for j, i in enumerate(idx):
        if i - last > cool: acc[j] = True; last = i
    return acc
def match_base(idx, logv, key, elig, nb=NB):
    """for each signal bar: the nb eligible bars with the same key (contract-week-split) nearest in log(ATR/close); -1 where fewer than nb are eligible"""
    pools = {}; ei = np.flatnonzero(elig)
    if len(ei):
        o = np.argsort(key[ei], kind="stable"); eis = ei[o]; ks = key[eis]; ub, st = np.unique(ks, return_index=True); en = np.r_[st[1:], len(eis)]
        for u, a, b in zip(ub, st, en): pools[u] = eis[a:b]
    sel = np.full((len(idx), nb), -1, np.int64)
    for j, i in enumerate(idx):
        pl = pools.get(key[i])
        if pl is None or len(pl) < nb: continue
        dv = np.abs(logv[pl] - logv[i]); sel[j] = pl[np.argpartition(dv, nb - 1)[:nb]] if len(pl) > nb else pl
    return sel

# ---------------------------------------------------------------- per-symbol processing
def prep(k, ranges):
    t = k[:, 0].astype(np.int64); h, l, c = k[:, 2], k[:, 3], k[:, 4]; n = len(t); A = M.atr_of(h, l, c, 14); split = np.zeros(n, np.int8)
    for code, (a, b, nm) in enumerate(ranges, start=1): split[(t >= a) & (t < b)] = code
    gb16 = np.zeros(n, bool); gb16[16:] = (t[16:] - t[:-16]) == 16 * BARS; gf = np.zeros(n, bool); gf[: n - FWD] = (t[FWD:] - t[: n - FWD]) == FWD * BARS
    wk = pd.to_datetime(t, unit="s").strftime("%G-%V").values; wkc = pd.factorize(wk)[0]
    return dict(t=t, h=h, l=l, c=c, n=n, A=A, split=split, gb16=gb16, gf=gf, wk=wk, wkc=wkc, logv=np.where(A > 0, np.log(np.where(A > 0, A, 1) / c), np.nan), fw=fwd_arrays(t, h, l, c, A))

def symbol_setting(sym, P, cfg, names):
    n = P["n"]; t, c, A, split = P["t"], P["c"], P["A"], P["split"]; p15 = pmo15(c, cfg); upx, dnx = crosses(p15); s1 = htf_state(t, c, 1.0, cfg); s4 = htf_state(t, c, 4.0, cfg)
    ok_atr = np.isfinite(A) & (A > 0); st_ok = np.isfinite(s1) & np.isfinite(s4); valid = (split > 0) & P["gb16"] & P["gf"] & ok_atr & st_ok & np.isfinite(p15); key = P["wkc"] * 4 + split
    cnt = [];
    for sp, nm in enumerate(names, start=1):
        m = split == sp; raw_u = int((upx & m).sum()); raw_d = int((dnx & m).sum()); x = (upx | dnx) & m
        cnt.append(dict(sym=sym, split=nm, raw_up=raw_u, raw_dn=raw_d, no_state=int((x & ~st_ok).sum()), gap_back=int((x & st_ok & ~P["gb16"]).sum()), gap_fwd=int((x & st_ok & P["gb16"] & ~P["gf"]).sum()), valid_up=int((upx & valid & m).sum()), valid_dn=int((dnx & valid & m).sum()), contract_days=float((np.isfinite(p15) & m).sum() / DAYB)))
    allsig = (upx | dnx) & valid; near = np.convolve(allsig.astype(np.int8), np.ones(2 * EXC + 1, np.int8), "same") > 0; elig = valid & ~near
    rawall = np.flatnonzero(upx | dnx); rawup = np.flatnonzero(upx); rawdn = np.flatnonzero(dnx); pad = lambda x: np.r_[x, np.full(FWD, np.nan)]
    S1w = SW(pad(s1), FWD)[1:n + 1]; S4w = SW(pad(s4), FWD)[1:n + 1]; rows = []; covrows = []
    for d, msk, own, opp in ((1, upx, rawup, rawdn), (-1, dnx, rawdn, rawup)):
        idx = np.flatnonzero(msk & valid)
        if len(idx):
            fw = P["fw"][d]; g = np.array([(UPG if d == 1 else DNG)[(int(a), int(b))] for a, b in zip(s4[idx], s1[idx])]); acc = cooldown(idx)
            pos = np.searchsorted(opp, idx, "right"); cancel = (pos < len(opp)) & (opp[np.minimum(pos, max(len(opp) - 1, 0))] <= idx + 16) if len(opp) else np.zeros(len(idx), bool)
            pa = np.searchsorted(rawall, idx, "left") - 1; iso = (pa < 0) | (idx - rawall[np.maximum(pa, 0)] > 16)
            row = dict(sym=sym, wk=P["wk"][idx], split=np.array(names)[split[idx] - 1], t=t[idx], dirn=d, grp=g, acc=acc, cancel=cancel, iso=iso, A=A[idx])
            pre1 = s1[idx] == d; pre4 = s4[idx] == d; m1 = S1w[idx] == d; m4 = S4w[idx] == d
            j1 = np.where(m1.any(1), m1.argmax(1) + 1, np.nan); j4 = np.where(m4.any(1), m4.argmax(1) + 1, np.nan)
            row.update(pre1=pre1, pre4=pre4, T1=np.where(pre1, 0.0, j1), T4=np.where(pre4, 0.0, j4))
            for nm_, arr in fw.items(): row[nm_] = arr[idx]
            sel = match_base(idx, P["logv"], key, elig); okb = (sel >= 0).all(1); sl = np.where(sel >= 0, sel, 0)
            for hz in HZ:
                for nm_ in ("r", "p", "mfe", "mae", "mfep", "maep"): row[f"b_{nm_}{hz}"] = np.where(okb, fw[f"{nm_}{hz}"][sl].mean(1), np.nan)
                cb = fw[f"cat{hz}"][sl]; rb = fw[f"r{hz}"][sl]
                for q in range(6): row[f"b_c{q}_{hz}"] = np.where(okb, (cb == q).mean(1), np.nan)
                row[f"b_up{hz}"] = np.where(okb, (rb > 0).mean(1), np.nan); row[f"b_dn{hz}"] = np.where(okb, (rb < 0).mean(1), np.nan); row[f"b_zero{hz}"] = np.where(okb, (rb == 0).mean(1), np.nan)
                row[f"b_ffn{hz}"] = np.where(okb, ((cb == 1) | (cb == 3)).mean(1), np.nan); row[f"b_ffd{hz}"] = np.where(okb, (cb != 0).mean(1), np.nan)
            for nm_ in ("pre16", "pre32", "dist32", "bars32"): row[f"b_{nm_}"] = np.where(okb, fw[nm_][sl].mean(1), np.nan)
            row["base_ok"] = okb; rows.append(pd.DataFrame(row))
        # coverage (any bar with a first +1 ATR favourable touch inside 32 bars preceded by a same-direction signal in the last 16 bars incl. itself)
        fw = P["fw"][d]; ev_bar = ((fw["cat32"] == 1) | (fw["cat32"] == 3)) & valid
        for setn, gl in (("ALL", None), ("EARLY", EARLY)):
            sg = np.zeros(n, bool)
            if len(idx): gg = np.array([(UPG if d == 1 else DNG)[(int(a), int(b))] for a, b in zip(s4[idx], s1[idx])]); sg[idx[np.isin(gg, gl)] if gl else idx] = True
            cov = np.convolve(sg.astype(np.int8), np.ones(16, np.int8))[:n] > 0; vb = valid
            df = pd.DataFrame(dict(wk=P["wk"][vb], split=np.array(names)[split[vb] - 1], ev=ev_bar[vb].astype(int), evc=(ev_bar & cov)[vb].astype(int), cv=cov[vb].astype(int))).groupby(["wk", "split"]).agg(bars=("ev", "size"), bars_cov=("cv", "sum"), ev=("ev", "sum"), ev_cov=("evc", "sum")).reset_index()
            df["setn"] = setn; df["dirn"] = d; df["sym"] = sym; covrows.append(df)
    return (pd.concat(rows, ignore_index=True) if rows else None), cnt, (pd.concat(covrows, ignore_index=True) if covrows else None)

def build(data, ranges, settings=None):
    names = [r[2] for r in ranges]; settings = settings or list(CFG); S = {s: [] for s in settings}; CN = {s: [] for s in settings}; CV = {s: [] for s in settings}
    for j, (sym, (k, f)) in enumerate(data.items()):
        P = prep(k, ranges)
        for s in settings:
            r, cnt, cov = symbol_setting(sym, P, CFG[s], names)
            if r is not None: S[s].append(r)
            CN[s] += cnt
            if cov is not None: CV[s].append(cov)
        if j % 20 == 0: print("built", j, sym, flush=True)
    out = {}
    for s in settings:
        df = pd.concat(S[s], ignore_index=True) if S[s] else pd.DataFrame()
        for ccol in df.columns:
            if df[ccol].dtype == np.float64: df[ccol] = df[ccol].astype(np.float32)
        out[s] = (df, pd.DataFrame(CN[s]), pd.concat(CV[s], ignore_index=True) if CV[s] else pd.DataFrame())
    return out

# ---------------------------------------------------------------- statistics
_CC = {}
def boot_C(nw, B, seed=7):
    kk = (nw, B, seed)
    if kk not in _CC:
        rng = np.random.default_rng(seed); idx = rng.integers(0, nw, (B, nw)); C = np.zeros((B, nw))
        np.add.at(C, (np.repeat(np.arange(B), nw), idx.ravel()), 1.0); _CC[kk] = C
    return _CC[kk]
def _ci(v): v = v[np.isfinite(v)]; return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 20 else (np.nan, np.nan)
def ratio_ci(C, a, b):
    sb = b.sum(); pt = float(a.sum() / sb) if sb > 0 else np.nan
    with np.errstate(divide="ignore", invalid="ignore"): lo, hi = _ci((C @ a) / (C @ b))
    return pt, lo, hi
def wsum(codes, nw, w): return np.bincount(codes, weights=w, minlength=nw)
def boot_median(x, codes, nw, B, seed=9):
    m = np.isfinite(x); x = x[m]; cs = codes[m]
    if len(x) < 5: return np.nan, np.nan, np.nan
    o = np.argsort(cs, kind="stable"); xs = x[o]; cs = cs[o]; st = np.searchsorted(cs, np.arange(nw), "left"); en = np.searchsorted(cs, np.arange(nw), "right"); rng = np.random.default_rng(seed); ms = []
    for _ in range(B):
        pk = rng.integers(0, nw, nw); ms.append(np.median(np.concatenate([xs[st[j]:en[j]] for j in pk])))
    lo, hi = _ci(np.array(ms)); return float(np.median(x)), lo, hi

def specs(S):
    """(metric, h, x_num, x_den(None=1), b_num, b_den) per row of S"""
    out = []
    g = lambda c: S[c].values.astype(float)
    for hz in HZ:
        for nm in ("r", "p", "mfe", "mae", "mfep", "maep"): out.append((nm, hz, g(f"{nm}{hz}"), None, g(f"b_{nm}{hz}"), None))
        r = g(f"r{hz}"); cat = S[f"cat{hz}"].values; fin = np.isfinite(r)
        for nm, ind in (("up", r > 0), ("dn", r < 0), ("zero", r == 0)): out.append((nm, hz, np.where(fin, ind.astype(float), np.nan), None, g(f"b_{nm}{hz}"), None))
        for q in range(6): out.append((f"cat{q}", hz, (cat == q).astype(float), None, g(f"b_c{q}_{hz}"), None))
        out.append(("ffm", hz, ((cat == 1) | (cat == 3)).astype(float), (cat != 0).astype(float), g(f"b_ffn{hz}"), g(f"b_ffd{hz}")))
        pp = g(f"p{hz}"); out.append(("afm", hz, pp - FEE, None, g(f"b_p{hz}") - FEE, None)); out.append(("afpos", hz, np.where(np.isfinite(pp), (pp > FEE).astype(float), np.nan), None, None, None))
    for nm in ("pre16", "pre32", "dist32", "bars32"): out.append((nm, 0, g(nm), None, g(f"b_{nm}"), None))
    ft = g("ft"); out.append(("touch32", 0, (ft <= 32).astype(float), None, None, None))
    return out

def stat_rows(S, codes, nw, B, Bm, meta):
    rows = []; C = boot_C(nw, B)
    for nm, hz, x, den, bx, bden in specs(S):
        d = np.ones(len(x)) if den is None else den; ok = np.isfinite(x) & np.isfinite(d); xn = np.where(ok, x, 0.0); dn_ = np.where(ok, d, 0.0)
        pt, lo, hi = ratio_ci(C, wsum(codes, nw, xn), wsum(codes, nw, dn_)); row = dict(meta, metric=nm, h=hz, n=int(ok.sum()), stat=pt, lo=lo, hi=hi)
        if bx is not None:
            bd = np.ones(len(x)) if bden is None else bden; m = ok & np.isfinite(bx) & np.isfinite(bd); row["n_m"] = int(m.sum())
            if m.sum() > 0 and len(np.unique(codes[m])) > 1:
                sn = wsum(codes, nw, np.where(m, x, 0)); sd_ = wsum(codes, nw, np.where(m, d, 0)); bn = wsum(codes, nw, np.where(m, bx, 0)); bd_ = wsum(codes, nw, np.where(m, bd, 0))
                ps = sn.sum() / sd_.sum(); pb = bn.sum() / bd_.sum()
                with np.errstate(divide="ignore", invalid="ignore"): dl = (C @ sn) / (C @ sd_) - (C @ bn) / (C @ bd_)
                lo2, hi2 = _ci(dl); row.update(stat_m=float(ps), base_m=float(pb), diff=float(ps - pb), diff_lo=lo2, diff_hi=hi2)
        rows.append(row)
    for nm, x in (("r8", S["r8"].values), ("r16", S["r16"].values), ("r32", S["r32"].values), ("mfe32", S["mfe32"].values), ("mae32", S["mae32"].values), ("pre16", S["pre16"].values), ("pre32", S["pre32"].values), ("dist32", S["dist32"].values), ("bars32", S["bars32"].values)):
        pt, lo, hi = boot_median(x.astype(float), codes, nw, Bm); rows.append(dict(meta, metric="med_" + nm, h=0, n=int(np.isfinite(x).sum()), stat=pt, lo=lo, hi=hi))
    ft = S["ft"].values.astype(float); ft = np.where(ft <= 32, ft, np.nan); pt, lo, hi = boot_median(ft, codes, nw, Bm); rows.append(dict(meta, metric="med_ft_touch", h=0, n=int(np.isfinite(ft).sum()), stat=pt, lo=lo, hi=hi))
    return rows

BINS = [(1, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 96)]
def conf_rows(S, codes, nw, B, Bm, meta):
    C = boot_C(nw, B); rows = []; n = len(S); one = np.ones(n)
    p1 = S.pre1.values.astype(bool); p4 = S.pre4.values.astype(bool); T1 = S["T1"].values.astype(float); T4 = S["T4"].values.astype(float); j1 = np.isfinite(T1) & ~p1; j4 = np.isfinite(T4) & ~p4; v1 = np.isfinite(T1); v4 = np.isfinite(T4)
    def add(nm, num, den, extra=None):
        pt, lo, hi = ratio_ci(C, wsum(codes, nw, num.astype(float)), wsum(codes, nw, den.astype(float))); rows.append(dict(meta, metric=nm, n=int(den.sum()), stat=pt, lo=lo, hi=hi))
    add("pre_aligned_1h", p1, one); add("pre_aligned_4h", p4, one); add("join_1h_within96", j1, ~p1); add("join_4h_within96", j4, ~p4)
    for a, b in BINS:
        add(f"join_1h_bin_{a}_{b}", j1 & (T1 >= a) & (T1 <= b), one); add(f"join_4h_bin_{a}_{b}", j4 & (T4 >= a) & (T4 <= b), one)
    cats = dict(none=~v1 & ~v4, partial=v1 & ~v4, h4_only=~v1 & v4, both=v1 & v4)
    for nm, m in cats.items(): add("conf_" + nm, m, one)
    add("conf_h4_any", v4, one)
    for nm, T, m in (("1h", T1, j1), ("4h", T4, j4)):
        pt, lo, hi = boot_median(np.where(m, T, np.nan), codes, nw, Bm); rows.append(dict(meta, metric=f"median_join_{nm}", n=int(m.sum()), stat=pt, lo=lo, hi=hi))
    return rows, cats, T1, T4
def cross_rows(S, cats, T1, T4, meta):
    rows = []; cat = S.cat32.values; r32 = S.r32.values; ft = S.ft.values.astype(float)
    for nm, m in cats.items():
        if m.sum() == 0: continue
        mv = (cat[m] != 0).sum()
        rows.append(dict(meta, conf=nm, n=int(m.sum()), up32=float((r32[m] > 0).mean()), favfirst32_among_moved=float(((cat[m] == 1) | (cat[m] == 3)).sum() / mv) if mv else np.nan, fav_touch32=float((ft[m] <= 32).mean()), med_ft=float(np.nanmedian(np.where(ft[m] <= 32, ft[m], np.nan))) if (ft[m] <= 32).any() else np.nan, med_T1=float(np.nanmedian(T1[m])) if np.isfinite(T1[m]).any() else np.nan, med_T4=float(np.nanmedian(T4[m])) if np.isfinite(T4[m]).any() else np.nan))
    return rows
def conc_rows(S, meta):
    r = S.r32.values.astype(float); up = (r > 0).astype(float); sym = S.sym.values; vc = pd.Series(sym).value_counts(); top = set(vc.index[:10]); ex = ~np.isin(sym, list(top)); wk = S.wk.values
    g = pd.DataFrame(dict(wk=wk, r=r)).groupby("wk").agg(n=("r", "size"), m=("r", "mean")); gg = g[g.n >= 10]
    return [dict(meta, n=len(S), symbols=int(vc.size), weeks=int(S.wk.nunique()), top10_share=float(vc.iloc[:10].sum() / len(S)), mean_r32=float(np.nanmean(r)), up32=float(np.nanmean(up)), mean_r32_ex_top10=float(np.nanmean(r[ex])) if ex.any() else np.nan, up32_ex_top10=float(np.nanmean(up[ex])) if ex.any() else np.nan, n_ex_top10=int(ex.sum()), weeks_ge10=int(len(gg)), share_weeks_pos_r32=float((gg.m > 0).mean()) if len(gg) else np.nan)]
def noise_rows(S, codes, nw, B, cdays, meta):
    C = boot_C(nw, B); n = len(S); one = np.ones(n); rows = []
    for nm, num in (("cancel16", S.cancel.values), ("isolated16", S.iso.values)):
        pt, lo, hi = ratio_ci(C, wsum(codes, nw, num.astype(float)), wsum(codes, nw, one)); rows.append(dict(meta, metric=nm, n=n, stat=pt, lo=lo, hi=hi))
    nu = int((S.dirn == 1).sum()); nd = int((S.dirn == -1).sum()); rows.append(dict(meta, metric="signals_per_contract_day_up", n=nu, stat=nu / cdays if cdays else np.nan)); rows.append(dict(meta, metric="signals_per_contract_day_down", n=nd, stat=nd / cdays if cdays else np.nan))
    return rows
def cov_table(CV, setting, splits, B):
    rows = []
    for sp in splits:
        for setn in ("ALL", "EARLY"):
            for dn in ("up", "down", "both"):
                df = CV[(CV.split == sp) & (CV.setn == setn)]; df = df if dn == "both" else df[df.dirn == (1 if dn == "up" else -1)]
                g = df.groupby("wk")[["bars", "bars_cov", "ev", "ev_cov"]].sum()
                if len(g) < 2: continue
                C = boot_C(len(g), B); a, b = ratio_ci(C, g.ev_cov.values.astype(float), g.ev.values.astype(float)), ratio_ci(C, g.bars_cov.values.astype(float), g.bars.values.astype(float))
                rows.append(dict(setting=setting, split=sp, set=setn, dir=dn, events=int(g.ev.sum()), coverage=a[0], cov_lo=a[1], cov_hi=a[2], chance=b[0], chance_lo=b[1], chance_hi=b[2], bars=int(g.bars.sum())))
    return rows

def analyse(res, outdir, B=2000, Bm=500, splits=("dev", "val")):
    os.makedirs(outdir, exist_ok=True); ST = []; CF = []; CR = []; CO = []; NO = []; CVT = []; CNT = []
    for s, (S0, CN, CV) in res.items():
        c0 = CN.groupby("split")[["raw_up", "raw_dn", "no_state", "gap_back", "gap_fwd", "valid_up", "valid_dn", "contract_days"]].sum().reset_index(); c0.insert(0, "setting", s); CNT.append(c0); cdd = dict(zip(c0.split, c0.contract_days))
        CVT += cov_table(CV, s, splits, B)
        for sp in splits:
            Ssp = S0[S0.split == sp]
            for view in VIEWS:
                Sv = Ssp if view == "all" else (Ssp[Ssp.acc] if view == "cd" else Ssp[~Ssp.acc])
                for lab in LABELS:
                    Sl = Sv[Sv.grp == lab] if lab in GRP else (Sv if lab == "ALL8" else Sv[Sv.grp.isin(EARLY)])
                    if len(Sl) < 5: continue
                    codes, uni = pd.factorize(Sl.wk.values); nw = len(uni); meta = dict(setting=s, split=sp, view=view, label=lab)
                    ST += stat_rows(Sl, codes, nw, B, Bm, meta); r, cats, T1, T4 = conf_rows(Sl, codes, nw, B, Bm, meta); CF += r; CR += cross_rows(Sl, cats, T1, T4, meta); CO += conc_rows(Sl, meta); NO += noise_rows(Sl, codes, nw, B, cdd.get(sp, np.nan), meta)
            print("analysed", s, sp, flush=True)
    w = lambda rows, nm: pd.DataFrame(rows).to_csv(f"{outdir}/pz_{nm}.csv", index=False)
    w(ST, "stats"); w(CF, "confirm"); w(CR, "cross"); w(CO, "concentration"); w(NO, "noise"); w(CVT, "coverage"); pd.concat(CNT).to_csv(f"{outdir}/pz_counts.csv", index=False)
    bs = pd.DataFrame([dict(setting=s, split=sp, view="all", base_ok_share=float(S0[S0.split == sp].base_ok.mean()) if (S0.split == sp).any() else np.nan, n=int((S0.split == sp).sum())) for s, (S0, _, _) in res.items() for sp in splits]); bs.to_csv(f"{outdir}/pz_baseline_availability.csv", index=False)
    exec_table(pd.DataFrame(ST), pd.DataFrame(NO), pd.DataFrame(CVT), outdir)

def exec_table(ST, NO, CVT, outdir):
    rows = []
    for (s, sp, view, lab), g in ST.groupby(["setting", "split", "view", "label"]):
        if lab not in ("ALL8", "EARLY4"): continue
        q = lambda m, h=0, col="stat": (g[(g.metric == m) & (g.h == h)][col].values[0] if ((g.metric == m) & (g.h == h)).any() else np.nan)
        nn = NO[(NO.setting == s) & (NO.split == sp) & (NO.view == view) & (NO.label == lab)]; nq = lambda m: (nn[nn.metric == m].stat.values[0] if (nn.metric == m).any() else np.nan)
        cv = CVT[(CVT.setting == s) & (CVT.split == sp) & (CVT.set == ("ALL" if lab == "ALL8" else "EARLY")) & (CVT["dir"] == "both")]
        row = dict(setting=s, split=sp, view=view, label=lab, n=q("r", 32, "n"), per_day_up=nq("signals_per_contract_day_up"), per_day_down=nq("signals_per_contract_day_down"), cancel16=nq("cancel16"), isolated16=nq("isolated16"),
                   med_dist32=q("med_dist32"), med_dist32_lo=q("med_dist32", 0, "lo"), med_dist32_hi=q("med_dist32", 0, "hi"), med_bars32=q("med_bars32"), med_pre16=q("med_pre16"), med_pre16_lo=q("med_pre16", 0, "lo"), med_pre16_hi=q("med_pre16", 0, "hi"),
                   coverage=cv.coverage.values[0] if len(cv) and view == "all" else np.nan, coverage_chance=cv.chance.values[0] if len(cv) and view == "all" else np.nan)
        for hz in (8, 16, 32):
            for col in ("stat", "lo", "hi", "diff", "diff_lo", "diff_hi", "base_m"): row[f"up{hz}_{col}"] = q("up", hz, col)
        for col in ("stat", "lo", "hi", "diff", "diff_lo", "diff_hi", "base_m"): row[f"ffm32_{col}"] = q("ffm", 32, col)
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"{outdir}/pz_exec.csv", index=False)

def run(datadir, outdir):
    os.makedirs(outdir, exist_ok=True); data = O.load_all(datadir); ranges = [(M.S_START, M.T_DEV_END - 86400, "dev"), (M.CUT1, M.T_HI - 86400, "val")]
    assert ranges[-1][1] <= BP.NEW_START and max(float(k[:, 0].max()) for k, f in data.values()) < BP.NEW_START, "sealed window must stay untouched"
    print("symbols", len(data), flush=True); res = build(data, ranges)
    for s, (S0, CN, CV) in res.items(): print(s, "signals", len(S0), flush=True)
    analyse(res, outdir); json.dump(dict(symbols=len(data), settings=CFG, ranges=[[int(a), int(b), nm] for a, b, nm in ranges]), open(f"{outdir}/pz_meta.json", "w"), indent=1)

# ---------------------------------------------------------------- selftest (synthetic data only)
def selftest():
    # 1) forward measures, hand-checked
    n = 200; t = 1_700_000_000 + np.arange(n) * 900; c = np.full(n, 100.0); h = c.copy(); l = c.copy(); A = np.ones(n)
    h[3] = 102; l[4] = 98; h[23] = 102; l[23] = 98; fw = fwd_arrays(t, h, l, c, A)
    L = fw[1]; Sx = fw[-1]
    assert L["ft"][0] == 3 and L["at"][0] == 4 and L["cat2"][0] == 0 and L["cat4"][0] == 3 and L["cat32"][0] == 3, (L["ft"][0], L["at"][0], L["cat4"][0])
    assert Sx["cat4"][0] == 4 and Sx["cat32"][0] == 4                      # short: adverse (high 102) at +3, favourable (low 98) at +4
    assert L["ft"][20] == 3 and L["at"][20] == 3 and L["cat4"][20] == 5 and Sx["cat4"][20] == 5   # same-candle double touch = ambiguous in both directions
    assert abs(L["mfe32"][0] - 2) < 1e-9 and abs(L["mae32"][0] - 2) < 1e-9 and L["cat1"][0] == 0 and L["r32"][0] == 0 and L["mfep32"][0] > 1.99
    h2 = c.copy(); h2[5] = 100.9; fw2 = fwd_arrays(t, h2, c.copy(), c, A); assert fw2[1]["cat32"][0] == 0 and abs(fw2[1]["mfe32"][0] - 0.9) < 1e-9     # below 1 ATR: no meaningful move
    cc = np.r_[np.linspace(100, 110, 100), np.linspace(110, 100, 100)]; fw3 = fwd_arrays(t, cc + .01, cc - .01, cc, np.ones(n)); assert fw3[1]["pre16"][50] > 1 and fw3[-1]["pre16"][50] < -1 and fw3[1]["dist32"][50] > 2 and fw3[1]["bars32"][50] == 31 and fw3[-1]["bars32"][50] == 0
    # 2) cooldown (per direction, sequential) and baseline matcher
    assert list(cooldown(np.array([10, 20, 30, 60]))) == [True, False, True, True] and list(cooldown(np.array([10, 26, 43]))) == [True, False, True]
    rng = np.random.default_rng(3); N = 3000; lv = rng.normal(size=N); key = np.repeat(np.arange(30), 100); idx = np.array([50, 250, 1250]); el = np.ones(N, bool)
    for i in idx: el[max(0, i - EXC): i + EXC + 1] = False
    sel = match_base(idx, lv, key, el); assert (sel >= 0).all() and el[sel].all() and (key[sel] == key[idx][:, None]).all() and (np.abs(sel - idx[:, None]) > EXC).all()
    best = np.argsort(np.abs(lv[np.flatnonzero(el & (key == key[50]))] - lv[50]))[:NB]; assert set(sel[0]) == set(np.flatnonzero(el & (key == key[50]))[best])
    el2 = el.copy(); el2[key == 0] = False; el2[(key == 0) & (np.arange(N) < 3)] = True; assert (match_base(np.array([50]), lv, key, el2)[0] == -1).all()   # fewer than 5 eligible -> unavailable
    # 3) look-ahead: states/crosses at bars <= cut-16 do not change when the future is removed
    d = BP.synth(); k = d["S0"][0]; tt, cl = k[:, 0], k[:, 4]
    for len1 in (4, 12, 35):
        cfg = dict(len1=len1, len2=20, sig=10, scale=10.0); p = pmo15(cl, cfg); a1 = htf_state(tt, cl, 1.0, cfg); a4 = htf_state(tt, cl, 4.0, cfg)
        pp = pmo15(cl[:9000], cfg); b1 = htf_state(tt[:9000], cl[:9000], 1.0, cfg); b4 = htf_state(tt[:9000], cl[:9000], 4.0, cfg); m = 9000 - 16
        assert np.allclose(p[:m], pp[:m], equal_nan=True) and np.allclose(a1[:m], b1[:m], equal_nan=True) and np.allclose(a4[:m], b4[:m], equal_nan=True), len1
        assert np.isfinite(b1[:m]).sum() > 1000 and np.isfinite(b4[:m]).sum() > 1000 and np.isnan(a4[:MASK * 16 - 4]).all() and np.isnan(p[:MASK]).all()
        u, dn = crosses(p); assert (u & dn).sum() == 0 and u.sum() > 10 and dn.sum() > 10 and (p[np.flatnonzero(u)] > 0).all() and (p[np.flatnonzero(dn)] < 0).all() and (p[np.flatnonzero(u) - 1] <= 0).all()
        assert all(len(set(a1[4 * j: 4 * j + 3][np.isfinite(a1[4 * j: 4 * j + 3])])) <= 1 for j in range(3000, 3100) if (tt[4 * j] % 3600) == 0)   # 1H state constant while the candle is still forming
    # 4) full pipeline on synthetic data
    t0 = int(tt[2500]); t1 = int(tt[-1]); ranges = [(t0, t1 - 40 * 86400, "dev"), (t1 - 30 * 86400, t1 - 3 * 86400, "val")]
    res = build({f"S{i}": (d[f"S{i}"][0], d[f"S{i}"][1]) for i in range(8)}, ranges)
    for s, (S0, CN, CV) in res.items():
        assert len(S0) > 200 and set(S0.split) == {"dev", "val"} and set(S0.grp) <= set(GRP) and S0.base_ok.mean() > 0.2, (s, len(S0))
        assert ((S0.dirn == 1) == S0.grp.str.startswith("U")).all() and (S0.t < t1 - 3 * 86400).all()
        assert (S0.T1.dropna() >= 0).all() and (S0.T1.dropna() <= 96).all()
    import tempfile; tmp = tempfile.mkdtemp(); analyse(res, tmp, B=60, Bm=20)
    for nm in ("stats", "confirm", "cross", "concentration", "noise", "coverage", "counts", "baseline_availability", "exec"): assert os.path.getsize(f"{tmp}/pz_{nm}.csv") > 80, nm
    ST = pd.read_csv(f"{tmp}/pz_stats.csv"); assert {"ALL8", "EARLY4", "UA", "DD"} <= set(ST.label) and {"all", "cd", "dropped"} <= set(ST.view)
    x = ST[(ST.setting == "L35") & (ST.split == "dev") & (ST.view == "all") & (ST.label == "ALL8")]; assert abs(x[(x.metric == "cat0") & (x.h == 32)].stat.values[0] + sum(x[(x.metric == f"cat{q}") & (x.h == 32)].stat.values[0] for q in range(1, 6)) - 1) < 1e-6
    print("pmo_zero_response selftest ok", {s: len(v[0]) for s, v in res.items()})

if __name__ == "__main__":
    if sys.argv[1] == "run": run(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "selftest": selftest()
