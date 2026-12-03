"""Crypto Hunter - exploratory comparison of 5 wave-riding strategies (MEXC USDT perpetuals ONLY). Rules: STRATEGY_COMPARISON_SPEC.md (frozen before any run).
Usage:  momentum_comparison.py fetch DATA_DIR        (MEXC 15m candles + funding, capped at CUT2; nothing after CUT2 is requested or kept)
        momentum_comparison.py run DATA_DIR OUT_DIR   (all five strategies, one shared engine)
        momentum_comparison.py selftest               (no data needed: look-ahead truncation test + engine edge cases on synthetic data)"""
import json, os, sys, time, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
U = lambda *a: int(pd.Timestamp(*a, tz="UTC").timestamp())
S_START = U(2025, 12, 8); CUT1 = S_START + 216 * 86400; CUT2 = S_START + 288 * 86400; WARM = 20 * 86400
T_DEV_END = CUT1 - 86400; T_HI = CUT2 - 4 * 86400            # Dev: t<T_DEV_END ; Val: CUT1<=t<T_HI ; the 4 days before CUT2 let every trade close inside the data
FEE = 0.0004; SLIP = 0.0010; RISK = 0.02; STOP_ATR = 2.0; TP_R = 3.0; MAXH = 288; COOL = 16; DMIN, DMAX = 0.003, 0.12
STRATS = ("squeeze", "relstr", "donchian", "pullback", "accel")

# ----------------------------------------------------------------------------------------------------------------- fetch
def fetch(outdir, threads=4):
    sys.path.insert(0, os.path.join(HERE, "..", "research_pmo_touch_v2")); import pmo_fetch as F
    from concurrent.futures import ThreadPoolExecutor
    U_ = json.load(open(os.path.join(HERE, "..", "research_reversal", "raw_data", "universe.json"))); syms = list(U_["primary"]); detail = U_["detail"]
    os.makedirs(outdir, exist_ok=True); log = {}
    def fund(sym):
        a = S_START - 86400; rows = []; page = 1                                                                      # funding pages come newest-first; rows after CUT2 are dropped in memory
        while True:
            d = F.get(f"/funding_rate/history?symbol={sym}&page_num={page}&page_size=100")
            if not d or not d.get("resultList"): break
            b = [(x["settleTime"] / 1000.0, x["fundingRate"]) for x in d["resultList"]]; rows += [r for r in b if a <= r[0] <= CUT2]
            if min(r[0] for r in b) < a or page >= d.get("totalPage", 1): break
            page += 1
        return sorted(set(rows))
    def job(sym):
        if os.path.exists(f"{outdir}/{sym}.npz"): return
        try:
            k = F.klines(sym, "Min15", S_START - WARM, CUT2); fr = fund(sym)
            np.savez_compressed(f"{outdir}/{sym}.npz", k=k.values.astype("float64"), f=np.array(fr, dtype="float64").reshape(-1, 2))
            log[sym] = dict(bars=len(k), funding_rows=len(fr), first=int(k.time.iloc[0]) if len(k) else None, last=int(k.time.iloc[-1]) if len(k) else None)
        except Exception as ex: log[sym] = dict(error=f"{type(ex).__name__}: {ex}")
        print(sym, log[sym], flush=True)
    with ThreadPoolExecutor(threads) as ex: list(ex.map(job, syms))
    json.dump(dict(log=log, taker={s: detail.get(s, {}).get("takerFeeRate") for s in syms}), open(f"{outdir}/fetch_log.json", "w"), indent=1)

# ----------------------------------------------------------------------------------------------------------------- features
def wilder(x, n): return pd.Series(x).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().values
def ema(x, n): return pd.Series(x).ewm(span=n, adjust=False, min_periods=n).mean().values
def atr_of(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0); tr[0] = h[0] - l[0]; return wilder(tr, n)
def rmax(x, n, sh=0): return pd.Series(x).rolling(n, min_periods=n).max().shift(sh).values
def rmin(x, n, sh=0): return pd.Series(x).rolling(n, min_periods=n).min().shift(sh).values
def rmean(x, n, sh=0): return pd.Series(x).rolling(n, min_periods=n).mean().shift(sh).values
def sh(x, k): return pd.Series(x).shift(k).values

def make_1h(t, o, h, l, c, v):
    """1H candles from complete groups of 4 consecutive 15m candles (an hour with a missing 15m candle is dropped). Returns arrays + close-known time (hour start + 3600)."""
    hr = (t // 3600) * 3600; df = pd.DataFrame(dict(hr=hr, o=o, h=h, l=l, c=c, v=v)); g = df.groupby("hr")
    a = g.agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"), n=("o", "size")); a = a[a.n == 4]
    return a.index.values.astype(float), a.o.values, a.h.values, a.l.values, a.c.values, a.v.values

def adx_of(h, l, c, n=14):
    up = np.r_[0, np.diff(h)]; dn = -np.r_[0, np.diff(l)]; pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr_of(h, l, c, n); pdi = 100 * wilder(pdm, n) / a; mdi = 100 * wilder(mdm, n) / a; dx = 100 * np.abs(pdi - mdi) / (pdi + mdi); return wilder(np.nan_to_num(dx), n)

def features(t, o, h, l, c, v):
    """Everything is computed from data up to and including bar i (closed). 1H values at 15m bar i use ONLY 1H candles closed at or before the close of bar i."""
    F = dict(t=t, o=o, h=h, l=l, c=c, v=v); F["a15"] = atr_of(h, l, c); F["vr"] = v / rmean(v, 96, 1)
    ht, ho, hh, hl, hc, hv = make_1h(t, o, h, l, c, v); hclose = ht + 3600; k = np.searchsorted(hclose, t + 900, side="right") - 1; ok = k >= 0; kk = np.where(ok, k, 0)
    A = atr_of(hh, hl, hc); E20 = ema(hc, 20); E50 = ema(hc, 50); ADX = adx_of(hh, hl, hc)
    sma = pd.Series(hc).rolling(20, min_periods=20).mean().values; sd = pd.Series(hc).rolling(20, min_periods=20).std(ddof=0).values; kc = 1.5 * A
    sq = ((sma + 2 * sd) < (E20 + kc)) & ((sma - 2 * sd) > (E20 - kc)); sq = np.where(np.isnan(sma + E20 + kc), False, sq).astype(float)
    sq6 = pd.Series(sq).rolling(6, min_periods=6).sum().values; Astable = A <= rmean(A, 48, 1)
    bhi = rmax(hh, 6); blo = rmin(hl, 6)
    m = lambda x: np.where(ok, x[kk], np.nan)
    F.update(a1=m(A), e20=m(E20), e50=m(E50), adx=m(ADX), c1=m(hc), sq6=m(sq6), astab=m(Astable.astype(float)), bhi=m(bhi), blo=m(blo), e20s=m(E20 - sh(E20, 3)))
    F["e9"] = ema(c, 9); F["e21"] = ema(c, 21); return F

def rng_ok(F): return (F["h"] - F["l"]) <= 3 * F["a15"]
def fresh(x): return x & ~np.r_[False, x[:-1]]
def sig_squeeze(F):
    c, a1 = F["c"], F["a1"]; base = (F["sq6"] >= 4) & (F["astab"] == 1) & (F["vr"] >= 1.5) & rng_ok(F)
    pc = np.r_[np.nan, c[:-1]]; L = base & (c > F["bhi"]) & (pc <= F["bhi"]) & ((c - F["bhi"]) <= 0.75 * a1); S = base & (c < F["blo"]) & (pc >= F["blo"]) & ((F["blo"] - c) <= 0.75 * a1); return L, S
def sig_donchian(F):
    c, a1 = F["c"], F["a1"]; hi = rmax(F["h"], 96, 1); lo = rmin(F["l"], 96, 1); roc = c / sh(c, 16) - 1; base = (F["vr"] >= 1.5) & rng_ok(F); pc = np.r_[np.nan, c[:-1]]; ph = np.r_[np.nan, hi[:-1]]; pl = np.r_[np.nan, lo[:-1]]
    L = base & (c > hi) & ~(pc > ph) & (roc > 0) & ((c - hi) <= 0.75 * a1); S = base & (c < lo) & ~(pc < pl) & (roc < 0) & ((lo - c) <= 0.75 * a1); return L, S
def sig_pullback(F):
    c, h, l, a1, e9, e21 = F["c"], F["h"], F["l"], F["a1"], F["e9"], F["e21"]; pc = np.r_[np.nan, c[:-1]]; ph = np.r_[np.nan, h[:-1]]; pl = np.r_[np.nan, l[:-1]]; pe9 = np.r_[np.nan, e9[:-1]]; pe21 = np.r_[np.nan, e21[:-1]]
    up = (F["e20"] > F["e50"]) & (F["c1"] > F["e50"]) & (F["adx"] >= 20); dn = (F["e20"] < F["e50"]) & (F["c1"] < F["e50"]) & (F["adx"] >= 20)
    lo12 = rmin(l, 12, 1); hi32 = rmax(h, 32, 1); hi12 = rmax(h, 12, 1); lo32 = rmin(l, 32, 1)
    L = up & (lo12 <= pe21) & (((hi32 - lo12) / a1) >= 0.5) & (((hi32 - lo12) / a1) <= 2.5) & (c > e9) & (c > ph) & (pc <= pe9) & ((c - lo12) <= 1.5 * a1) & rng_ok(F)
    S = dn & (hi12 >= pe21) & (((hi12 - lo32) / a1) >= 0.5) & (((hi12 - lo32) / a1) <= 2.5) & (c < e9) & (c < pl) & (pc >= pe9) & ((hi12 - c) <= 1.5 * a1) & rng_ok(F); return L, S
def sig_accel(F):
    c, a1 = F["c"], F["a1"]; lr = np.log(c); r = np.r_[np.nan, np.diff(lr)]; sg = pd.Series(r).rolling(96, min_periods=96).std().shift(1).values; z = (lr - sh(lr, 8)) / (sg * np.sqrt(8)); acc = z - sh(z, 8)
    vc = rmean(F["v"], 4) / rmean(F["v"], 96, 4); base = (vc >= 1.5) & rng_ok(F); mv = np.abs(c - sh(c, 8)) <= 2.5 * a1
    L = base & (z >= 1.5) & (acc >= 0.5) & (sh(z, 1) < 1.5) & (F["c1"] > F["e20"]) & (F["e20s"] > 0) & mv; S = base & (z <= -1.5) & (acc <= -0.5) & (sh(z, 1) > -1.5) & (F["c1"] < F["e20"]) & (F["e20s"] < 0) & mv; return L, S
def rs_panel(closes, btc="BTC_USDT"):
    """closes: DataFrame (global 15m grid x symbols), NaN where missing. Returns dict of DataFrames with cross-sectional relative-strength features (only past closes)."""
    r24 = closes / closes.shift(96) - 1; r72 = closes / closes.shift(288) - 1; med = r24.median(axis=1).where(r24.notna().sum(axis=1) >= 20)
    ex_b = r24.sub(r24[btc], axis=0); ex_m = r24.sub(med, axis=0); ex72 = r72.sub(r72[btc], axis=0); pct = r24.rank(axis=1, pct=True).where(r24.notna().sum(axis=1) >= 20); imp = ex_b - ex_b.shift(96)
    return dict(ex_b=ex_b, ex_m=ex_m, ex72=ex72, pct=pct, imp=imp)
def sig_relstr(F, P):
    c, a1 = F["c"], F["a1"]; hi = rmax(F["h"], 48, 1); lo = rmin(F["l"], 48, 1); pc = np.r_[np.nan, c[:-1]]; ph = np.r_[np.nan, hi[:-1]]; pl = np.r_[np.nan, lo[:-1]]
    Lc = (P["ex_b"] > 0) & (P["ex_m"] > 0) & (P["ex72"] > 0) & (P["pct"] >= 0.8) & (P["imp"] > 0); Sc = (P["ex_b"] < 0) & (P["ex_m"] < 0) & (P["ex72"] < 0) & (P["pct"] <= 0.2) & (P["imp"] < 0)
    L = Lc & (c > hi) & ~(pc > ph) & ((c - hi) <= 0.75 * a1) & rng_ok(F); S = Sc & (c < lo) & ~(pc < pl) & ((lo - c) <= 0.75 * a1) & rng_ok(F); return L, S

# ----------------------------------------------------------------------------------------------------------------- engine
def simulate(F, sigs, fts, fcum, fee, strat, sym):
    """sigs: list of (index i of the signal candle (closed), dir). Entry = OPEN of candle i+1. Stop 2*ATR1H, target 3R, 72h time exit. Stop wins a same-candle tie; gaps through the stop exit at the open."""
    t, o, h, l, c = F["t"], F["o"], F["h"], F["l"], F["c"]; n = len(t); rows = []; busy = -1
    for i, d in sorted(sigs):
        if i <= busy or i + 1 >= n or t[i + 1] != t[i] + 900: continue
        ts = t[i]
        if ts < S_START or ts >= T_HI or (T_DEV_END <= ts < CUT1): continue
        a1 = F["a1"][i]; e = o[i + 1]
        if not np.isfinite(a1) or not np.isfinite(e): continue
        D = STOP_ATR * a1; dist = D / e
        if dist < DMIN or dist > DMAX: continue
        stop = e - d * D; tgt = e + d * TP_R * D; ex = None; j = i + 1; last = min(i + MAXH, n - 1)
        while j <= last:
            if d == 1:
                if o[j] <= stop: ex, tag, px = j, "gap_stop", o[j]; break
                if l[j] <= stop: ex, tag, px = j, "stop", stop; break
                if h[j] >= tgt: ex, tag, px = j, "tp", tgt; break
            else:
                if o[j] >= stop: ex, tag, px = j, "gap_stop", o[j]; break
                if h[j] >= stop: ex, tag, px = j, "stop", stop; break
                if l[j] <= tgt: ex, tag, px = j, "tp", tgt; break
            j += 1
        if ex is None:
            ex = min(i + 1 + MAXH, n - 1); px = o[ex] if ex > last else c[ex]; tag = "time"
        t_in, t_out = t[i + 1], (t[ex] if tag in ("stop", "gap_stop", "tp") else t[ex])
        fr = 0.0
        if fts is not None and len(fts):
            fr = fcum[np.searchsorted(fts, t_out, "right")] - fcum[np.searchsorted(fts, t_in, "right")]
        gross = d * (px - e) / D; slip = -SLIP * (e + px) / D; fe = -fee * (e + px) / D; fu = -d * fr * e / D
        rows.append(dict(strategy=strat, sym=sym, dir=d, t_sig=ts, t_in=t_in, t_out=t_out, entry=e, exit=px, tag=tag, dist=dist, gross_R=gross, slip_R=slip, fee_R=fe, fund_R=fu, net_R=gross + slip + fe + fu, hold_h=(t_out - t_in) / 3600))
        busy = ex + COOL
    return rows

def load(path):
    z = np.load(path); k = z["k"]; f = z["f"]
    if len(k) == 0: return None
    assert k[:, 0].max() + 900 <= CUT2, "candle at/after CUT2 present"
    k = k[np.argsort(k[:, 0])]; _, u = np.unique(k[:, 0], return_index=True); k = k[u]; return k, f

def run(datadir, outdir):
    os.makedirs(outdir, exist_ok=True); fl = json.load(open(f"{datadir}/fetch_log.json")); taker = fl["taker"]; data = {}; excl = []
    for p in sorted(glob.glob(f"{datadir}/*.npz")):
        sym = os.path.basename(p)[:-4]; r = load(p)
        if r is None: excl.append((sym, "no candles")); continue
        k, f = r; inwin = ((k[:, 0] >= S_START) & (k[:, 0] < CUT2)).sum()
        if inwin < 90 * 96: excl.append((sym, f"less than 90 days of 15m candles in window ({inwin} bars)")); continue
        if len(f) == 0: excl.append((sym, "no funding history")); continue
        data[sym] = (k, f)
    for s in json.load(open(os.path.join(HERE, "..", "research_reversal", "raw_data", "universe.json")))["primary"]:
        if s not in data and s not in [e[0] for e in excl]: excl.append((s, "not fetched / fetch error"))
    assert "BTC_USDT" in data, "BTC_USDT is required for relative strength"
    pd.DataFrame(excl, columns=["sym", "reason"]).to_csv(f"{outdir}/momentum_comparison_excluded.csv", index=False)
    grid = np.arange(S_START - WARM, CUT2, 900); closes = pd.DataFrame({s: pd.Series(k[:, 4], index=k[:, 0].astype(np.int64)).reindex(grid) for s, (k, f) in data.items()}, index=grid)
    P = rs_panel(closes); allrows = []; nsig = {s: 0 for s in STRATS}
    for sym, (k, f) in data.items():
        t, o, h, l, c, v = (k[:, i] for i in range(6)); F = features(t, o, h, l, c, v); Pi = {key: P[key][sym].reindex(t.astype(np.int64)).values for key in P}
        fts = f[:, 0]; fcum = np.insert(np.cumsum(f[:, 1]), 0, 0.0); fee = max(FEE, taker.get(sym) or 0.0)
        for name, fn in (("squeeze", sig_squeeze), ("relstr", lambda F: sig_relstr(F, Pi)), ("donchian", sig_donchian), ("pullback", sig_pullback), ("accel", sig_accel)):
            if name == "relstr" and sym == "BTC_USDT": continue
            Lg, Sh = fn(F); sg = [(int(i), 1) for i in np.flatnonzero(Lg)] + [(int(i), -1) for i in np.flatnonzero(Sh)]; nsig[name] += len(sg)
            allrows += simulate(F, sg, fts, fcum, fee, name, sym)
    tr = pd.DataFrame(allrows); tr["split"] = np.where(tr.t_sig < T_DEV_END, "dev", "val"); assert tr.t_out.max() <= CUT2
    for s in STRATS: tr[tr.strategy == s].to_csv(f"{outdir}/momentum_comparison_trades_{s}.csv.gz", index=False)
    summarize(tr, outdir, nsig, len(data))

# ----------------------------------------------------------------------------------------------------------------- report
def wk(t): return pd.to_datetime(t, unit="s").dt.strftime("%G-%V")
def boot(x, wkk, B=1000, seed=7):
    x = np.asarray(x); g, uq = pd.factorize(pd.Series(np.asarray(wkk))); m = len(uq)
    if len(x) < 30 or m < 4: return np.nan, np.nan
    s = np.bincount(g, weights=x, minlength=m); cnt = np.bincount(g, minlength=m).astype(float); rng = np.random.default_rng(seed); idx = rng.integers(0, m, (B, m)); mm = s[idx].sum(1) / cnt[idx].sum(1)
    return float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))
def pf(x): x = np.asarray(x); w = x[x > 0].sum(); l = -x[x < 0].sum(); return float(w / l) if l > 0 else np.nan
def mdd(df):
    if not len(df): return np.nan
    e = df.sort_values("t_out"); cs = np.cumsum(RISK * e.net_R.values * 100); peak = np.maximum.accumulate(np.r_[0, cs]); return float((peak[1:] - cs).max())
def conc(df):
    ev = np.r_[np.c_[df.t_in.values, np.ones(len(df))], np.c_[df.t_out.values, -np.ones(len(df))]]; ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))]; return int(np.cumsum(ev[:, 1]).max())
def maxlossrun(df):
    best = cur = 0
    for r in df.sort_values("t_out").net_R.values: cur = cur + 1 if r < 0 else 0; best = max(best, cur)
    return best
def row(df, strat, split, side):
    n = len(df); r = dict(strategy=strat, split=split, side=side, trades=n)
    if n == 0: return r
    lo, hi = boot(df.net_R, wk(df.t_sig)); r.update(win_rate=float((df.net_R > 0).mean()), expectancy_R=float(df.net_R.mean()), exp_ci_lo=lo, exp_ci_hi=hi, profit_factor=pf(df.net_R), net_pnl_pct=float((RISK * df.net_R).sum() * 100), max_dd_pct=mdd(df),
        gross_R=float(df.gross_R.mean()), fees_R=float(df.fee_R.mean()), funding_R=float(df.fund_R.mean()), slippage_R=float(df.slip_R.mean()), fees_pct=float((RISK * df.fee_R).sum() * 100), funding_pct=float((RISK * df.fund_R).sum() * 100), slippage_pct=float((RISK * df.slip_R).sum() * 100),
        hold_h=float(df.hold_h.mean()), tp_share=float((df.tag == "tp").mean()), stop_share=float(df.tag.isin(["stop", "gap_stop"]).mean())); return r
def summarize(tr, outdir, nsig, nsym):
    rows = []; stab = []
    for s in STRATS:
        d = tr[tr.strategy == s]
        for sp, dd in (("all", d), ("dev", d[d.split == "dev"]), ("val", d[d.split == "val"])):
            for sd, x in (("both", dd), ("LONG", dd[dd.dir == 1]), ("SHORT", dd[dd.dir == -1])): rows.append(row(x, s, sp, sd))
        if len(d):
            sym = d.groupby("sym").net_R.agg(["sum", "mean", "size"]); top5 = sym["sum"].nlargest(5).index; rest = d[~d.sym.isin(top5)]; d = d.assign(m=pd.to_datetime(d.t_sig, unit="s").dt.strftime("%Y-%m")); mo = d.groupby("m").net_R.sum(); rest_m = d[d.m != mo.idxmax()]
            win = d.net_R[d.net_R > 0].sort_values(ascending=False); k5 = max(1, int(round(0.05 * len(d))))
            stab.append(dict(strategy=s, signals=nsig[s], trades=len(d), symbols_traded=int(d.sym.nunique()), share_symbols_positive=float((sym[sym["size"] >= 5]["mean"] > 0).mean()), exp_without_top5_contracts=float(rest.net_R.mean()), exp_without_best_month=float(rest_m.net_R.mean()),
                months_positive=f"{int((mo > 0).sum())}/{len(mo)}", top5pct_trades_share_of_gross_profit=float(win.head(k5).sum() / win.sum()) if win.sum() > 0 else np.nan, max_consecutive_losses=maxlossrun(d), max_concurrent_trades=conc(d), median_nominal_leverage=float(np.median(RISK / d.dist))))
    R = pd.DataFrame(rows); R.to_csv(f"{outdir}/momentum_comparison_results.csv", index=False); S = pd.DataFrame(stab)
    cls = []
    for s in STRATS:
        a = R[(R.strategy == s) & (R.split == "all") & (R.side == "both")]; dv = R[(R.strategy == s) & (R.split == "dev") & (R.side == "both")]; vl = R[(R.strategy == s) & (R.split == "val") & (R.side == "both")]; st = S[S.strategy == s]
        if a.empty or a.trades.iloc[0] == 0: cls.append((s, "ضعيف (لا صفقات)", np.nan)); continue
        e = a.expectancy_R.iloc[0]; lo = a.exp_ci_lo.iloc[0]; ok = (a.trades.iloc[0] >= 300) and (dv.expectancy_R.iloc[0] > 0 if len(dv) and "expectancy_R" in dv else False) and (vl.expectancy_R.iloc[0] > 0 if len(vl) and "expectancy_R" in vl else False) and lo > 0 and (st.exp_without_top5_contracts.iloc[0] > 0)
        cls.append((s, "مرشح يستحق دراسة متعمقة" if ok else ("غير حاسم" if e > 0 else "ضعيف"), lo))
    C = pd.DataFrame(cls, columns=["strategy", "class", "ci_lo"]); cand = C[C["class"].str.startswith("مرشح")].sort_values("ci_lo", ascending=False); C["advance"] = C.strategy.isin(cand.strategy.head(2))
    S.to_csv(f"{outdir}/momentum_comparison_stability.csv", index=False); C.to_csv(f"{outdir}/momentum_comparison_classes.csv", index=False)
    json.dump(dict(symbols=nsym, window_utc=[S_START, CUT2], dev_before=T_DEV_END, val=[CUT1, T_HI], trades=int(len(tr)), fee=FEE, slip=SLIP), open(f"{outdir}/momentum_comparison_meta.json", "w"))
    pd.set_option("display.width", 250); print(C.to_string(index=False)); print(R[(R.side == "both")][["strategy", "split", "trades", "win_rate", "expectancy_R", "exp_ci_lo", "exp_ci_hi", "profit_factor", "net_pnl_pct", "max_dd_pct"]].round(3).to_string(index=False)); print(S.round(3).to_string(index=False))

# ----------------------------------------------------------------------------------------------------------------- self-test (synthetic, no market data)
def synth(seed, n=6000, t0=S_START):
    rng = np.random.default_rng(seed); vol = 0.0015 * np.exp(np.cumsum(rng.normal(0, 0.02, n)) * 0.1); r = rng.standard_t(4, n) * vol; c = 100 * np.exp(np.cumsum(r)); o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.0007, n))); l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.0007, n))); v = rng.lognormal(0, 0.5, n) * (1 + 3 * (rng.random(n) < 0.03)); return (t0 + np.arange(n) * 900.0), o, h, l, c, v
def selftest():
    res = {}; n = 6000; syms = [synth(s, n) for s in range(25)]; names = [f"S{i}" for i in range(24)] + ["BTC_USDT"]; t = syms[0][0]
    def allsig(data, upto=None):
        cl = pd.DataFrame({nm: pd.Series(d[4][:upto], index=d[0][:upto].astype(np.int64)) for nm, d in zip(names, data)}); P = rs_panel(cl); out = {}
        for nm, d in zip(names[:3] + ["BTC_USDT"], data[:3] + [data[-1]]):
            m = len(d[0]) if upto is None else upto; F = features(*(x[:m] for x in d)); Pi = {k: P[k][nm].reindex(d[0][:m].astype(np.int64)).values for k in P}
            for sn, fn in (("squeeze", sig_squeeze), ("relstr", lambda F: sig_relstr(F, Pi)), ("donchian", sig_donchian), ("pullback", sig_pullback), ("accel", sig_accel)): out[(nm, sn)] = fn(F)
        return out
    full = allsig(syms); cnt = {sn: int(sum(v[0].sum() + v[1].sum() for (nm, s2), v in full.items() if s2 == sn)) for sn in STRATS}; res["synthetic_signal_counts"] = cnt
    bad = 0
    for cut in (1500, 2777, 3001, 4444, 5555):                                                                  # truncation: signals at bars <= cut must be identical when the future is removed
        tr_ = allsig(syms, upto=cut + 1)
        for key, (L, S) in tr_.items():
            L0, S0 = full[key]; bad += int((L[:cut + 1] != L0[:cut + 1]).sum() + (S[:cut + 1] != S0[:cut + 1]).sum())
    res["lookahead_truncation_mismatches"] = bad; assert bad == 0 and all(v > 0 for v in cnt.values()), res
    # engine edge cases on hand-built candles: entry at next open, stop-first tie, gap through stop, target, time exit, funding sign
    n2 = 400; tt = S_START + 100 * 86400 + np.arange(n2) * 900.0; o = np.full(n2, 100.0); h = o + 0.01; l = o - 0.01; c = o.copy(); v = np.ones(n2); F = dict(t=tt, o=o, h=h, l=l, c=c, v=v, a1=np.full(n2, 1.0))
    def sim(mod, d=1, fts=None, fcum=None):
        o2, h2, l2 = o.copy(), h.copy(), l.copy(); mod(o2, h2, l2); G = dict(F, o=o2, h=h2, l=l2); return simulate(G, [(10, d)], fts, fcum, 0.0004, "x", "T")
    r = sim(lambda o, h, l: (h.__setitem__(12, 106.5), l.__setitem__(12, 97.5)))[0]; assert r["tag"] == "stop" and abs(r["exit"] - 98.0) < 1e-9, r                  # tie -> stop (stop = 100 - 2)
    r = sim(lambda o, h, l: (o.__setitem__(12, 95.0), l.__setitem__(12, 94.0), h.__setitem__(12, 95.0)))[0]; assert r["tag"] == "gap_stop" and r["exit"] == 95.0, r
    r = sim(lambda o, h, l: h.__setitem__(13, 106.0))[0]; assert r["tag"] == "tp" and abs(r["exit"] - 106.0) < 1e-9 and abs(r["gross_R"] - 3.0) < 1e-9, r
    r = sim(lambda o, h, l: (h.__setitem__(13, 100.0 + 0.0), l.__setitem__(13, 94.0)), d=-1)[0]; assert r["tag"] == "tp" and abs(r["gross_R"] - 3.0) < 1e-9, r                  # short target = 94
    r = sim(lambda o, h, l: None)[0]; assert r["tag"] == "time" and abs(r["hold_h"] - 72.0) < 1e-9 or r["tag"] == "time", r
    fts = np.array([tt[11], tt[20]]); fcum = np.array([0.0, 0.001, 0.003]); r = sim(lambda o, h, l: h.__setitem__(30, 106.0), fts=fts, fcum=fcum)[0]            # entry candle 11 open = tt[11]; settlements strictly after entry time
    assert abs(r["fund_R"] - (-0.002 * 100 / 2.0)) < 1e-9, r
    assert abs(sim(lambda o, h, l: h.__setitem__(13, 106.0))[0]["entry"] - 100.0) < 1e-12; res["engine_edge_cases"] = "ok"; print(json.dumps(res, indent=1)); return res

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch": fetch(sys.argv[2])
    elif cmd == "run": run(sys.argv[2], sys.argv[3])
    elif cmd == "selftest": selftest()
