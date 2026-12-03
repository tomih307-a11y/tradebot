"""PMO 4/20/10 vs 35/20/10 — per-contract pipeline (rules frozen in PREREG_PMO_4_20_10.md).
Per contract it writes: events (A/B event study on 1D and 4H, 6y), pivots (reference ZigZag), trades (multi-timeframe strategy, 15m window).
Usage: pmo_new.py OUTDIR UNIVERSE_JSON [--threads N] [--budget MIN] [--limit N] [--synthetic]   (--synthetic = offline self-test on generated data)"""
import argparse, json, os, sys, threading, time, zlib
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "research_reversal"))
import pmo_cfg, pmo_lib as L, pmo_fetch as F, pmo_events2 as E2
import rev_lib as RL
from indicators import atr as atr_tv
SETTINGS = pmo_cfg.check()
U = lambda y, m, d: int(pd.Timestamp(y, m, d, tz="UTC").timestamp())
E_END = U(2026, 12, 3); S_START = E_END - 360 * 86400; CUT1 = S_START + 216 * 86400; CUT2 = S_START + 288 * 86400; HIST_START = U(2020, 12, 4)
EV_CUT1, EV_CUT2 = U(2024, 7, 12), U(2025, 9, 23)
EXP = {"approach_up": 1, "touch_up": 1, "cross_up": 1, "turn_above": 1, "approach_down": -1, "touch_down": -1, "cross_down": -1, "turn_below": -1}
FAM = {"AT": {"approach", "touch"}, "cross": {"cross"}, "turn": {"turn"}, "fb": {"failed_bounce"}}
STEP = dict(Day1=86400, Hour4=14400, Min60=3600, Min15=900); WIN = {"Day1": 48 * 3600, "Hour4": 24 * 3600}
ZZ_MULT, LEAD_W, COR_BEFORE, COR_AFTER = 3.0, 10, 10, 3   # pivot window +-10 bars; alert correct if pivot in [i-3, i+10]
SL_ATR, TP_R, CAP15, WARM15, N_CTRL, N_CTRLW = 2.0, 2.0, 96, 250, 5, 3
_lock = threading.Lock(); _last = [0.0]; RATE = 6.0; _get0 = F.get
def _limited(path):
    with _lock:
        w = _last[0] + 1.0 / RATE - time.time()
        if w > 0: time.sleep(w)
        _last[0] = time.time()
    return _get0(path)
F.get = _limited
base_of = lambda ty: "failed_bounce" if ty.startswith("failed_bounce") else ty.split("_")[0]
ev_period = lambda t: "dev" if t < EV_CUT1 else ("val" if t < EV_CUT2 else "final")
def st_window(t):
    return "dev" if t < CUT1 - 86400 else "gap" if t < CUT1 else "val" if t < CUT2 - 86400 else "gap2" if t < CUT2 else "final"

# ---------------------------------------------------------------- reference pivots (price only, no PMO)
def zigzag(h, l, c, mult=ZZ_MULT):
    a = atr_tv(h, l, c, 14); n = len(c); idx = np.where(~np.isnan(a))[0]
    if len(idx) == 0: return []
    s = int(idx[0]); hi = lo = s; trend = 0; piv = []
    for i in range(s + 1, n):
        thr = mult * a[i]
        if trend == 0:
            if h[i] > h[hi]: hi = i
            if l[i] < l[lo]: lo = i
            if h[i] - l[lo] >= thr and lo <= i: trend = 1; piv.append((lo, 1)); hi = i
            elif h[hi] - l[i] >= thr: trend = -1; piv.append((hi, -1)); lo = i
        elif trend == 1:
            if h[i] > h[hi]: hi = i
            if h[hi] - l[i] >= thr: piv.append((hi, -1)); trend = -1; lo = i
        else:
            if l[i] < l[lo]: lo = i
            if h[i] - l[lo] >= thr: piv.append((lo, 1)); trend = 1; hi = i
    return piv

def htf(d, l1):
    c = d.close.values; p, s = L.pmo(c, len1=l1, len2=20, sig=10); sig = L.rolling_sigma(p)
    ev = [(e["i"], e["type"], EXP[e["type"]]) for e in L.detect_events(p)] + list(E2.detect_failed_bounce(p, s, sig))
    return dict(t=d.time.values, o=d.open.values, h=d.high.values, l=d.low.values, c=c, P=p, S=s, sig=sig, ev=sorted(ev, key=lambda e: e[0]))

# ---------------------------------------------------------------- A/B event study on one timeframe
def event_study(sym, tf, d, piv, mons, per_setting):
    """per_setting: {name: htf dict}. Returns (event rows, pivot rows)."""
    step = STEP[tf]; k24 = 24 * 3600 // step; m72 = 72 * 3600 // step; n = len(d); h, l, o, t = d.high.values, d.low.values, d.open.values, d.time.values
    cor = {1: np.zeros(n, bool), -1: np.zeros(n, bool)}
    for p, dr in piv: cor[dr][max(0, p - COR_BEFORE):min(n, p + COR_AFTER + 1)] = True
    fr = np.full(n, np.nan)
    for b in range(n - 1 - k24): fr[b] = o[b + 1 + k24] / o[b + 1] - 1
    mon = pd.to_datetime(t, unit="s").strftime("%Y-%m").values; rows = []; prow = {}
    for sname, T in per_setting.items():
        valid = ~np.isnan(T["sig"]); valid[max(0, n - 1 - LEAD_W):] = False
        mk = pd.DataFrame(dict(mon=mon, cu=cor[1] & valid, cd=cor[-1] & valid, fr=fr, v=valid)); mk = mk[mk.v]
        bc = {1: mk.groupby("mon").cu.mean().to_dict(), -1: mk.groupby("mon").cd.mean().to_dict()}; bfr = mk.groupby("mon").fr.mean().to_dict()
        pa = {1: np.array([p for p, dr in piv if dr == 1]), -1: np.array([p for p, dr in piv if dr == -1])}
        al = {}
        for i, ty, dr in T["ev"]:
            if not valid[i]: continue
            tc = int(t[i] + step); b = base_of(ty); m = mon[i]
            pv = pa[dr]; sel = pv[(pv >= i - COR_AFTER) & (pv <= i + LEAD_W)]; correct = len(sel) > 0; lead = float(i - sel[0]) if correct else np.nan
            en = o[i + 1] if i + 1 < n else np.nan; r24 = dr * fr[i] if not np.isnan(fr[i]) else np.nan
            if i + 1 + m72 <= n:
                hi, lo = h[i + 1:i + 1 + m72].max(), l[i + 1:i + 1 + m72].min(); mfe = (hi / en - 1) if dr == 1 else (1 - lo / en); mae = (1 - lo / en) if dr == 1 else (hi / en - 1)
            else: mfe = mae = np.nan
            rows.append(dict(sym=sym, tf=tf, setting=sname, base=b, type=ty, dir=dr, tc=tc, period=ev_period(tc), correct=int(correct), lead=lead, base_correct=bc[dr].get(m, np.nan),
                             r24=r24, base_r24=(dr * bfr.get(m, np.nan)), mfe72=mfe, mae72=mae))
            al.setdefault((b, dr), []).append(i)
        for p, dr in piv:
            if p < 100 or p > n - 1 - LEAD_W or np.isnan(T["sig"][p]): continue
            key = (int(t[p]), dr); rec = prow.setdefault(key, dict(sym=sym, tf=tf, p_time=int(t[p]), dir=dr, period=ev_period(int(t[p]))))
            for b in ("approach", "touch", "cross", "turn", "failed_bounce"):
                arr = np.array(al.get((b, dr), []), int); s_ = arr[(arr >= p - LEAD_W) & (arr <= p + LEAD_W)] if len(arr) else arr
                rec[f"lead_{sname}_{b}"] = float(s_[0] - p) if len(s_) else np.nan
    return rows, list(prow.values())

# ---------------------------------------------------------------- strategy
def gate(T, ts, dr):
    m = int(np.searchsorted(T["ct"], ts, side="right")) - 1
    if m < 1 or np.isnan(T["P"][m]) or np.isnan(T["S"][m]): return None
    return bool(T["P"][m] > T["S"][m]) if dr == 1 else bool(T["P"][m] < T["S"][m])

def make_alerts(T, tf, fam):
    W = WIN[tf]; out = []; act = {1: -1, -1: -1}
    for i, ty, dr in T["ev"]:
        if base_of(ty) not in FAM[fam]: continue
        ta = int(T["t"][i] + STEP[tf])
        if ta < S_START or ta >= E_END - 86400 or ta < act[dr]: continue
        act[dr] = ta + W; out.append((ta, dr, ty, W))
    return out

def funding(sym, a, b):
    rows = []; page = 1
    while True:
        d = F.get(f"/funding_rate/history?symbol={sym}&page_num={page}&page_size=100")
        if not d or not d.get("resultList"): break
        for x in d["resultList"]: rows.append((x["settleTime"] / 1000.0, x["fundingRate"]))
        if min(x["settleTime"] / 1000.0 for x in d["resultList"]) < a or page >= d.get("totalPage", 1): break
        page += 1
    rows = sorted(set(r for r in rows if a <= r[0] <= b))
    if not rows: return None
    ts = np.array([r[0] for r in rows]); return ts, np.insert(np.cumsum([r[1] for r in rows]), 0, 0.0)

def sim_trade(d, entry, rf, o, h, l, c, t, k0, mm, fund, step=900):
    stop = entry * (1 - d * rf); tp = entry * (1 + d * TP_R * rf); liq = RL.liq_price(entry, d, mm)
    legs, mxp, mnp = RL.run_trade(d, entry, stop, tp, tp, liq, o, h, l, c, t, k0, CAP15, step)
    fs = fund if fund is not None else (None, None)
    return legs, mxp, mnp, RL.gross_return(legs, d, entry), RL.funding_frac(legs, d, int(t[k0]), fs[0], fs[1])

def strategy(sym, T_all, m15, meta, fund, rng):
    """T_all: {setting: {'Day1','Hour4','Min60': htf dicts}}; returns trade rows"""
    rows = []; tk, mm = meta["taker"], meta["mmr"]; state = {}
    t15 = m15.time.values
    for s0, e0 in RL.segments(t15, 900):
        t = t15[s0:e0]; o, h, l, c = (m15[k].values[s0:e0] for k in ("open", "high", "low", "close")); n = len(c)
        a15 = atr_tv(h, l, c, 14); mon = pd.to_datetime(t, unit="s").strftime("%Y-%m").values
        ok_bar = (np.arange(n) >= WARM15) & (np.arange(n) < n - 3) & (t >= S_START) & (t < E_END - 86400); pool_m = {}
        for mo in np.unique(mon[ok_bar]): pool_m[mo] = np.where(ok_bar & (mon == mo))[0]
        for sname, (l1, _, _) in SETTINGS.items():
            P, S = L.pmo(c, len1=l1, len2=20, sig=10); x = L.cross_signal(P, S); x[:WARM15] = 0; Th = T_all[sname]
            for fam in FAM:
                for scen, tf in (("A", "Day1"), ("B", "Hour4"), ("C", "Day1")):
                    key = (sname, fam, scen); last_exit = state.setdefault(key, 0); alerts = Th[f"al_{fam}_{tf}"]
                    for ta, dr, ty, W in alerts:
                        if ta + W < t[0] or ta > t[-1]: continue
                        jlo = int(np.searchsorted(t, ta)); jhi = int(np.searchsorted(t, ta + W - 900, side="right")) - 1
                        if jhi <= jlo: continue
                        cands = np.where(x[jlo:jhi + 1] == dr)[0] + jlo
                        for j in cands:
                            if j + 2 >= n or np.isnan(a15[j]): continue
                            ts = int(t[j] + 900); g1d = gate(Th["Day1"], ts, dr); g4 = gate(Th["Hour4"], ts, dr); g1 = gate(Th["Min60"], ts, dr)
                            if scen == "C" and not (g4 and g1): continue
                            row = dict(sym=sym, setting=sname, fam=fam, scen=scen, alert_tf=tf, alert_type=ty, dir=dr, t_alert=ta, sig_time=ts, entry_time=int(t[j + 1]), lag15=(ts - ta) / 900.0,
                                       g1d=g1d, g4h=g4, g1h=g1, taker=tk, mmr=mm)
                            if int(t[j + 1]) < state[key]: row["status"] = "skipped_overlap"; rows.append(row); continue
                            entry = o[j + 1]; rf = SL_ATR * a15[j] / entry; row.update(entry=float(entry), rf=float(rf))
                            if rf < RL.RISK_MIN: row["status"] = "invalid_risk_too_small"; rows.append(row); break
                            if rf > RL.RISK_MAX: row["status"] = "invalid_risk_too_large"; rows.append(row); break
                            if rf > RL.SAFETY * (1 / RL.LEV - mm): row["status"] = "excluded_near_liquidation"; rows.append(row); break
                            legs, mxp, mnp, gross, fd = sim_trade(dr, entry, rf, o, h, l, c, t, j + 1, mm, fund)
                            risk_px = entry * rf; row.update(status="ok", gross=gross, fund=fd, hold_h=(legs[-1][3] - int(t[j + 1])) / 3600, tags=">".join(tg for _, _, tg, _ in legs),
                                                             mfe_r=float(((mxp - entry) if dr == 1 else (entry - mnp)) / risk_px), mae_r=float(((entry - mnp) if dr == 1 else (mxp - entry)) / risk_px))
                            if j + 1 + 288 <= n:
                                hi72, lo72 = h[j + 1:j + 289].max(), l[j + 1:j + 289].min()
                                row["mfe72_r"] = float(((hi72 - entry) if dr == 1 else (entry - lo72)) / risk_px); row["mae72_r"] = float(((entry - lo72) if dr == 1 else (hi72 - entry)) / risk_px)
                            else: row["mfe72_r"] = row["mae72_r"] = np.nan
                            state[key] = legs[-1][3]
                            # controls: (a) same contract/direction/month, random bars; (b) random bars inside the same alert window
                            for nm, pool, nn in (("ctrl", pool_m.get(mon[j]), N_CTRL), ("ctrlw", np.arange(jlo, min(jhi, n - 4) + 1), N_CTRLW)):
                                if pool is None or len(pool) == 0: row[f"{nm}_gross"] = row[f"{nm}_fund"] = np.nan; continue
                                gs, fs_ = [], []
                                for j2 in rng.choice(pool, nn):
                                    if j2 + 2 >= n: continue
                                    lg, _a, _b, gg, ff = sim_trade(dr, o[j2 + 1], rf, o, h, l, c, t, j2 + 1, mm, fund); gs.append(gg); fs_.append(ff)
                                row[f"{nm}_gross"] = float(np.mean(gs)) if gs else np.nan; row[f"{nm}_fund"] = float(np.mean(fs_)) if fs_ else np.nan
                            rows.append(row); break
    return rows

# ---------------------------------------------------------------- driver
def load_api(sym):
    d1 = F.klines(sym, "Day1", HIST_START, E_END); d4 = F.klines(sym, "Hour4", HIST_START, E_END)
    h1 = F.klines(sym, "Min60", S_START - 400 * 3600, E_END); m15 = F.klines(sym, "Min15", S_START - 300 * 900, E_END)
    return d1, d4, h1, m15

def process(sym, det, outdir, loader, seed=0):
    t0 = time.time(); d1, d4, h1, m15 = loader(sym); meta = dict(sym=sym, d1=len(d1), d4=len(d4), h1=len(h1), m15=len(m15), taker=det["takerFeeRate"] or 0.0,
                                                             mmr=det.get("maintenanceMarginRate") or 0.005, settings=SETTINGS)
    ev_rows, pv_rows, tr_rows = [], [], []
    if len(d1) >= 400 and len(d4) >= 600 and len(h1) > 500 and len(m15) > 1000:
        T_all = {}
        for sname, (l1, _, _) in SETTINGS.items():
            T_all[sname] = dict(Day1=htf(d1, l1), Hour4=htf(d4, l1), Min60=None)
            c1 = h1.close.values; p, s = L.pmo(c1, len1=l1); T_all[sname]["Min60"] = dict(P=p, S=s)
            for k, d, tf in (("Day1", d1, "Day1"), ("Hour4", d4, "Hour4"), ("Min60", h1, "Min60")): T_all[sname][k]["ct"] = d.time.values + STEP[tf]
            for fam in FAM:
                for tf in ("Day1", "Hour4"): T_all[sname][f"al_{fam}_{tf}"] = make_alerts(T_all[sname][tf], tf, fam)
        for tf, d in (("Day1", d1), ("Hour4", d4)):
            piv = zigzag(d.high.values, d.low.values, d.close.values); mons = None
            er, pr = event_study(sym, tf, d, piv, mons, {s: T_all[s][tf] for s in SETTINGS}); ev_rows += er; pv_rows += pr
        fund = None if getattr(loader, "synthetic", False) else funding(sym, S_START - 86400, E_END + 86400); meta["funding_ok"] = fund is not None
        rng = np.random.default_rng(zlib.crc32(sym.encode()) ^ seed); tr_rows = strategy(sym, T_all, m15, meta, fund, rng)
        meta["ok"] = True
    else: meta["ok"] = False; meta["why"] = "insufficient_data"
    for nm, rws in (("events", ev_rows), ("pivots", pv_rows), ("trades", tr_rows)):
        os.makedirs(f"{outdir}/{nm}", exist_ok=True); pd.DataFrame(rws).to_csv(f"{outdir}/{nm}/{sym}.csv.gz", index=False)
    meta.update(n_events=len(ev_rows), n_pivots=len(pv_rows), n_trade_rows=len(tr_rows), seconds=round(time.time() - t0, 1))
    os.makedirs(f"{outdir}/meta", exist_ok=True); json.dump(meta, open(f"{outdir}/meta/{sym}.json", "w"), default=str); return meta

def synth_loader(seed=11):
    """offline self-test: one geometric random walk with volatility clustering, aggregated consistently to 1D/4H/1H/15m"""
    def load(sym):
        rng = np.random.default_rng(zlib.crc32(sym.encode()) ^ seed); n15 = int((E_END - HIST_START) // 900); vol = 0.0015 * np.exp(np.cumsum(rng.normal(0, 0.02, n15)) * 0.1)
        vol = np.clip(vol, 0.0004, 0.01); r = rng.standard_t(4, n15) * vol; px = 100 * np.exp(np.cumsum(r)); t = HIST_START + np.arange(n15) * 900
        o = np.r_[px[0], px[:-1]]; hh = np.maximum(o, px) * (1 + np.abs(rng.normal(0, 0.0007, n15))); ll = np.minimum(o, px) * (1 - np.abs(rng.normal(0, 0.0007, n15)))
        df = pd.DataFrame(dict(time=t, open=o, high=hh, low=ll, close=px, vol=1.0))
        def agg(step):
            k = step // 900; g = (np.arange(n15) // k); a = df.groupby(g).agg(time=("time", "first"), open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), vol=("vol", "sum")); return a.reset_index(drop=True)
        m15 = df[df.time >= S_START - 300 * 900].reset_index(drop=True); h1 = agg(3600); h1 = h1[h1.time >= S_START - 400 * 3600].reset_index(drop=True)
        return agg(86400), agg(14400), h1, m15
    load.synthetic = True
    return load

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("universe"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--budget", type=float, default=70)
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--synthetic", action="store_true"); a = ap.parse_args()
    U_ = json.load(open(a.universe)); syms = U_["primary"][:a.limit]; todo = [s for s in syms if not os.path.exists(f"{a.out}/meta/{s}.json")]
    print(f"to do {len(todo)}/{len(syms)}", flush=True); t_start = time.time(); loader = synth_loader() if a.synthetic else load_api; done = []
    def job(s):
        if time.time() - t_start > a.budget * 60: return
        try:
            m = process(s, U_["detail"][s] if s in U_["detail"] else dict(takerFeeRate=0.0002, maintenanceMarginRate=0.005), a.out, loader); done.append(s)
            print(s, "ok" if m["ok"] else "SKIP", m["n_events"], m["n_pivots"], m["n_trade_rows"], f"{m['seconds']}s ({len(done)}/{len(todo)})", flush=True)
        except Exception as ex:
            import traceback; print(s, "ERROR", type(ex).__name__, ex, traceback.format_exc()[-400:], flush=True)
    with ThreadPoolExecutor(a.threads) as ex: list(ex.map(job, todo))
    left = [s for s in syms if not os.path.exists(f"{a.out}/meta/{s}.json")]; print("ALL DONE" if not left else f"MORE ({len(left)} left)")
