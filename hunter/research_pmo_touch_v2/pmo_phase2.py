"""PMO phase-2 event study (PREREG_PMO_PHASE2.md). Per symbol: fetch 1D/4H/1H/15m (MEXC), detect 1D PMO zero-line events, measure forward moves and matched random baseline.
Usage: pmo_phase2.py OUTDIR UNIVERSE_JSON [--threads N] [--limit N] [--synthetic DIR]   (--synthetic reads SYM_<itv>.csv from DIR instead of the API: self-test only)"""
import json, os, sys, time, zlib, threading, argparse
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pmo_lib as L, pmo_fetch as F
A_, B_, K_ = 0.25, 0.08, 5
HRS = (1, 4, 24, 72); N_BASE = 5
EXP = {"approach_up": 1, "touch_up": 1, "cross_up": 1, "turn_above": 1, "approach_down": -1, "touch_down": -1, "cross_down": -1, "turn_below": -1}
_lock = threading.Lock(); _last = [0.0]; RATE = 6.0
_get0 = F.get
def get_limited(path):
    with _lock:
        w = _last[0] + 1.0 / RATE - time.time()
        if w > 0: time.sleep(w)
        _last[0] = time.time()
    return _get0(path)
F.get = get_limited

def atr14pct(d):
    h, l, c = d.high.values, d.low.values, d.close.values; pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))); a = pd.Series(tr).rolling(14).mean().values; return a / c

def measure(h1t, h1o, h1h, h1l, tc, dr):
    """forward measures from the open of the 1H bar starting at tc, signed by dr; None if data gap"""
    j = np.searchsorted(h1t, tc)
    if j >= len(h1t) or h1t[j] != tc: return None
    out = {}; en = h1o[j]
    for hr in HRS:
        k = j + hr
        out[f"r{hr}"] = dr * (h1o[k] / en - 1) if k < len(h1t) and h1t[k] == tc + hr * 3600 else np.nan
    if j + 72 <= len(h1t) and h1t[j + 71] == tc + 71 * 3600:
        hi, lo = h1h[j:j + 72], h1l[j:j + 72]
        fav = (hi / en - 1) if dr == 1 else (1 - lo / en); adv = (1 - lo / en) if dr == 1 else (hi / en - 1)
        out["mfe72"] = float(fav.max()); out["mae72"] = float(adv.max()); idx = np.where(fav >= 0.01)[0]; out["t1pct"] = float(idx[0]) if len(idx) else np.nan
    else: out["mfe72"] = out["mae72"] = out["t1pct"] = np.nan
    return out

def process(sym, outdir, loader, tf="Day1"):
    f = f"{outdir}/events/{sym}.csv.gz"
    if os.path.exists(f): return "skip"
    d1, d4, h1, m15 = loader(sym)
    meta = dict(sym=sym, d1=len(d1), d4=len(d4), h1=len(h1), m15=len(m15))
    rows = []
    # event series = Day1 (default) or Hour4; "ctx" series = the next higher timeframe (4H for Day1 study, 1D for Hour4 study)
    E_, STEP_, C_, CSTEP_ = (d1, 86400, d4, 14400) if tf == "Day1" else (d4, 14400, d1, 86400)
    if len(E_) >= 400 and len(h1) > 500 and len(C_) > 100:
        atrp = atr14pct(E_); p1, s1 = L.pmo(E_.close.values); p4, s4 = L.pmo(C_.close.values)
        ev = L.detect_events(p1, A_, B_, K_); rng = np.random.default_rng(zlib.crc32(sym.encode()))
        h1t, h1o, h1h, h1l = h1.time.values, h1.open.values, h1.high.values, h1.low.values
        m15t, m15o = (m15.time.values, m15.open.values) if len(m15) else (np.array([]), np.array([]))
        d1t = E_.time.values; mon = pd.to_datetime(d1t, unit="s").strftime("%Y-%m").values; t4c = C_.time.values + CSTEP_
        for e in ev:
            i = e["i"]; tc = int(d1t[i] + STEP_); dr = EXP[e["type"]]; ms = measure(h1t, h1o, h1h, h1l, tc, dr)
            if ms is None: continue
            row = dict(sym=sym, type=e["type"], dir=dr, tc=tc, atrp=float(atrp[i]), z=0.0)
            m = np.searchsorted(t4c, tc, side="right") - 1
            row["p4pos"] = bool(p4[m] > 0) if m >= 3 and not np.isnan(p4[m]) else None; row["p4up"] = bool(p4[m] > p4[m - 3]) if m >= 3 and not np.isnan(p4[m]) else None
            row.update(ms)
            # 15m horizon
            j = np.searchsorted(m15t, tc) if len(m15t) else 0
            row["r15m"] = dr * (m15o[j + 1] / m15o[j] - 1) if len(m15t) and j + 1 < len(m15t) and m15t[j] == tc and m15t[j + 1] == tc + 900 else np.nan
            # baseline: same contract & month, other daily closes (bar index >=150 and not the event bar), same direction
            pool = np.where((mon == mon[i]) & (np.arange(len(d1t)) >= 150) & (np.arange(len(d1t)) != i) & (np.arange(len(d1t)) < len(d1t) - 4))[0]
            acc = {k: [] for k in ("r1", "r4", "r24", "r72", "mfe72", "mae72", "t1pct", "r15m")}
            if len(pool):
                for jb in rng.choice(pool, N_BASE):
                    tb = int(d1t[jb] + STEP_); mb = measure(h1t, h1o, h1h, h1l, tb, dr)
                    if mb is None: continue
                    for k_ in ("r1", "r4", "r24", "r72", "mfe72", "mae72", "t1pct"): acc[k_].append(mb[k_])
                    if len(m15t):
                        jj = np.searchsorted(m15t, tb); acc["r15m"].append(dr * (m15o[jj + 1] / m15o[jj] - 1) if jj + 1 < len(m15t) and m15t[jj] == tb and m15t[jj + 1] == tb + 900 else np.nan)
            for k_, v in acc.items(): row["b_" + k_] = float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else np.nan
            rows.append(row)
    os.makedirs(f"{outdir}/events", exist_ok=True); pd.DataFrame(rows).to_csv(f, index=False); json.dump(meta | dict(events=len(rows)), open(f"{outdir}/events/{sym}.json", "w"))
    return f"{len(rows)} events"

def api_loader(sym):  # tf-independent: all four series are always fetched
    now = int(time.time()) // 86400 * 86400
    d1 = F.klines(sym, "Day1", now - 6 * 365 * 86400, now); d4 = F.klines(sym, "Hour4", now - 6 * 365 * 86400, now); h1 = F.klines(sym, "Min60", now - 6 * 365 * 86400, now); m15 = F.klines(sym, "Min15", now - 365 * 86400, now)
    return d1, d4, h1, m15

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("universe"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--limit", type=int); ap.add_argument("--synthetic"); ap.add_argument("--budget", type=float, default=300); ap.add_argument("--tf", default="Day1", choices=["Day1", "Hour4"])
    a = ap.parse_args(); U = json.load(open(a.universe))["primary"][:a.limit]; t0 = time.time()
    if a.synthetic:
        loader = lambda s: tuple(pd.read_csv(f"{a.synthetic}/{s}_{i}.csv") for i in ("Day1", "Hour4", "Min60", "Min15"))
    else: loader = api_loader
    def job(s):
        if time.time() - t0 > a.budget * 60: return
        try: print(s, process(s, a.out, loader, a.tf), f"{time.time()-t0:.0f}s", flush=True)
        except Exception as ex: print(s, "ERROR", type(ex).__name__, ex, flush=True)
    with ThreadPoolExecutor(a.threads) as ex: list(ex.map(job, U))
    left = [s for s in U if not os.path.exists(f"{a.out}/events/{s}.csv.gz")]; print("left", len(left)); print("ALL DONE" if not left else "MORE")
