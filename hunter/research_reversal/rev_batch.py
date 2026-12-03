"""Resumable batch runner (GitHub runner): fetch MEXC futures data (4H, 15m, 5m, funding) for the pre-registered universe and compute all candidate signals + simulated outcomes + matched random controls.
Usage: python3 rev_batch.py --phase dev|final [--universe primary|secondary] --out DIR --budget MINUTES
Phase dev  : data < 2026-09-23 only (signals [2025-12-08, 2026-09-22)); phase final: data from 2026-09-23 (signals [2026-09-23, 2026-12-02)).  Each finished contract is stored; reruns skip finished ones."""
import argparse, datetime as dt, json, os, sys, threading, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev_lib as R

BASE = "https://contract.mexc.com/api/v1/contract"
U = lambda y, m, d: int(dt.datetime(y, m, d, tzinfo=dt.timezone.utc).timestamp())
E_END = U(2026, 12, 3); S_START = E_END - 360 * 86400; CUT1 = S_START + 216 * 86400; CUT2 = S_START + 288 * 86400
NONCRYPTO = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
_lock = threading.Lock(); _last = [0.0]; RATE = float(os.environ.get("REV_RATE", "5"))


def get(path, fails):
    for r in range(7):
        with _lock:
            w = _last[0] + 1.0 / RATE - time.time()
            if w > 0: time.sleep(w)
            _last[0] = time.time()
        try: return json.load(urllib.request.urlopen(urllib.request.Request(BASE + path, headers={"User-Agent": "Mozilla/5.0"}), timeout=60))["data"]
        except Exception: time.sleep(min(30, 1.5 * 2 ** r))
    fails[0] += 1; return None


def klines(sym, itv, step, a, b, fails):
    out = {}; x = a
    while x < b:
        y = min(x + step * 1500, b); d = get(f"/kline/{sym}?interval={itv}&start={x}&end={y}", fails)
        if d and d.get("time"):
            for i, tt in enumerate(d["time"]):
                if tt + step <= b: out[int(tt)] = (d["open"][i], d["high"][i], d["low"][i], d["close"][i])
        x = y
    ks = sorted(out); arr = np.array([out[k] for k in ks], float) if ks else np.zeros((0, 4))
    return np.array(ks, np.int64), arr


def funding(sym, a, b, fails):
    rows = []; page = 1
    while True:
        d = get(f"/funding_rate/history?symbol={sym}&page_num={page}&page_size=100", fails)
        if not d or not d.get("resultList"): break
        for x in d["resultList"]: rows.append((x["settleTime"] / 1000.0, x["fundingRate"]))
        if min(x["settleTime"] / 1000.0 for x in d["resultList"]) < a or page >= d.get("totalPage", 1): break
        page += 1
    rows = sorted(set(r for r in rows if a <= r[0] <= b))
    if not rows: return None
    ts = np.array([r[0] for r in rows]); return ts, np.insert(np.cumsum([r[1] for r in rows]), 0, 0.0)


FWD_START = E_END  # PREREG_REVERSAL_TREND4H: forward window starts at 2026-12-03 00:00 UTC
FWD = {"start": FWD_START, "end": None}


def process(sym, det, phase, outdir, rng_seed):
    fails = [0]; t0 = time.time()
    if phase == "dev": t_lo, t_hi, data_end = S_START, CUT2 - 86400, CUT2
    elif phase == "fwd":
        data_end = FWD["end"] or int(time.time()) // 900 * 900; t_lo, t_hi = FWD["start"], data_end - 86400
    else: t_lo, t_hi, data_end = CUT2, E_END - 86400, E_END
    meta = dict(sym=sym, phase=phase, taker=det["takerFeeRate"], mmr=det.get("maintenanceMarginRate") or 0.005, mmr_missing=not det.get("maintenanceMarginRate"), listed=det.get("createTime"))
    t4, a4 = klines(sym, "Hour4", R.H4, t_lo - 60 * 86400, data_end, fails)
    v4 = R.four_h_context(t4, a4[:, 0], a4[:, 1], a4[:, 2], a4[:, 3]) if len(t4) > 60 else None
    fund = funding(sym, t_lo - 86400, data_end + 86400, fails); meta["funding_ok"] = fund is not None; meta["h4_bars"] = int(len(t4))
    for tf, itv in ((("Min15", "Min15"),) if phase == "fwd" else (("Min15", "Min15"), ("Min5", "Min5"))):
        step = R.STEP[tf]; t, a = klines(sym, itv, step, t_lo - R.WARM_BARS * step, data_end, fails)
        meta[f"{tf}_bars"] = int(len(t)); meta[f"{tf}_first"] = int(t[0]) if len(t) else None; meta[f"{tf}_last"] = int(t[-1]) if len(t) else None
        rows = []; rng = np.random.default_rng(zlib.crc32(f"{sym}{tf}{phase}".encode()) ^ rng_seed); nseg = 0
        if len(t) > 400 and v4 is not None:
            for s, e in R.segments(t, step):
                nseg += 1; rows += R.build_rows(sym, tf, t[s:e], a[s:e, 0], a[s:e, 1], a[s:e, 2], a[s:e, 3], v4, fund, meta, t_lo, t_hi, rng)
        meta[f"{tf}_segments"] = nseg; meta[f"{tf}_signals"] = len(rows)
        os.makedirs(f"{outdir}/{phase}/{tf}", exist_ok=True); pd.DataFrame(rows).to_csv(f"{outdir}/{phase}/{tf}/{sym}.csv.gz", index=False)
    meta["failed_requests"] = fails[0]; meta["seconds"] = round(time.time() - t0, 1); meta["ok"] = fails[0] == 0
    os.makedirs(f"{outdir}/{phase}/meta", exist_ok=True); json.dump(meta, open(f"{outdir}/{phase}/meta/{sym}.json", "w"))
    return meta


def universe(outdir):
    p = f"{outdir}/universe.json"
    if os.path.exists(p): return json.load(open(p))
    f = []; det = {x["symbol"]: x for x in get("/detail", f)}; tk = {x["symbol"]: x for x in get("/ticker", f)}; prim, sec, exc = [], [], []
    for s, d in sorted(det.items()):
        if not s.endswith("_USDT"): continue
        am = float((tk.get(s) or {}).get("amount24") or 0)
        if d.get("state") != 0: exc.append((s, "state!=0")); continue
        if d.get("apiAllowed") is not True: exc.append((s, "apiAllowed=False")); continue
        if s[:-5] in NONCRYPTO or s[:-5].endswith("STOCK"): exc.append((s, "non-crypto (equity/ETF perp)")); continue
        if am >= 300_000: prim.append(s)
        elif am >= 100_000: sec.append(s)
        else: exc.append((s, f"turnover<100k ({am:.0f})"))
    u = dict(built_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), primary=prim, secondary=sec, excluded=exc, detail={s: dict(takerFeeRate=det[s]["takerFeeRate"], maintenanceMarginRate=det[s].get("maintenanceMarginRate"), createTime=det[s].get("createTime")) for s in prim + sec})
    os.makedirs(outdir, exist_ok=True); json.dump(u, open(p, "w")); return u


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", required=True); ap.add_argument("--universe", default="primary"); ap.add_argument("--out", default="rev_out"); ap.add_argument("--budget", type=float, default=40); ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--fwd-start", type=int, default=None, help="TEST ONLY: override forward window start (epoch s)"); ap.add_argument("--fwd-end", type=int, default=None, help="TEST ONLY: override window end"); ap.add_argument("--limit", type=int, default=None, help="TEST ONLY: first N contracts")
    a = ap.parse_args(); U_ = universe(a.out); todo = []
    if a.fwd_start: FWD["start"] = a.fwd_start
    if a.fwd_end: FWD["end"] = a.fwd_end
    for s in U_[a.universe][:a.limit]:
        m = f"{a.out}/{a.phase}/meta/{s}.json"
        if os.path.exists(m) and a.phase != "fwd":  # fwd is recomputed from scratch every run (window grows)
            j = json.load(open(m))
            if j.get("ok") or j.get("attempts", 1) >= 3: continue
        todo.append(s)
    print(f"universe {a.universe}: {len(U_[a.universe])} contracts · to do {len(todo)}", flush=True)
    t_start = time.time(); done = []
    def job(s):
        if time.time() - t_start > a.budget * 60: return None
        d = dict(U_["detail"][s]); d["takerFeeRate"] = d["takerFeeRate"] or 0.0
        pm0 = f"{a.out}/{a.phase}/meta/{s}.json"; prior_attempts = lambda p: (json.load(open(pm0)).get("attempts", 0) if os.path.exists(pm0) else 0)
        try:
            m = process(s, d, a.phase, a.out, 0)
            pm = f"{a.out}/{a.phase}/meta/{s}.json"; m["attempts"] = prior_attempts(pm) + 1; json.dump(m, open(pm, "w")); done.append(s)
            print(f"{s} ok={m['ok']} 15m={m['Min15_signals']} 5m={m['Min5_signals']} {m['seconds']}s ({len(done)}/{len(todo)})", flush=True); return m
        except Exception as ex:
            print(f"{s} ERROR {type(ex).__name__} {ex}", flush=True); return None
    with ThreadPoolExecutor(a.threads) as ex: list(ex.map(job, todo))
    left = [s for s in U_[a.universe] if not os.path.exists(f"{a.out}/{a.phase}/meta/{s}.json")]
    print(f"finished batch: done {len(done)} · left {len(left)}"); print("ALL DONE" if not left else "MORE")
