"""Fetch MEXC futures klines (independent small client). Usage: pmo_fetch.py OUTDIR SYM1 SYM2 ... ; writes OUTDIR/<SYM>_<itv>.csv (time open high low close vol) and OUTDIR/depth.json"""
import json, os, sys, time, urllib.request
import numpy as np, pandas as pd
BASE = "https://contract.mexc.com/api/v1/contract"; STEP = dict(Min15=900, Min60=3600, Hour4=14400, Day1=86400)
def get(path):
    for r in range(7):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(BASE + path, headers={"User-Agent": "Mozilla/5.0"}), timeout=60))["data"]
        except Exception: time.sleep(min(30, 1.5 * 2 ** r))
    return None
def klines(sym, itv, a, b):
    out = {}; x = a; st = STEP[itv]
    while x < b:
        y = min(x + st * 1500, b); d = get(f"/kline/{sym}?interval={itv}&start={x}&end={y}")
        if d and d.get("time"):
            for i, t in enumerate(d["time"]):
                if t + st <= b: out[int(t)] = (d["open"][i], d["high"][i], d["low"][i], d["close"][i], d["vol"][i])
        x = y; time.sleep(0.25)
    ks = sorted(out); return pd.DataFrame([(k,) + out[k] for k in ks], columns=["time", "open", "high", "low", "close", "vol"])
if __name__ == "__main__":
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True); now = int(time.time()) // 86400 * 86400; depth = {}
    for sym in sys.argv[2:]:
        for itv in STEP:
            start = now - 365 * 86400 * (1 if itv == "Min15" else 6)  # ask far back; API returns what exists
            d = klines(sym, itv, start, now); d.to_csv(f"{outdir}/{sym}_{itv}.csv", index=False)
            depth[f"{sym}_{itv}"] = dict(bars=len(d), first=int(d.time.iloc[0]) if len(d) else None, last=int(d.time.iloc[-1]) if len(d) else None,
                                         first_utc=time.strftime("%Y-%m-%d %H:%M", time.gmtime(int(d.time.iloc[0]))) if len(d) else None,
                                         open_time_mod_step=int(d.time.iloc[0] % STEP[itv]) if len(d) else None)
            print(sym, itv, depth[f"{sym}_{itv}"], flush=True)
    json.dump(depth, open(f"{outdir}/depth.json", "w"), indent=1)
