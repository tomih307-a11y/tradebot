"""Offline self-test of the batch + analysis chain on the project's local 15m/1h export (mocked network). python3 rev_selftest.py OUTROOT"""
import sys, os, re, json, gzip, csv, shutil, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev_batch as B
D = "/home/user/tradebot/export/pkg/data_export"; out = sys.argv[1]; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
syms = ["ETH_USDT", "SOL_USDT", "DOGE_USDT", "AAVE_USDT", "BTC_USDT"]; DATA = {}
for s in syms:
    a15 = np.array(list(csv.reader(gzip.open(f"{D}/15m/{s}.csv.gz", "rt")))[1:], float); a1 = np.array(list(csv.reader(gzip.open(f"{D}/1h/{s}.csv.gz", "rt")))[1:], float)
    df = pd.DataFrame({"g": (a1[:, 0] // 14400).astype(int), "t": a1[:, 0], "o": a1[:, 1], "h": a1[:, 2], "l": a1[:, 3], "c": a1[:, 4]}); ag = df.groupby("g").agg(t=("t", "first"), o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size")); ag = ag[ag.n == 4]; ag["t"] = ag.index * 14400
    DATA[s] = (a15, ag)
def mock(path, fails):
    m = re.match(r"/kline/(\w+)\?interval=(\w+)&start=(\d+)&end=(\d+)", path)
    if m:
        s, itv, x, y = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)); a15, ag = DATA[s]
        if itv == "Min15": t, o, h, l, c = a15[:, 0], a15[:, 1], a15[:, 2], a15[:, 3], a15[:, 4]
        elif itv == "Hour4": t, o, h, l, c = ag.t.values, ag.o.values, ag.h.values, ag.l.values, ag.c.values
        else: return None
        k = (t >= x) & (t < y); return dict(time=list(t[k].astype(int)), open=list(o[k]), high=list(h[k]), low=list(l[k]), close=list(c[k]))
    return None
B.get = mock; a0 = DATA["ETH_USDT"][0]; B.S_START = int(a0[0, 0]) + 30 * 86400; B.CUT2 = int(a0[-1, 0]) - 20 * 86400; B.E_END = int(a0[-1, 0]) + 900
for s in syms:
    for ph in ("dev", "final"): B.process(s, dict(takerFeeRate=0.0002, maintenanceMarginRate=0.005, createTime=0), ph, out, 0)
json.dump(dict(primary=syms, secondary=[], excluded=[], detail={}), open(f"{out}/universe.json", "w")); print("selftest data written to", out)
