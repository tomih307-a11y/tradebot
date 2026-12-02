"""CLEAN out-of-sample test of the FROZEN Crypto Hunter rules on OLDER 1H history (before 2025-06-11, never used in any previous round).
No re-selection, no parameter change. 15m data does not exist for that period, so the T15 entry cannot be tested there: model A is evaluated through its same-signal 1H entries (T0 / T2) as a proxy, and the frozen B (T0) is evaluated exactly.
Usage: OLD_DIR=/path/to/data_old python3 run_old.py"""
import glob, json, os, sys, zlib
from multiprocessing import Pool
import numpy as np
import pandas as pd
import hcommon as C
import run_hunter as R
from stats import metrics

OLD = os.environ.get("OLD_DIR", "/home/user/tradebot/export/old/data_old")
VARS = {"B": ["B_none_T0", "B_none_T2"], "A": ["A48_C1_T0", "A48_C1_T2", "A24_C1_T0", "A72_C1_T0", "A48_all_T0"]}
CTRL = {"B_none_T0": "ATR2", "B_none_T2": "ATR2", "A48_C1_T0": "ATR2", "A48_C1_T2": "ATR2", "A48_all_T0": "ATR2"}
OLDBTC = None


def load(sym):
    import csv, gzip
    with gzip.open(f"{OLD}/1h/{sym}.csv.gz", "rt") as f: rows = list(csv.reader(f))[1:]
    return np.array(rows, float)


def init():
    global OLDBTC
    a = load("BTC_USDT"); OLDBTC = (a[:, 0], a[:, 4])


def segs(a, name):
    dt = np.diff(a[:, 0]); cut = np.where(dt > 4 * 3600)[0]; s = 0; out = []
    for c in list(cut) + [len(a) - 1]:
        p = a[s:c + 1]; s = c + 1
        if len(p) >= 500: out.append((name if len(cut) == 0 else f"{name}#{len(out)+1}", p))
    return out


def work(sym):
    a = load(sym); rows, ctrls, nsig = [], [], 0
    rng = np.random.default_rng(zlib.crc32(sym.encode()))
    for name, p in segs(a, sym):
        S = C.HSeries(name, p, OLDBTC)
        ods = [od for m in (R.model_a, R.model_b) for od in m.orders(S)]
        want = set(sum(VARS.values(), []))
        s_, t_, c_ = R.process(S, None, ods, only=want, ctrl=CTRL, rng=rng, win=(0, 1e12))
        rows += t_; ctrls += c_; nsig += len(s_)
    return rows, ctrls


if __name__ == "__main__":
    syms = sorted(os.path.basename(p)[:-7] for p in glob.glob(f"{OLD}/1h/*.csv.gz"))
    with Pool(4, initializer=init) as p: res = p.map(work, syms, chunksize=2)
    tr = pd.DataFrame([r for a, _ in res for r in a]); ct = pd.DataFrame([r for _, b in res for r in b])
    tr["coin"] = tr.sym.str.split("#").str[0]; os.makedirs("results", exist_ok=True)
    tr.to_csv("results/old_trades.csv.gz", index=False); ct.to_csv("results/old_controls.csv", index=False)
    print(f"old-period coins {len(syms)} · trades {len(tr)} · controls {len(ct)} · span {pd.to_datetime(tr.t_entry.min(), unit='s'):%Y-%m-%d} → {pd.to_datetime(tr.t_entry.max(), unit='s'):%Y-%m-%d}")
