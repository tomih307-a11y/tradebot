"""Unit + look-ahead tests for the Crypto Hunter research code (all must pass before the config is frozen).
T1 future-scramble: every bar AFTER a cut bar c is replaced by noise; all A/B orders with t_dec <= c must be identical.   T2 prefix: data truncated at c reproduces orders and simulated trades for t_dec <= c-250.
T3 execution: stop-first, gap exit at the open, trailing stop updates after the bar, time stop, 15m confirmation (entry at the NEXT 15m open, cancel on a close below W), next-open market fill, chase guard.
T4 costs: API fee schedule, slippage only on market sides, funding scaling."""
import sys
import numpy as np
import hcommon as C, model_a, model_b

rng = np.random.default_rng(77); BTC = C.load_btc()


def keyset(S, upto):
    ks = set()
    for m in (model_a, model_b):
        for od in m.orders(S):
            if od["t_dec"] <= upto: ks.add((od["variant"], od["t_dec"], od["kind"], round(od.get("limit", 0.0), 9), round(od["stop"], 9), round(od["level"], 9)))
    return ks


def noise_after(a, c):
    c = c + 1; b = a.copy(); n = len(b) - c
    p = b[c - 1, 4] * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    b[c:, 1] = p * (1 + rng.normal(0, 0.003, n)); b[c:, 4] = p; b[c:, 2] = np.maximum(b[c:, 1], b[c:, 4]) * 1.002; b[c:, 3] = np.minimum(b[c:, 1], b[c:, 4]) * 0.998; b[c:, 5] = rng.uniform(1, 1e4, n)
    return b


f1 = f2 = tot = ntr = 0
for nm in ["AAVE_USDT", "ADA_USDT", "DOGE_USDT", "ENA_USDT", "ETH_USDT"]:
    a = max(C.segments(nm), key=lambda x: len(x[1]))[1]
    for c in rng.integers(1500, len(a) - 600, size=8):
        full = C.HSeries("f", a, BTC); alt = C.HSeries("n", noise_after(a, int(c)), BTC)
        k1, k2 = keyset(full, int(c)), keyset(alt, int(c)); tot += len(k1)
        if k1 != k2: f1 += 1; print("T1 FAIL", nm, c, len(k1 ^ k2), list(k1 ^ k2)[:2])
    for c in rng.integers(1500, len(a) - 300, size=3):
        full = C.HSeries("f", a, BTC); pre = C.HSeries("p", a[:int(c)], BTC); lim = int(c) - 250
        kf = lambda od: (od["variant"], od["t_dec"], round(od.get("limit", 0.0), 9), round(od["stop"], 9), round(od["level"], 9))
        o1 = {kf(od): od for m in (model_a, model_b) for od in m.orders(full) if od["t_dec"] <= lim and od["kind"] != "confirm15"}
        o2 = {kf(od): od for m in (model_a, model_b) for od in m.orders(pre) if od["t_dec"] <= lim and od["kind"] != "confirm15"}
        if set(o1) != set(o2): f2 += 1; print("T2 order mismatch", nm, c, len(set(o1) ^ set(o2)))
        for k, od in o1.items():
            if k in o2:
                s1, t1 = C.evaluate2(full, None, od); s2, t2 = C.evaluate2(pre, None, o2[k])
                if set(t1) != set(t2) or any(abs(t1[x]["R"] - t2[x]["R"]) > 1e-9 for x in t1): f2 += 1; print("T2 trade mismatch", nm, k[:2])
                ntr += len(t1)
print(f"T1 future-scramble: orders compared {tot}, failures {f1}"); print(f"T2 prefix: trades compared {ntr}, failures {f2}")

# T3 execution unit tests
n = 60; a = np.zeros((n, 6)); a[:, 0] = 1.7e9 + np.arange(n) * 3600
for i in range(n): a[i, 1:5] = [100.0, 100.1, 99.9, 100.0]; a[i, 5] = 100
def mk(mod):
    b = a.copy(); mod(b); return C.HSeries("t", b, None)
ok = {}
S = mk(lambda b: (b.__setitem__((12, 2), 112.0), b.__setitem__((12, 3), 94.0)))
px, why, k, *_ = C.run_exit(S, 10, 100.0, 95.0, 110.0, 48, "fixed"); ok["stop_first_in_bar"] = (why == "S" and px == 95.0 and k == 12)
def gap(b): b[12, 1:5] = [90.0, 91.0, 89.0, 90.0]
S = mk(gap); px, why, k, *_ = C.run_exit(S, 10, 100.0, 95.0, 110.0, 48, "fixed"); ok["gap_exit_at_open"] = (why == "G" and px == 90.0)
def trail(b):
    for i in range(11, 16): b[i, 2] = 101.0 + (i - 11) * 2; b[i, 4] = b[i, 2] - 0.2; b[i, 3] = b[i, 2] - 0.5; b[i, 1] = b[i, 2] - 0.3     # rising highs
    b[16, 1] = 108.0; b[16, 3] = 100.0
S = mk(trail); px, why, k, *_ = C.run_exit(S, 10, 100.0, 95.0, None, 48, "trail", atr=1.0); ok["trailing_updates_after_bar"] = (why == "S" and k == 16 and px > 95.0)
def slow(b): pass
S = mk(slow); px, why, k, *_ = C.run_exit(S, 10, 100.0, 95.0, 110.0, 48, "time", ts_bars=12); ok["time_stop"] = (why == "TS" and k == 21)
od = dict(model="X", variant="v", t_dec=10, kind="market", level=100.0, W=95.0, stop=94.8, feat={})
fl, w = C.fill(S, od); ok["market_next_open"] = fl is not None and fl[0] == 11 and fl[1] == 100.0
S2 = mk(lambda b: b.__setitem__((11, 1), 103.0)); fl, w = C.fill(S2, od); ok["chase_guard"] = fl is None and w == "chase"
# 15m confirmation: 1H signal bar 10 closes at T[10]+3600; 15m bars start there; the 3rd 15m bar closes above ref_high -> entry at the open of the 4th
T15 = a[10, 0] + 3600 + np.arange(40) * 900
a15 = np.zeros((40, 6)); a15[:, 0] = T15
for i in range(40): a15[i, 1:5] = [100.0, 100.1, 99.9, 100.0]; a15[i, 5] = 10
a15[2, 4] = 101.0; a15[2, 2] = 101.1; a15[3, 1] = 100.8
S15_ = C.S15(a15); S = mk(lambda b: None)
odc = dict(model="X", variant="v", t_dec=10, kind="confirm15", level=100.0, W=95.0, stop=94.8, ref_high=100.5, cancel_px=96.0, feat={})
fl, w = C.fill2(S, S15_, odc); ok["confirm15_entry_next_15m_open"] = fl is not None and fl[1] == 3 and fl[2] == 100.8 and fl[3] == "market"
a15b = a15.copy(); a15b[1, 4] = 95.0; fl, w = C.fill2(S, C.S15(a15b), odc); ok["confirm15_cancel_below_W"] = fl is None and w == "cancelled"
# T4 costs
c1, c2 = C.costs2("market", 8, 3600), C.costs2("limit", 8, 3600)
ok["fee_market_0.04"] = abs(c1["fee"] - 0.04) < 1e-9 and abs(c2["fee"] - 0.02) < 1e-9
ok["slip_market_0.10_limit_0.05"] = abs(c1["slip"] - 0.10) < 1e-9 and abs(c2["slip"] - 0.05) < 1e-9
ok["funding_0.01_per_8h"] = abs(c1["fund"] - 0.01) < 1e-9 and abs(C.costs2("market", 32, 900)["fund"] - 0.01) < 1e-9
print("T3/T4:", ok)
allok = f1 == 0 and f2 == 0 and all(ok.values()); print("ALL TESTS PASSED" if allok else "TESTS FAILED"); sys.exit(0 if allok else 1)
