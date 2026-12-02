"""Look-ahead / execution tests (must all pass BEFORE the config is frozen).
T1  future-scramble test: for random cut points c, replace EVERY bar after c by noise; every order with t_dec <= c must be identical (same variant, decision bar, kind, limit, stop, level, W).
    (a rule that peeks even 1 bar ahead of its decision bar fails this test)
T2  prefix test: orders computed on data truncated at c equal the full-data orders for t_dec <= c-200, and their simulated trade R values match.
T3  execution unit tests: stop-first when stop and target are inside one bar; a bar that OPENS below the stop exits at the open (gap); funding/cost arithmetic; market fill at the next open.
T4  pivot knowledge: a pivot at j is never used by a decision at bar i < j+3 (checked by the helper contracts)."""
import sys
import numpy as np
import common as C
import model_d, model_e, model_f, model_g, model_h, model_timing, model_baseline

MODS = (model_d, model_e, model_f, model_g, model_h, model_timing, model_baseline)
rng = np.random.default_rng(2026)


def keyset(S, upto):
    ks = set()
    for m in MODS:
        for od in m.orders(S):
            if od["t_dec"] <= upto:
                ks.add((od["model"], od["variant"], od["t_dec"], od["kind"], round(od.get("limit", 0.0), 9), round(od["stop"], 9), round(od["level"], 9), round(od["W"], 9)))
    return ks


def noise_after(a, c):
    c = c + 1                                        # bars 0..c are kept (bar c is the decision bar); everything AFTER it is replaced by noise
    b = a.copy(); n = len(b) - c
    p = b[c - 1, 4] * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    b[c:, 1] = p * (1 + rng.normal(0, 0.003, n)); b[c:, 4] = p; b[c:, 2] = np.maximum(b[c:, 1], b[c:, 4]) * 1.002; b[c:, 3] = np.minimum(b[c:, 1], b[c:, 4]) * 0.998; b[c:, 5] = rng.uniform(1, 1e4, n)
    return b


fails = 0
names = ["AAVE_USDT", "ADA_USDT", "EVAA_USDT", "DOGE_USDT", "ENA_USDT"]
tot_orders = 0
for nm in names:
    seg = max(C.segments(nm), key=lambda x: len(x[1])); a = seg[1]
    for c in rng.integers(1500, len(a) - 600, size=8):
        full = C.Series("f", a); alt = C.Series("n", noise_after(a, int(c)))
        k1, k2 = keyset(full, int(c)), keyset(alt, int(c)); tot_orders += len(k1)
        if k1 != k2:
            fails += 1; print("T1 FAIL", nm, c, "only-full", len(k1 - k2), "only-alt", len(k2 - k1), list(k1 ^ k2)[:2])
print(f"T1 future-scramble: {len(names)*8} cuts, {tot_orders} orders compared, failures {fails}")

f2 = 0; n_tr = 0
for nm in names[:3]:
    seg = max(C.segments(nm), key=lambda x: len(x[1])); a = seg[1]
    for c in rng.integers(1500, len(a) - 300, size=4):
        full = C.Series("f", a); pre = C.Series("p", a[:int(c)])
        lim = int(c) - 250
        k1, k2 = keyset(full, lim), keyset(pre, lim)
        if k1 != k2: f2 += 1; print("T2 order mismatch", nm, c, len(k1 ^ k2))
        kf = lambda od: (od["model"], od["variant"], od["t_dec"], round(od.get("limit", 0.0), 9), round(od["stop"], 9), round(od["level"], 9))
        d_pre = {kf(od): od for m in MODS for od in m.orders(pre) if od["t_dec"] <= lim}
        for m in MODS:
            for od in m.orders(full):
                if od["t_dec"] <= lim and kf(od) in d_pre:
                    s1, t1 = C.evaluate(full, od); s2, t2 = C.evaluate(pre, d_pre[kf(od)])
                    if set(t1) != set(t2) or any(abs(t1[x]["R"] - t2[x]["R"]) > 1e-9 for x in t1): f2 += 1; print("T2 trade mismatch", nm, od["variant"], od["t_dec"])
                    n_tr += len(t1)
print(f"T2 prefix: trades compared {n_tr}, failures {f2}")

# T3 execution unit tests on a synthetic series
n = 40; a = np.zeros((n, 6)); a[:, 0] = 1.7e9 + np.arange(n) * 900
base = 100.0
for i in range(n): a[i, 1:5] = [base, base * 1.001, base * 0.999, base]; a[i, 5] = 100
S = C.Series("syn", a)
# stop-first inside one bar: bar 12 spans stop and target
a2 = a.copy(); a2[12, 2] = 112.0; a2[12, 3] = 94.0
S2 = C.Series("syn2", a2); px, why, k = C._run(S2, 10, 100.0, 95.0, 110.0, 96)
ok3a = (why == "S" and abs(px - 95.0) < 1e-9 and k == 12)
# gap through the stop: bar 12 opens at 90 (< stop 95) -> exits at the open
a3 = a.copy(); a3[12, 1] = 90.0; a3[12, 2] = 91.0; a3[12, 3] = 89.0; a3[12, 4] = 90.0
S3 = C.Series("syn3", a3); px, why, k = C._run(S3, 10, 100.0, 95.0, 110.0, 96)
ok3b = (why == "G" and abs(px - 90.0) < 1e-9)
# market fill at next open, chase guard
od = dict(model="X", variant="v", t_dec=10, kind="market", level=100.0, W=95.0, stop=94.8, feat={})
fl, why = C.fill(S, od); ok3c = fl is not None and fl[0] == 11 and fl[1] == a[11, 1]
a4 = a.copy(); a4[11, 1] = 103.0; S4 = C.Series("syn4", a4); fl, why = C.fill(S4, od); ok3d = (fl is None and why == "chase")
# limit fill: placed after bar 10, bar 13 trades down to the limit; a cancel trigger (close below) before touching cancels the order
a5 = a.copy(); a5[13, 3] = 98.0; S5 = C.Series("syn5", a5)
odl = dict(model="X", variant="v", t_dec=10, kind="limit", level=100.0, W=95.0, stop=94.8, limit=98.5, valid_until=30, cancel_px=96.0, feat={})
fl, why = C.fill(S5, odl); ok3e = fl is not None and fl[0] == 13 and abs(fl[1] - 98.5) < 1e-9
# costs: market vs limit entry, funding 0.01% per 8h  (32 bars = 8h)
c1 = C.costs(1.0, "market", 32); c2 = C.costs(1.0, "limit", 32)
bars8h = int(8 * 3600 / C.CFG["STEP"]); c1 = C.costs(1.0, "market", bars8h); c2 = C.costs(1.0, "limit", bars8h)
ok3f = abs(c1["slip"] - 0.2) < 1e-9 and abs(c2["slip"] - 0.1) < 1e-9 and abs(c1["fund"] - 0.01) < 1e-9 and abs(c1["fee"] - 0.16) < 1e-9
t3 = dict(stop_first=ok3a, gap_exit_at_open=ok3b, market_next_open=ok3c, chase_guard=ok3d, limit_fill=ok3e, costs=ok3f)
print("T3 execution:", t3)
# T4: pivot knowledge contract
seg = max(C.segments("AAVE_USDT"), key=lambda x: len(x[1])); Sx = C.Series("x", seg[1]); bad = 0
for i in range(200, Sx.n - 5, 7):
    p = Sx.known_pl(i); q = Sx.known_ph(i)
    if p >= 0 and Sx.pl[p] > i - 3: bad += 1
    if q >= 0 and Sx.ph[q] > i - 3: bad += 1
    tp = Sx.bsl(i, Sx.C[i])
print("T4 pivot knowledge violations:", bad)
allok = fails == 0 and f2 == 0 and all(t3.values()) and bad == 0
print("ALL TESTS PASSED" if allok else "TESTS FAILED"); sys.exit(0 if allok else 1)
