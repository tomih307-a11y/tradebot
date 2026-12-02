"""Model H — Liquidity Compression.  Pool P1 event. Compression measured on the 12 bars BEFORE the sweep starts (bar s): range12 = (max high - min low)/ATR14[s-1]; compressed range = range12 <= the 30th percentile of
the same coin's range12 over the previous 200 bars; volume decline = mean volume of the 12 bars before s <= 0.8 x mean volume of the 36 bars before those.  comp = both.
Entries: T0 market at the next open after the reclaim close; T1 market after the first close above the reclaim bar's high (<=6 bars).  H_comp_* = compressed events; H_non_* = the same entries on NON-compressed events (comparison group, not selectable)."""
import numpy as np
from common import CFG, p1_events


def orders(S):
    out = []
    for ev in p1_events(S):
        s, rb, W = ev["s"], ev["rb"], ev["W"]; stop = W * (1 - CFG["STOP_BUF"])
        if s < 260: continue
        hist = S.r12[s - 200:s]; hist = hist[~np.isnan(hist)]
        if len(hist) < 100 or np.isnan(S.r12[s]): continue
        comp_r = bool(S.r12[s] <= np.percentile(hist, CFG["COMP_Q"]))
        v_now, v_prev = S.V[s - 12:s].mean(), S.V[s - 48:s - 12].mean()
        comp_v = bool(v_prev > 0 and v_now <= CFG["COMP_VOL"] * v_prev); comp = comp_r and comp_v
        pre = "H_comp" if comp else "H_non"
        feat = dict(ev=f"{S.name}:{s}", depth=ev["depth"], clv=ev["clv"], vr=ev["vr"], range12=float(S.r12[s]), comp_r=comp_r, comp_v=comp_v, comp=comp)
        base = dict(model="H", level=ev["level"], W=W, stop=stop, feat=feat)
        out.append(dict(base, variant=pre + "_T0", t_dec=rb, kind="market"))
        k = next((k for k in range(rb + 1, min(S.n - 2, rb + 7)) if S.C[k] > S.H[rb]), None)
        if k is not None: out.append(dict(base, variant=pre + "_T1", t_dec=k, kind="market"))
    return out
