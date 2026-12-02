"""Baselines A, B, C (round-1 definitions, re-implemented in the round-2 execution/cost framework so the comparison is like-for-like; the original files are untouched).
A: sweep (P1) + bullish CHoCH (close above the last lower high within 30 bars; invalid after a close < W) -> market at the next open. Stop W-0.2%.
B: CHoCH (first close above a LOWER high, prior swing lows not rising) + displacement (bullish body>=1.5 ATR, close in top 40%, within 5 bars) + bullish FVG in the last 6 bars -> limit at FVG top, 24 bars,
   cancelled by a close < last confirmed swing low; stop = that swing low -0.2%.
C: A + pullback (>=30% of the impulse, higher low above W) + BOS (close above the impulse high) -> limit at the broken level*1.001 within 48 bars; stop = pullback low -0.2%; cancelled by a close < pullback low."""
import numpy as np
from common import CFG, p1_events


def orders(S):
    out = []
    for ev in p1_events(S):
        rb, W, LH = ev["rb"], ev["W"], ev["LH"]; stop = W * (1 - CFG["STOP_BUF"])
        choch = None
        for k in range(rb, min(S.n - 2, rb + 30)):
            if S.C[k] < W * 0.999: break
            if S.C[k] > LH: choch = k; break
        if choch is None: continue
        feat = dict(ev=f"{S.name}:{ev['s']}", depth=ev["depth"], clv=ev["clv"], vr=ev["vr"])
        out.append(dict(model="A", variant="A", t_dec=choch, kind="market", level=LH, W=W, stop=stop, feat=feat))
        IH, pb, pbIH, HL, bos = S.H[rb:choch + 1].max(), False, None, None, None
        for k in range(choch + 1, min(S.n - 2, choch + 61)):
            if S.L[k] < W * 0.999 or S.C[k] < W: break
            if not pb:
                IH = max(IH, S.H[k])
                if S.L[k] <= IH - 0.3 * (IH - W): pb, pbIH, HL = True, IH, S.L[k]
            else:
                HL = min(HL, S.L[k])
                if S.C[k] > pbIH and HL > W: bos = k; break
        if bos is not None:
            stp = HL * (1 - CFG["STOP_BUF"])
            out.append(dict(model="C", variant="C", t_dec=bos, kind="limit", level=pbIH, W=HL, stop=stp, limit=pbIH * 1.001, valid_until=bos + 48, cancel_px=HL * 0.998, feat=feat))
    # model B (independent of sweeps)
    for i in range(60, S.n - 3):
        q, r_ = S.known_ph(i), S.known_pl(i)
        if q < 1 or r_ < 1: continue
        if not (S.H[S.ph[q]] < S.H[S.ph[q - 1]] and S.L[S.pl[r_]] <= S.L[S.pl[r_ - 1]] * 1.003 and S.C[i] > S.H[S.ph[q]] and S.C[i - 1] <= S.H[S.ph[q]]): continue
        disp = any((S.C[k] - S.O[k]) >= CFG["DISP_ATR"] * S.atr[k] and S.C[k] >= S.L[k] + CFG["DISP_CLOSE_TOP"] * (S.H[k] - S.L[k]) for k in range(i - 4, i + 1) if not np.isnan(S.atr[k]))
        fvg = next((S.L[k + 1] for k in range(i - 1, i - 7, -1) if S.L[k + 1] > S.H[k - 1] and S.C[k] > S.O[k]), None)
        if not disp or fvg is None: continue
        sw = S.L[S.pl[r_]]
        if fvg > sw * (1 + CFG["STOP_BUF"]):
            out.append(dict(model="B", variant="B", t_dec=i, kind="limit", level=S.H[S.ph[q]], W=sw, stop=sw * (1 - CFG["STOP_BUF"]), limit=fvg, valid_until=i + 24, cancel_px=sw, feat=dict(ev=f"{S.name}:B{i}")))
    return out
