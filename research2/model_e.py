"""Model E — Sweep + Volume Displacement.  Pool P1 (confirmed swing low) restricted to a CLEAR low: drop from the highest high of the previous 20 bars to the low >= 2 ATR14.
After the reclaim (<=12 bars) a bullish displacement bar d: body >= 1.5 ATR14, close in the top 40% of its range, volume(d) >= 2 x mean volume of the previous 20 bars.
Leg = W -> IH where IH = max high of bars d..d+2 (decision at the close of d+2).  Entry = limit at a retracement of the leg (38.2% / 50% / 61.8%), valid 24 bars, cancelled by a close < W. No BOS needed.
E_R50_v1 = same as E_R50 but displacement volume only >= 1x (no volume requirement) -> isolates the volume effect (comparison group, not selectable)."""
import numpy as np
from common import CFG, p1_events


def orders(S):
    out = []
    for ev in p1_events(S):
        j = ev["pivot"]
        if not (S.H[max(0, j - 20):j].max() - S.L[j] >= CFG["CLEAR_LOW_ATR"] * S.atr[j]): continue
        rb, W = ev["rb"], ev["W"]; stop = W * (1 - CFG["STOP_BUF"])
        for tag, vmin in (("v2", 2.0), ("v1", 1.0)):
            d = None
            for k in range(rb, min(S.n - 4, rb + CFG["DISP_WINDOW"] + 1)):
                if np.isnan(S.atr[k]) or not S.vmean[k] or S.vmean[k] <= 0: continue
                body = S.C[k] - S.O[k]
                if body >= CFG["DISP_ATR"] * S.atr[k] and S.C[k] >= S.L[k] + CFG["DISP_CLOSE_TOP"] * (S.H[k] - S.L[k]) and S.V[k] / S.vmean[k] >= vmin: d = k; break
            if d is None: continue
            IH = S.H[d:d + 3].max(); t_dec = d + 2
            feat = dict(ev=f"{S.name}:{ev['s']}", depth=ev["depth"], clv=ev["clv"], vr_disp=float(S.V[d] / S.vmean[d]), disp_atr=float((S.C[d] - S.O[d]) / S.atr[d]), leg_pct=(IH - W) / W)
            fr_list = ((0.382, "E_R38"), (0.5, "E_R50"), (0.618, "E_R62")) if tag == "v2" else ((0.5, "E_R50_v1"),)
            for fr, name in fr_list:
                lim = IH - fr * (IH - W)
                if lim <= stop: continue
                out.append(dict(model="E", variant=name, t_dec=t_dec, kind="limit", level=ev["level"], W=W, stop=stop, limit=lim, valid_until=t_dec + CFG["FILL_WINDOW"], cancel_px=W, feat=feat))
    return out
