"""Model F — Sweep + First FVG.  Pool P1 event (sweep + reclaim). First bullish FVG after the reclaim: bar k in [rb, rb+11] with Low[k+1] > High[k-1], bar k bullish, gap bottom High[k-1] > W; known at the close of k+1.
Entry = limit at the gap's upper edge (F_edge, 'first touch') or at its 50% midpoint (F_mid); valid 24 bars; cancelled by a close < W. Stop = W -0.2%."""
from common import CFG, p1_events


def orders(S):
    out = []
    for ev in p1_events(S):
        rb, W = ev["rb"], ev["W"]; stop = W * (1 - CFG["STOP_BUF"])
        for k in range(rb, min(S.n - 3, rb + 12)):
            if S.L[k + 1] > S.H[k - 1] and S.C[k] > S.O[k] and S.H[k - 1] > W:
                top, bot = S.L[k + 1], S.H[k - 1]; t_dec = k + 1
                feat = dict(ev=f"{S.name}:{ev['s']}", depth=ev["depth"], clv=ev["clv"], vr=ev["vr"], gap_pct=(top - bot) / top)
                for name, lim in (("F_edge", top), ("F_mid", (top + bot) / 2)):
                    if lim > stop: out.append(dict(model="F", variant=name, t_dec=t_dec, kind="limit", level=ev["level"], W=W, stop=stop, limit=lim, valid_until=t_dec + CFG["FILL_WINDOW"], cancel_px=W, feat=feat))
                break
    return out
