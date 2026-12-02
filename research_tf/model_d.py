"""Model D — Equal Lows Liquidity Sweep.  Pool = cluster of >=2 confirmed swing lows (>=6 bars apart, <=150 bars, inside a 0.3% band); level = lowest low of the cluster.
Sweep: low < level*(1-0.1%); reclaim: close back above level within 3 bars (event decided at the reclaim close).  Stop = sweep low -0.2%.
Entry timings: D_T0 market at next open after the reclaim close | D_T1 market after the first close above the reclaim bar's high (<=6 bars later) | D_T2 limit at level*1.001 (valid 24 bars, cancelled by a close < sweep low)."""
from common import CFG, eql_events


def orders(S):
    out = []
    for ev in eql_events(S):
        rb, W = ev["rb"], ev["W"]; stop = W * (1 - CFG["STOP_BUF"])
        feat = dict(ev=f"{S.name}:{ev['s']}", depth=ev["depth"], clv=ev["clv"], vr=ev["vr"], n_lows=ev["n_lows"], same_bar=ev["same_bar"])
        base = dict(model="D", level=ev["level"], W=W, stop=stop, feat=feat)
        out.append(dict(base, variant="D_T0", t_dec=rb, kind="market"))
        k = next((k for k in range(rb + 1, min(S.n - 2, rb + 7)) if S.C[k] > S.H[rb]), None)
        if k is not None: out.append(dict(base, variant="D_T1", t_dec=k, kind="market"))
        out.append(dict(base, variant="D_T2", t_dec=rb, kind="limit", limit=ev["level"] * 1.001, valid_until=rb + CFG["FILL_WINDOW"], cancel_px=W))
    return out
