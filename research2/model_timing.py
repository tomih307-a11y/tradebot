"""Entry-timing family on ALL P1 sweep events (used for the 'earliest entry' analysis, section 10; not a candidate strategy).
TIM_T0 market after the reclaim close | TIM_T1 market after the first close above the reclaim bar's high (<=6 bars) | TIM_T2 limit at level*1.001 (first pullback to the swept level, 24 bars)."""
from common import CFG, p1_events


def orders(S):
    out = []
    for ev in p1_events(S):
        rb, W = ev["rb"], ev["W"]; stop = W * (1 - CFG["STOP_BUF"])
        feat = dict(ev=f"{S.name}:{ev['s']}", depth=ev["depth"], clv=ev["clv"], vr=ev["vr"])
        base = dict(model="TIM", level=ev["level"], W=W, stop=stop, feat=feat)
        out.append(dict(base, variant="TIM_T0", t_dec=rb, kind="market"))
        k = next((k for k in range(rb + 1, min(S.n - 2, rb + 7)) if S.C[k] > S.H[rb]), None)
        if k is not None: out.append(dict(base, variant="TIM_T1", t_dec=k, kind="market"))
        out.append(dict(base, variant="TIM_T2", t_dec=rb, kind="limit", limit=ev["level"] * 1.001, valid_until=rb + CFG["FILL_WINDOW"], cancel_px=W))
    return out
