"""Model G — Early Reclaim.  False breakdown below a previous confirmed swing low (pool P1), reclaimed by a close within 3 bars. CLV = (close-low)/(high-low) of the reclaim bar.
Entry = market at the open of the bar after the reclaim close (no CHoCH). Variants by close strength: G_any (no filter), G_clv60 (CLV>=0.6), G_clv75 (CLV>=0.75). Stop = W -0.2%."""
from common import CFG, p1_events


def orders(S):
    out = []
    for ev in p1_events(S):
        rb, W = ev["rb"], ev["W"]; stop = W * (1 - CFG["STOP_BUF"])
        feat = dict(ev=f"{S.name}:{ev['s']}", depth=ev["depth"], clv=ev["clv"], vr=ev["vr"], same_bar=ev["same_bar"])
        for name, ok in (("G_any", True), ("G_clv60", ev["clv"] >= 0.6), ("G_clv75", ev["clv"] >= 0.75)):
            if ok: out.append(dict(model="G", variant=name, t_dec=rb, kind="market", level=ev["level"], W=W, stop=stop, feat=feat))
    return out
