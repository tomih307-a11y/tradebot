"""MODEL B — Liquidity Sweep + Reclaim (1H).  Pool = every confirmed 3-bar swing low (<= 80 bars old), swept once.  Sweep: Low < pool*(1-0.1%).  Reclaim: first CLOSE above the pool within 3 bars (event decided at that close).
W = lowest low from the sweep to the reclaim bar; depth 0.1%..4%; context = the last confirmed swing high is not rising (down-trend/range).  Stop = W*(1-0.2%).
Conditions (alone, then fixed combos):  vs : max volume over the sweep..reclaim bars >= 1.5 x mean volume of the previous 20 bars   vr : reclaim-bar volume >= 1.5 x that mean
  wick : lower wick of the lowest sweep bar >= 50% of its range      fast : reclaim within <= 1 bar of the sweep start       clv : close location of the reclaim bar >= 0.6
  shallow : depth <= 2%          rs : 24h return minus BTC 24h return > 0
Combos (selectable): none | C1 vs+vr | C2 wick+fast | C3 vr+clv | C4 vs+vr+wick+fast.  Singles analysis-only (entry T0).
Entries (three styles requested): T0 market at the next 1H open after the reclaim close | T2 first SUCCESSFUL retest: within 24 bars a bar touches the pool (Low <= pool*1.001) and CLOSES >= pool without a close < W -> market at the next open |
  T15 1H reclaim + first 15m close above the reclaim bar's high within 16 bars (entry at the next 15m open)."""
import numpy as np
from hcommon import CFG, p1_events

COMBOS = {"none": [], "C1": ["vs", "vr"], "C2": ["wick", "fast"], "C3": ["vr", "clv"], "C4": ["vs", "vr", "wick", "fast"]}
FEATS = ["vs", "vr", "wick", "fast", "clv", "shallow", "rs"]


def orders(S):
    out = []
    for ev in p1_events(S):
        s, rb, W, lvl = ev["s"], ev["rb"], ev["W"], ev["level"]; stop = W * (1 - CFG["STOP_BUF"])
        ks = int(np.argmin(S.L[s:rb + 1])) + s; hl = S.H[ks] - S.L[ks]; wick = (min(S.O[ks], S.C[ks]) - S.L[ks]) / hl if hl > 0 else 0.0
        vr_ = float(S.V[rb] / S.vmean[rb]) if S.vmean[rb] and S.vmean[rb] > 0 else 0.0
        f = dict(vs=ev["vr"] >= 1.5, vr=vr_ >= 1.5, wick=wick >= 0.5, fast=(rb - s) <= 1, clv=ev["clv"] >= 0.6, shallow=ev["depth"] <= 0.02, rs=bool(not np.isnan(S.btc24[rb]) and S.ret24[rb] - S.btc24[rb] > 0))
        feat = dict(ev=f"{S.name}:{s}", depth=ev["depth"] * 100, clv=ev["clv"], vs_ratio=ev["vr"], vr_ratio=vr_, wick=wick, speed=rb - s, **{"f_" + k: bool(v) for k, v in f.items()})
        base = dict(model="B", level=lvl, W=W, stop=stop, feat=feat)
        # successful retest decision bar (for T2)
        m_ret = None
        for m in range(rb + 1, min(S.n - 2, rb + 25)):
            if S.C[m] < W: break
            if S.L[m] <= lvl * 1.001 and S.C[m] >= lvl: m_ret = m; break
        for cname, need in COMBOS.items():
            if not all(f[k] for k in need): continue
            nm = f"B_{cname}"
            out.append(dict(base, variant=nm + "_T0", t_dec=rb, kind="market"))
            if m_ret is not None: out.append(dict(base, variant=nm + "_T2", t_dec=m_ret, kind="market"))
            out.append(dict(base, variant=nm + "_T15", t_dec=rb, kind="confirm15", ref_high=S.H[rb], cancel_px=W))
        for k in FEATS:
            if f[k]: out.append(dict(base, variant=f"B_s_{k}_T0", t_dec=rb, kind="market"))
    return out
