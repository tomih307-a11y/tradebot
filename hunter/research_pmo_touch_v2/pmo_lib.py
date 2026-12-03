"""PMO indicator + zero-line event detection. Independent implementation for research_pmo_touch_v2.
INDICATOR DEFINITION IS UNVERIFIED against the user's chart (PMO_TOUCH_HYPOTHESIS.md §2). Default = DecisionPoint Price Momentum Oscillator (35,20,10):
 ROC = close/close[1]*100-100 ; S1 = customEMA(ROC, 2/35) ; PMO = customEMA(10*S1, 2/20) ; Signal = EMA(PMO, 10) with alpha 2/11.
Seeding = first valid value (documented choice; changes early values only)."""
import numpy as np

DEFAULT = dict(len1=35, len2=20, sig=10, scale=10.0)


def _ema_alpha(x, alpha, seed0=False):
    out = np.full(len(x), np.nan); prev = 0.0 if seed0 else np.nan
    for i, v in enumerate(x):
        if np.isnan(v): continue
        prev = v if np.isnan(prev) else prev + alpha * (v - prev); out[i] = prev
    return out


def pmo(close, len1=35, len2=20, sig=10, scale=10.0, variant="tv"):
    """variant 'tv' = EXACT official TradingView/ta v11 definition (source verified, see pmo_official_source_v11.pine) -- the default.
       variant 'dp'  = DecisionPoint/LazyBear: custom smoothing alpha=2/len for both stages (zero seed as in LazyBear's nz(csf[1])), signal = ema(PMO, sig)  [alpha 2/(sig+1)]
       variant 'ema' = everget: pmo = ema(10*ema(roc,len1), len2) using ta.ema (alpha 2/(len+1), first value seed), signal = ema(PMO, sig).
       Which one equals TradingView/ta pmo() is UNVERIFIED (official library source not retrievable)."""
    c = np.asarray(close, float); roc = np.full(len(c), np.nan); roc[1:] = c[1:] / c[:-1] * 100 - 100
    if variant == "tv":  # OFFICIAL: TradingView/ta v11 pmo(): ewma(10*ewma(roc, 2/len1), 2/len2) ; signal = ema2(pmo, sig) alpha 2/(sig+1); ewma seeds with the first value
        s1 = _ema_alpha(roc, 2.0 / len1) * scale; p = _ema_alpha(s1, 2.0 / len2)
    elif variant == "dp":
        a1, a2 = 2.0 / len1, 2.0 / len2; s1 = _ema_alpha(np.nan_to_num(roc, nan=0.0) * 1.0, a1, seed0=True); p = _ema_alpha(scale * s1, a2, seed0=True)
    else:
        a1, a2 = 2.0 / (len1 + 1), 2.0 / (len2 + 1); s1 = _ema_alpha(np.nan_to_num(roc, nan=0.0), a1) * scale; p = _ema_alpha(s1, a2)
    sg = _ema_alpha(p, 2.0 / (sig + 1)); return p, sg


def rolling_sigma(p, win=250, minp=100):
    s = np.full(len(p), np.nan)
    for i in range(len(p)):
        w = p[max(0, i - win + 1):i + 1]; w = w[~np.isnan(w)]
        if len(w) >= minp: s[i] = w.std()
    return s


def detect_events(p, a=0.25, b=0.08, k=5, win=250, minp=100):
    """Returns list of dict(i, type). Event index i = bar whose CLOSE completes the event (no lookahead: uses p[:i+1] only).
    types: approach_up/approach_down (moving toward zero from below/above, z<=a), touch_up/touch_down (z<=b, from below/above),
           cross_up/cross_down (sign change), turn_below/turn_above (approached to z<=a, then reversed without touching or crossing).
    z = |P|/sigma, sigma = rolling std of P (past win bars only). One approach/touch/turn per episode; episode resets when z>2a or on a cross."""
    sg = rolling_sigma(p, win, minp); ev = []; n = len(p)
    ep = dict(app=False, touch=False, zmin=np.inf, side=0, dirn=0)
    for i in range(2, n):
        if np.isnan(sg[i]) or np.isnan(p[i]) or np.isnan(p[i - 1]) or sg[i] == 0: continue
        z = abs(p[i]) / sg[i]; sgn = 1 if p[i] > 0 else -1; sprev = 1 if p[i - 1] > 0 else -1
        if sgn != sprev:
            ev.append(dict(i=i, type="cross_up" if sgn > 0 else "cross_down")); ep = dict(app=False, touch=False, zmin=np.inf, side=0, dirn=0); continue
        toward = abs(p[i]) < abs(p[i - 1]) and abs(p[i - 1]) < abs(p[i - 2]) if not np.isnan(p[i - 2]) else False
        if z > 2 * a:
            if ep["app"] and not ep["touch"]: pass
            ep = dict(app=False, touch=False, zmin=np.inf, side=0, dirn=0); continue
        if not ep["app"] and z <= a and toward:
            ep.update(app=True, side=sgn); ev.append(dict(i=i, type="approach_up" if sgn < 0 else "approach_down"))
        if ep["app"]:
            ep["zmin"] = min(ep["zmin"], z)
            if not ep["touch"] and z <= b and abs(p[i]) < abs(p[i - 1]) + 1e-12:
                ep["touch"] = True; ev.append(dict(i=i, type="touch_up" if sgn < 0 else "touch_down"))
            elif not ep["touch"] and abs(p[i]) > abs(p[i - 1]) and ep["zmin"] <= a and ep.get("turned") is None:
                ep["turned"] = True; ev.append(dict(i=i, type="turn_below" if sgn < 0 else "turn_above"))
    return ev


def cross_signal(p, sg):
    """15m-style crossover of PMO over its signal line at bar close: +1 up, -1 down, 0 none"""
    x = np.zeros(len(p), int)
    for i in range(1, len(p)):
        if np.isnan(p[i]) or np.isnan(sg[i]) or np.isnan(p[i - 1]) or np.isnan(sg[i - 1]): continue
        if p[i - 1] <= sg[i - 1] and p[i] > sg[i]: x[i] = 1
        elif p[i - 1] >= sg[i - 1] and p[i] < sg[i]: x[i] = -1
    return x
