"""Indicators matching TradingView/Pine definitions.
ta.ema : alpha = 2/(n+1); first value = first source value.
ta.rma : alpha = 1/n; first value = SMA of the first n valid values, then recursive.
ta.atr : rma(true range, n), true range = max(h-l, |h-prev close|, |l-prev close|) (first bar: h-l).
ta.rsi : 100 - 100/(1 + rma(max(change,0), n) / rma(max(-change,0), n))."""
import numpy as np


def ema(x, n):
    x = np.asarray(x, float); a = 2.0 / (n + 1); out = np.empty(len(x)); out[0] = x[0]
    for i in range(1, len(x)): out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def rma(x, n):
    x = np.asarray(x, float); out = np.full(len(x), np.nan); a = 1.0 / n
    valid = np.where(~np.isnan(x))[0]
    if len(valid) < n: return out
    s = valid[n - 1]; out[s] = x[valid[:n]].mean()
    for i in range(s + 1, len(x)): out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def true_range(h, l, c):
    h, l, c = (np.asarray(v, float) for v in (h, l, c)); tr = h - l
    pc = c[:-1]; tr[1:] = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - pc), np.abs(l[1:] - pc)]); return tr


def atr(h, l, c, n): return rma(true_range(h, l, c), n)


def rsi(c, n):
    c = np.asarray(c, float); d = np.full(len(c), np.nan); d[1:] = np.diff(c)
    up, dn = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0); up[0] = dn[0] = np.nan
    au, ad = rma(up, n), rma(dn, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100 - 100 / (1 + au / ad)
    r[(ad == 0) & (au > 0)] = 100.0; r[(ad == 0) & (au == 0)] = 50.0
    return r
