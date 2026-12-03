"""Indicators follow the Pine definitions (independent step-by-step reimplementation)."""
import numpy as np, sys
sys.path.insert(0, ".")
import indicators as ind
c = np.array([10, 11, 12, 11, 13, 14, 13, 15, 16, 15, 17, 18, 17, 19, 20, 19, 21, 22.0]); n = 5; a = 2 / 6; e = [c[0]]
for x in c[1:]: e.append(a * x + (1 - a) * e[-1])
assert np.allclose(ind.ema(c, n), e)
h, l = c + 1, c - 1; tr = [h[0] - l[0]] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, len(c))]; r = [np.nan] * len(c); r[n - 1] = np.mean(tr[:n])
for i in range(n, len(c)): r[i] = (r[i - 1] * (n - 1) + tr[i]) / n
assert np.allclose(ind.atr(h, l, c, n), r, equal_nan=True)
up = [np.nan] + [max(c[i] - c[i - 1], 0) for i in range(1, len(c))]; dn = [np.nan] + [max(c[i - 1] - c[i], 0) for i in range(1, len(c))]
def rma_ref(x, n):
    out = [np.nan] * len(x); out[n] = np.mean(x[1:n + 1])
    for i in range(n + 1, len(x)): out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return np.array(out)
assert np.allclose(ind.rsi(c, 4)[5:], (100 - 100 / (1 + rma_ref(up, 4) / rma_ref(dn, 4)))[5:]); assert ind.rsi(np.arange(1, 40.0), 14)[-1] == 100.0
print("indicator tests passed")
