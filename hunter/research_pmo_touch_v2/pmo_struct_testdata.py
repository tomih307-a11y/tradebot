"""Synthetic test data for pmo_struct_v2 (NO real market data, nothing is fetched). Random walk with volatility clustering, no price edge, plus the awkward features real data has:
 * tick-size rounding (coarse tick -> many equal highs/lows/closes and exact-equality cases at the 0.05% margin),
 * opening gaps (open != previous close),
 * missing 15m candles: short holes INSIDE a segment (1-3 candles) and segment-splitting holes (>=4 candles, one of 2 days),
 * synthetic funding settlements every 8h with non-zero rates."""
import zlib, numpy as np, pandas as pd, pmo_new as N

def make(sym, seed=11, tick=0.05, jump_p=0.03, gaps=True, end=None):
    rng = np.random.default_rng(zlib.crc32(sym.encode()) ^ seed); end = end or N.CUT2
    n15 = int((N.E_END - N.HIST_START) // 900); vol = np.clip(0.0015 * np.exp(np.cumsum(rng.normal(0, 0.02, n15)) * 0.1), 0.0004, 0.01)
    r = rng.standard_t(4, n15) * vol; gp = np.where(rng.random(n15) < jump_p, rng.normal(0, 0.004, n15), 0.0)                  # opening gap g_i is PART of the price path (persists), not a spike that reverts
    lc = np.log(100.0) + np.cumsum(gp + r); px = np.exp(lc); t = N.HIST_START + np.arange(n15) * 900
    o = np.r_[px[0], px[:-1]] * np.exp(gp)
    hh = np.maximum(o, px) * (1 + np.abs(rng.normal(0, 0.0007, n15))); ll = np.minimum(o, px) * (1 - np.abs(rng.normal(0, 0.0007, n15)))
    q = lambda a: np.round(a / tick) * tick                                                                                       # tick rounding (monotone: keeps l<=o,c<=h)
    o, hh, ll, px = q(o), q(hh), q(ll), q(px)
    assert (hh >= np.maximum(o, px)).all() and (ll <= np.minimum(o, px)).all() and (ll > 0).all()
    df = pd.DataFrame(dict(time=t, open=o, high=hh, low=ll, close=px, vol=1.0))
    def agg(step):
        k = step // 900; g = (np.arange(n15) // k); a = df.groupby(g).agg(time=("time", "first"), open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), vol=("vol", "sum")); return a.reset_index(drop=True)
    d1, d4 = agg(86400), agg(14400); m15 = df[df.time >= N.S_START - 300 * 900].reset_index(drop=True)
    if gaps:
        lo, hi = 1000, len(m15) - 1000; drop = np.zeros(len(m15), bool); r2 = np.random.default_rng(zlib.crc32(sym.encode()) ^ seed ^ 77)
        for ln in [1, 2, 3, 1, 2, 3, 2, 12, 12, 12, 12, 16, 16, 24, 192] + [int(r2.choice([1, 2, 3, 12, 16]))] * 10:
            s = int(r2.integers(lo, hi)); drop[s:s + ln] = True
        m15 = m15[~drop].reset_index(drop=True)
    f = lambda d, st: d[d.time + st <= end].reset_index(drop=True)
    return f(d1, 86400), f(d4, 14400), f(m15, 900)

def funding(sym, seed=11):
    """synthetic settlements at 00/08/16 UTC with rates ~ N(0.0001, 0.0003); returns (times, cumulative sums with a leading 0) exactly like pmo_new.funding"""
    rng = np.random.default_rng(zlib.crc32(sym.encode()) ^ seed ^ 5); ts = np.arange(N.S_START - 86400, N.CUT2 + 86400 * 3, 8 * 3600.0); rt = rng.normal(0.0001, 0.0003, len(ts))
    return ts, np.insert(np.cumsum(rt), 0, 0.0), rt

def loader(seed=11, **kw):
    def load(sym): return make(sym, seed, **kw)
    load.synthetic = True; return load
