"""Reversal Entry Zones — core research library (rules fixed in PREREG_REVERSAL.md). All decisions at the CLOSE of candle i; entry at the open of i+1; nothing from the future."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from indicators import ema, atr, rsi

STEP = {"Min5": 300, "Min15": 900}; CAP_BARS = {"Min5": 288, "Min15": 96}
K_ATR, BUY_ATR_N, MIN_DIST = 2.8, 5, 0.00015
RISK_MIN, RISK_MAX, LEV, SAFETY = 0.001, 0.10, 10.0, 0.7
STOP_BUF, PIV, PIV_AGE, H4 = 0.1, 3, 100, 14400
N_CTRL, WARM_BARS = 5, 300


def segments(t, step, min_len=400):
    """split at any gap > 3 candles (never fill missing candles)"""
    cut = np.where(np.diff(t) > 4 * step)[0]; s = 0; out = []
    for c in list(cut) + [len(t) - 1]:
        if c + 1 - s >= min_len: out.append((s, c + 1))
        s = c + 1
    return out


def pivots(h, l):
    n = len(h); ph = np.zeros(n, bool); pl = np.zeros(n, bool)
    if n < 2 * PIV + 1: return ph, pl
    w = swv(l, 2 * PIV + 1); mid = w[:, PIV]; pl[PIV:n - PIV] = (mid < w[:, :PIV].min(1)) & (mid <= w[:, PIV + 1:].min(1))
    w = swv(h, 2 * PIV + 1); mid = w[:, PIV]; ph[PIV:n - PIV] = (mid > w[:, :PIV].max(1)) & (mid >= w[:, PIV + 1:].max(1))
    return ph, pl


def liq_price(entry, d, mmr): return entry * (1 - 1 / LEV + mmr) if d == 1 else entry * (1 + 1 / LEV - mmr)


def run_trade(d, entry, stop, t1, t2, liq, o, h, l, c, t, k0, cap, step):
    """worst-case ordering inside a candle: liquidation, stop (a candle opening beyond the stop fills at the open), then targets. 50% at T1, 50% at T2; the stop stays where it is.
    Returns (legs [(frac, price, tag, end_time)], mfe_price, mae_price); the excursion of the EXIT candle counts only when the exit was a target/timeout (stop-first rule)."""
    n = len(c); rem, legs, tp1 = 1.0, [], False; last = min(n - 1, k0 + cap - 1); mx, mn = entry, entry
    for k in range(k0, last + 1):
        hi, lo, op = h[k], l[k], o[k]
        if (d == 1 and lo <= liq) or (d == -1 and hi >= liq):
            legs.append((rem, liq, "liq", int(t[k]) + step)); return legs, mx, mn
        if (lo <= stop) if d == 1 else (hi >= stop):
            gap = k > k0 and ((op <= stop) if d == 1 else (op >= stop))
            px = op if gap else stop
            if (d == 1 and px <= liq) or (d == -1 and px >= liq): legs.append((rem, liq, "liq", int(t[k]) + step))
            else: legs.append((rem, px, "stop", int(t[k]) + step))
            return legs, mx, mn
        mx, mn = max(mx, hi), min(mn, lo)
        if not tp1 and ((hi >= t1) if d == 1 else (lo <= t1)):
            legs.append((0.5, t1, "t1", int(t[k]) + step)); rem = 0.5; tp1 = True
        if tp1 and ((hi >= t2) if d == 1 else (lo <= t2)):
            legs.append((rem, t2, "t2", int(t[k]) + step)); return legs, mx, mn
    legs.append((rem, c[last], "timeout" if last == k0 + cap - 1 else "data_end", int(t[last]) + step)); return legs, mx, mn


def gross_return(legs, d, entry):
    r = 0.0
    for frac, px, tag, _ in legs:
        r += -frac / LEV if tag == "liq" else frac * d * (px - entry) / entry
    return r


def funding_frac(legs, d, entry_time, fs_t, fs_cum):
    """sum over legs of frac x (sum of settlement rates in (entry_time, leg end]); long pays positive rates, short receives them"""
    if fs_t is None or len(fs_t) == 0: return 0.0
    tot = 0.0
    for frac, _, _, te in legs:
        a, b = np.searchsorted(fs_t, entry_time, side="right"), np.searchsorted(fs_t, te, side="right")
        tot += frac * d * (fs_cum[b] - fs_cum[a])
    return float(tot)


def four_h_context(t4, o4, h4, l4, c4):
    e4, a4 = ema(c4, 5), atr(h4, l4, c4, 5)
    buy4, sell4 = e4 - K_ATR * a4, e4 + K_ATR * a4
    touch_l, touch_s = (l4 <= buy4).astype(float), (h4 >= sell4).astype(float)
    cl, cs = np.cumsum(np.insert(touch_l, 0, 0)), np.cumsum(np.insert(touch_s, 0, 0))
    e50 = ema(c4, 50)
    return dict(close_t=t4 + H4, c=c4, e=e4, e50=e50, buy=buy4, sell=sell4, cl=cl, cs=cs, a=a4)


def build_rows(sym, tf, t, o, h, l, c, v4, fund, meta, t_lo, t_hi, rng):
    """candidates (all base signals) of one continuous segment. t_lo <= signal time < t_hi. v4 = 4h context dict."""
    step = STEP[tf]; cap = CAP_BARS[tf]; n = len(c); rows = []
    e, a, r = ema(c, 5), atr(h, l, c, BUY_ATR_N), rsi(c, 14)
    dist = K_ATR * a; buy, sell = e - dist, e + dist; okd = dist >= MIN_DIST * c
    ph, pl = pivots(h, l); pli, phi = np.where(pl)[0], np.where(ph)[0]
    longm = (l <= buy) & (c > buy) & okd; shortm = (h >= sell) & (c < sell) & okd
    cand = np.where((longm | shortm) & (np.arange(n) >= 30) & (np.arange(n) < n - 1) & (t >= t_lo) & (t < t_hi) & ~np.isnan(a) & ~np.isnan(r))[0]
    fs_t, fs_cum = (fund if fund is not None else (None, None))
    idx4 = np.searchsorted(v4["close_t"], t + step, side="right") - 1 if v4 is not None else None
    hor = int(86400 / step)
    tk, mm = meta["taker"], meta["mmr"]
    mon_all = t.astype('datetime64[s]').astype('datetime64[M]').astype(int)
    ok_bar = (np.arange(n) >= 30) & (np.arange(n) < n - 3) & (t >= t_lo) & (t < t_hi); allowed = {}
    for m_ in np.unique(mon_all[ok_bar]): allowed[int(m_)] = np.where(ok_bar & (mon_all == m_))[0]
    for ci, i in enumerate(cand):
        for d, hit in ((1, longm[i]), (-1, shortm[i])):
            if not hit: continue
            entry = o[i + 1]; row = dict(sym=sym, tf=tf, dir=d, sig_time=int(t[i]), entry_time=int(t[i + 1]), entry=float(entry), atr=float(a[i]), taker=tk, mmr=mm)
            # filters
            if d == 1: row["r1"] = bool(r[i] < 30 or (r[i] >= 30 and np.nanmin(r[i - 2:i + 1]) < 30)); row["r2"] = bool(r[i] < 30)
            else: row["r1"] = bool(r[i] > 70 or (r[i] <= 70 and np.nanmax(r[i - 2:i + 1]) > 70)); row["r2"] = bool(r[i] > 70)
            body = (c[i] - o[i]) * d; row["n1"] = bool(body > 1.5 * a[i]); row["n2"] = bool(((e[i] - c[i]) * d) / a[i] < 1.0)
            if v4 is not None and idx4[i] >= 40:
                m = idx4[i]
                if d == 1: row["tr1"] = bool(v4["c"][m] > v4["e"][m] and v4["e"][m] > v4["e"][m - 1]); row["tr2"] = bool(v4["cl"][m + 1] - v4["cl"][m - 5] > 0 and v4["c"][m] > v4["buy"][m])
                else: row["tr1"] = bool(v4["c"][m] < v4["e"][m] and v4["e"][m] < v4["e"][m - 1]); row["tr2"] = bool(v4["cs"][m + 1] - v4["cs"][m - 5] > 0 and v4["c"][m] < v4["sell"][m])
            else: row["tr1"] = row["tr2"] = None
            # T4 (PREREG_REVERSAL_TREND4H): completed 4H candles, EMA50; LONG needs close>EMA50 and EMA50 rising vs 6 bars ago; SHORT mirror
            if v4 is not None and idx4[i] >= 60:
                m = idx4[i]; e50 = v4["e50"]
                row["t4"] = bool(v4["c"][m] > e50[m] and e50[m] > e50[m - 6]) if d == 1 else bool(v4["c"][m] < e50[m] and e50[m] < e50[m - 6])
            else: row["t4"] = None
            # forward excursion within 24h (signal capture)
            if i + 1 + hor <= n: row["mfe24"] = float(((h[i + 1:i + 1 + hor].max() / entry - 1) if d == 1 else (entry / l[i + 1:i + 1 + hor].min() - 1)))
            else: row["mfe24"] = np.nan
            # stop from the last CONFIRMED pivot (known at i: pivot index <= i-3)
            arr = pli if d == 1 else phi; p = np.searchsorted(arr, i - PIV, side="right") - 1
            if p < 0 or i - arr[p] > PIV_AGE: row["status"] = "invalid_no_pivot"; rows.append(row); continue
            if d == 1: stop = min(l[arr[p]], l[i]) - STOP_BUF * a[i]; t1, t2 = e[i], sell[i]
            else: stop = max(h[arr[p]], h[i]) + STOP_BUF * a[i]; t1, t2 = e[i], buy[i]
            ok_geo = (stop < entry < t1) if d == 1 else (t1 < entry < stop)
            if not ok_geo: row["status"] = "invalid_entry_beyond_target1" if ((entry >= t1) if d == 1 else (entry <= t1)) else "invalid_stop"; rows.append(row); continue
            rf = abs(entry - stop) / entry
            if rf < RISK_MIN: row["status"] = "invalid_risk_too_small"; rows.append(row); continue
            if rf > RISK_MAX: row["status"] = "invalid_risk_too_large"; rows.append(row); continue
            if rf > SAFETY * (1 / LEV - mm): row["status"] = "excluded_near_liquidation"; rows.append(row); continue
            liq = liq_price(entry, d, mm); row.update(stop=float(stop), tp1=float(t1), tp2=float(t2), rf=float(rf), status="ok")
            legs, mxp, mnp = run_trade(d, entry, stop, t1, t2, liq, o, h, l, c, t, i + 1, cap, step)
            row["mfe_r"] = float(((mxp - entry) if d == 1 else (entry - mnp)) / abs(entry - stop)); row["mae_r"] = float(((entry - mnp) if d == 1 else (mxp - entry)) / abs(entry - stop))
            row["gross"] = gross_return(legs, d, entry); row["fund"] = funding_frac(legs, d, row["entry_time"], fs_t, fs_cum); row["hold_h"] = (legs[-1][3] - row["entry_time"]) / 3600
            row["tags"] = ">".join(tg for _, _, tg, _ in legs); row["n_legs"] = len(legs)
            for q, (fr, px, tg, te) in enumerate(legs[:2]): row[f"leg{q+1}_frac"], row[f"leg{q+1}_px"], row[f"leg{q+1}_tag"] = fr, float(px), tg
            # matched random control: same contract/direction/month/phase, same stop & target distances, same execution and costs
            d1, d2 = abs(t1 - entry) / entry, abs(t2 - entry) / entry; pool = allowed.get(int(mon_all[i]))
            gs, fs_, hs, mf = [], [], [], []
            if pool is None or len(pool) == 0: row.update(ctrl_gross=np.nan, ctrl_fund=np.nan, ctrl_hold_h=np.nan, ctrl_hit5=np.nan, ctrl_hit10=np.nan, ctrl_hit20=np.nan); rows.append(row); continue
            for j in rng.choice(pool, N_CTRL):
                en = o[j + 1]; st = en * (1 - d * rf); tt1 = en * (1 + d * d1); tt2 = en * (1 + d * d2)
                lg, _mx, _mn = run_trade(d, en, st, tt1, tt2, liq_price(en, d, mm), o, h, l, c, t, j + 1, cap, step)
                gs.append(gross_return(lg, d, en)); fs_.append(funding_frac(lg, d, int(t[j + 1]), fs_t, fs_cum)); hs.append((lg[-1][3] - int(t[j + 1])) / 3600)
                mf.append(((h[j + 1:j + 1 + hor].max() / en - 1) if d == 1 else (en / l[j + 1:j + 1 + hor].min() - 1)) if j + 1 + hor <= n else np.nan)
            mf = np.array(mf, float)
            row.update(ctrl_gross=float(np.mean(gs)), ctrl_fund=float(np.mean(fs_)), ctrl_hold_h=float(np.mean(hs)), ctrl_hit5=float(np.nanmean(mf >= 0.05)) if np.isfinite(mf).any() else np.nan,
                       ctrl_hit10=float(np.nanmean(mf >= 0.10)) if np.isfinite(mf).any() else np.nan, ctrl_hit20=float(np.nanmean(mf >= 0.20)) if np.isfinite(mf).any() else np.nan)
            rows.append(row)
    return rows
