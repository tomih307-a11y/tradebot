"""MODEL A — Base Compression Breakout (1H).  All quantities are measured on CLOSED bars up to the breakout bar i (decision at the close of i).
Base window L in {24,48,72}: BH = max High[i-L:i], BL = min Low[i-L:i], range = (BH-BL)/BL.  Event = Close[i] > BH with range <= 15% (a loose 'contained range'); 24-bar cooldown per coin and L.
Candidate conditions (each tested alone, then in a few fixed combos):
  tight : range <= 7%                           atr   : ATR14[i-1]/Close[i-1] is in the lowest 30% of the coin's previous 200 values (rank_hi >= 0.7)
  bb    : Bollinger(20,2) width[i-1] in the lowest 30% of its previous 200 values        ma    : |SMA20-SMA50|[i-1]/Close[i-1] <= 1.5%
  vdry  : mean volume of the 2nd half of the base <= 0.8 x mean volume of the 1st half (volume DRIES during the base)
  rv    : Volume[i] >= 2 x mean volume of the previous 20 bars (relative volume at the breakout)     clv : (Close-Low)/(High-Low) of the breakout bar >= 0.7
  rs    : 24h return of the coin minus BTC 24h return > 0 at bar i          room : nearest confirmed swing high above Close[i] is >= 5% away (or none)
Combos (selectable): all (no condition) | C1 tight+vdry | C2 tight+rv+clv | C3 bb+atr+rv | C4 rv+clv+rs | C5 tight+rv+clv+rs.   Singles are analysis-only (L=48, entry T0).
Entries: T0 market at the next 1H open | T2 limit at BH*1.001 within 24 bars (cancel if a close < BH*0.99) | T15 1H signal + first 15m close above the breakout bar's high within 16 bars (entry at the next 15m open).
Stop = BL*(1-0.2%) (risk must be 0.2%..8%).  Exits are evaluated separately (see hcommon.EXITS2)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from hcommon import CFG

COMBOS = {"all": [], "C1": ["tight", "vdry"], "C2": ["tight", "rv", "clv"], "C3": ["bb", "atr", "rv"], "C4": ["rv", "clv", "rs"], "C5": ["tight", "rv", "clv", "rs"]}
FEATS = ["tight", "atr", "bb", "ma", "vdry", "rv", "clv", "rs", "room"]


def orders(S, Ls=(24, 48, 72)):
    out, n = [], S.n
    for L in Ls:
        BH = np.full(n, np.nan); BL = np.full(n, np.nan)
        BH[L:] = swv(S.H, L).max(1)[:n - L]; BL[L:] = swv(S.L, L).min(1)[:n - L]
        last = -999
        for i in range(max(L, 260), n - 3):
            if not (S.C[i] > BH[i]) or i - last < 24: continue
            rng = (BH[i] - BL[i]) / BL[i]
            if rng > 0.15: continue
            last = i; h = L // 2
            v1, v2 = S.vsum(i - L, i - h) / (L - h), S.vsum(i - h, i) / h
            hl = S.H[i] - S.L[i]; clv = (S.C[i] - S.L[i]) / hl if hl > 0 else 0.5
            q = S.known_ph(i); room_ok = True
            while q >= 0 and S.ph[q] >= i - CFG["BSL_MAX_AGE"]:
                if S.H[S.ph[q]] > S.C[i]: room_ok = (S.H[S.ph[q]] / S.C[i] - 1) >= 0.05 if room_ok else False
                q -= 1
            # nearest resistance above: smallest pivot high above close
            res = [S.H[S.ph[k]] for k in range(S.known_ph(i), -1, -1) if S.ph[k] >= i - CFG["BSL_MAX_AGE"] and S.H[S.ph[k]] > S.C[i]]
            room_ok = (min(res) / S.C[i] - 1 >= 0.05) if res else True
            f = dict(tight=rng <= 0.07, atr=bool(S.atr_rank[i - 1] >= 0.7), bb=bool(S.bb_rank[i - 1] >= 0.7), ma=bool(abs(S.sma20[i - 1] - S.sma50[i - 1]) / S.C[i - 1] <= 0.015),
                     vdry=bool(v1 > 0 and v2 <= 0.8 * v1), rv=bool(S.vmean[i] > 0 and S.V[i] / S.vmean[i] >= 2), clv=clv >= 0.7,
                     rs=bool(not np.isnan(S.btc24[i]) and S.ret24[i] - S.btc24[i] > 0), room=room_ok)
            feat = dict(ev=f"{S.name}:{L}:{i}", L=L, rng=rng * 100, clv=clv, rv=float(S.V[i] / S.vmean[i]) if S.vmean[i] > 0 else np.nan, vdry_ratio=v2 / v1 if v1 > 0 else np.nan, atr_rank=float(S.atr_rank[i - 1]), bb_rank=float(S.bb_rank[i - 1]),
                        rs24=float(S.ret24[i] - S.btc24[i]) if not np.isnan(S.btc24[i]) else np.nan, **{"f_" + k: bool(v) for k, v in f.items()})
            stop = BL[i] * (1 - CFG["STOP_BUF"]); bh = BH[i]
            base = dict(model="A", level=bh, W=BL[i], stop=stop, feat=feat)
            for cname, need in COMBOS.items():
                if not all(f[k] for k in need): continue
                nm = f"A{L}_{cname}"
                out.append(dict(base, variant=nm + "_T0", t_dec=i, kind="market"))
                out.append(dict(base, variant=nm + "_T2", t_dec=i, kind="limit", limit=bh * 1.001, valid_until=i + CFG["FILL_WINDOW"], cancel_px=bh * 0.99))
                out.append(dict(base, variant=nm + "_T15", t_dec=i, kind="confirm15", ref_high=S.H[i], cancel_px=BL[i]))
            if L == 48:
                for k in FEATS:
                    if f[k]: out.append(dict(base, variant=f"A48_s_{k}_T0", t_dec=i, kind="market"))
    return out
