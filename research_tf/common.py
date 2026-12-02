"""Shared infrastructure for research round 2 (offline, causal). Frozen constants live in CFG.
Timing convention: a bar index t is 'decided at the close of t'. Market orders execute at the OPEN of t+1; limit orders can fill from bar t+1 onwards.
A pivot at j (3 bars each side) is KNOWN only from the close of bar j+3 (decisions at bar i may use pivots with j <= i-3; a position opening on bar i0 may use j <= i0-4)."""
import csv, glob, gzip, os
from bisect import bisect_right
import numpy as np

DATA = os.environ.get("DATA_DIR", "/home/user/tradebot/export/pkg/data_export")
FRAME = os.environ.get("FRAME", "1h")                                   # "1h" or "2h" (2h = 1h candles resampled, aligned to even UTC hours)
STEPS, CAPS = {"15m": 900, "1h": 3600, "2h": 7200}, {"15m": 96, "1h": 48, "2h": 36}
MINSEG = {"15m": 1000, "1h": 500, "2h": 300}
CFG = dict(PIV=3, RECLAIM_BARS=3, SWEEP_BREAK=0.001, DEPTH_MIN=0.001, DEPTH_MAX=0.04, STOP_BUF=0.002, RISK_MIN=0.002, RISK_MAX=0.08, RR_MIN=2.0, CAP=96,
           CHASE=0.02, COOLDOWN=16, FEE=0.16, SLIP=0.10, FUND_8H=0.01, ATR_STOP_MULT=1.5, TIME_STOP_BARS=12, TIME_STOP_MFE_R=0.5, MIN_BARS=2000, MIN_SEG=MINSEG[FRAME],
           EQL_TOL=0.003, EQL_MIN_GAP=6, EQL_MAX_AGE=150, POOL_MAX_AGE=80, BSL_MAX_AGE=300, BSL_MIN_DIST=0.003, VOL_WIN=20, DISP_ATR=1.5, DISP_CLOSE_TOP=0.6, DISP_WINDOW=12,
           FILL_WINDOW=24, CLEAR_LOW_ATR=2.0, COMP_Q=30, COMP_VOL=0.8, EXEC_MULTS=(1.0, 1.5, 2.0), STEP=STEPS[FRAME])
CFG["CAP"] = CAPS[FRAME]
EXITS = ("X1", "X2", "X3", "X4")


def _resample2h(a):
    g = (a[:, 0] // 7200).astype(int); out = []
    for k in np.unique(g):
        sel = np.where(g == k)[0]
        if len(sel) < 2: continue                                          # incomplete 2h bar (one 1h bar missing) is dropped
        out.append([k * 7200, a[sel[0], 1], a[sel, 2].max(), a[sel, 3].min(), a[sel[-1], 4], a[sel, 5].sum()])
    return np.array(out, float)


def load_raw(sym, folder=None):
    folder = folder or ("1h" if FRAME in ("1h", "2h") else "15m")
    with gzip.open(f"{DATA}/{folder}/{sym}.csv.gz", "rt") as f:
        rows = list(csv.reader(f))[1:]
    a = np.array(rows, float)
    return _resample2h(a) if (FRAME == "2h" and folder == "1h") else a


def segments(sym):
    """split at gaps (any missing bar run > 3 bars); returns list of (name, array[n,6])"""
    a = load_raw(sym); dt = np.diff(a[:, 0]); cut = np.where(dt > 4 * CFG["STEP"])[0]
    parts, s = [], 0
    for c in list(cut) + [len(a) - 1]:
        parts.append(a[s:c + 1]); s = c + 1
    out = []
    for k, p in enumerate(parts):
        if len(p) >= CFG["MIN_SEG"]: out.append((sym if len(parts) == 1 else f"{sym}#{k+1}", p))
    return out


def wilder(x, n):
    o = np.full(len(x), np.nan)
    if len(x) <= n: return o
    o[n] = x[:n + 1].mean()
    for i in range(n + 1, len(x)): o[i] = (o[i - 1] * (n - 1) + x[i]) / n
    return o


class Series:
    """one continuous price series with causal helpers. `n_max_time`: hard truncation (data after it is physically absent)."""
    def __init__(self, name, a, n_max_time=None):
        if n_max_time is not None: a = a[a[:, 0] < n_max_time]
        self.name, self.n = name, len(a)
        self.T, self.O, self.H, self.L, self.C, self.V = (a[:, i] for i in range(6))
        pc = np.concatenate([[self.C[0]], self.C[:-1]])
        self.atr = wilder(np.maximum.reduce([self.H - self.L, abs(self.H - pc), abs(self.L - pc)]), 14)
        k = CFG["PIV"]; self.ph, self.pl = [], []
        for j in range(k, self.n - k):
            if self.H[j] > self.H[j - k:j].max() and self.H[j] >= self.H[j + 1:j + 1 + k].max(): self.ph.append(j)
            if self.L[j] < self.L[j - k:j].min() and self.L[j] <= self.L[j + 1:j + 1 + k].min(): self.pl.append(j)
        w = CFG["VOL_WIN"]; cs = np.cumsum(np.insert(self.V, 0, 0)); self.vmean = np.full(self.n, np.nan); self.vmean[w:] = (cs[w:self.n] - cs[0:self.n - w]) / w   # mean V[i-w:i]
        r = np.full(self.n, np.nan)
        for i in range(12, self.n): r[i] = (self.H[i - 12:i].max() - self.L[i - 12:i].min()) / (self.atr[i - 1] + 1e-12) if not np.isnan(self.atr[i - 1]) else np.nan
        self.r12 = r                                                                               # range of the 12 bars BEFORE bar i, in ATRs

    def known_ph(self, i):   # index of last pivot high known at close of i (or -1 position handle)
        return bisect_right(self.ph, i - CFG["PIV"]) - 1

    def known_pl(self, i):
        return bisect_right(self.pl, i - CFG["PIV"]) - 1

    def vol_ratio(self, i, j=None):
        j = i if j is None else j
        vm = self.vmean[i]
        return float(self.V[i:j + 1].max() / vm) if vm and not np.isnan(vm) and vm > 0 else 0.0

    def bsl(self, i0, e0):
        """nearest confirmed swing high above e0 known when a position opens on bar i0 (pivots j <= i0-4, not older than BSL_MAX_AGE)"""
        p = bisect_right(self.ph, i0 - CFG["PIV"] - 1) - 1; tp = None
        while p >= 0 and self.ph[p] >= i0 - CFG["BSL_MAX_AGE"]:
            px = self.H[self.ph[p]]
            if px > e0 * (1 + CFG["BSL_MIN_DIST"]) and (tp is None or px < tp): tp = px
            p -= 1
        return tp


# ---------------------------------------------------------------- events (liquidity sweeps)
def build_event(S, i, level, pool, pivot_ref=None):
    """sweep begins at bar i (low below `level`*(1-0.1%)); reclaim = first close above level within RECLAIM_BARS. Returns event or None. All data used is <= reclaim bar."""
    rb = next((k for k in range(i, i + 1 + CFG["RECLAIM_BARS"]) if k < S.n and S.C[k] > level), None)
    if rb is None: return None
    W = S.L[i:rb + 1].min(); depth = (level - W) / level
    if not (CFG["DEPTH_MIN"] <= depth <= CFG["DEPTH_MAX"]): return None
    q = S.known_ph(rb)
    if q < 1: return None
    LH = S.H[S.ph[q]]
    if (LH - W) / W > 0.25: return None
    if not (LH <= S.H[S.ph[q - 1]] * 1.003): return None                    # structure context: last confirmed swing high not rising (downtrend / range)
    rng_ = S.H[rb] - S.L[rb]
    return dict(s=i, rb=rb, level=level, W=W, depth=depth, LH=LH, pool=pool, clv=float((S.C[rb] - S.L[rb]) / rng_) if rng_ > 0 else 0.5, same_bar=(rb == i),
                vr=S.vol_ratio(i, rb), pivot=pivot_ref)


def p1_events(S):
    """pool P1: every confirmed swing low is swept at most once (while at most POOL_MAX_AGE bars old)"""
    out, used = [], set()
    for i in range(60, S.n - 5):
        p = S.known_pl(i)
        if p >= 0 and i - S.pl[p] <= CFG["POOL_MAX_AGE"] and S.pl[p] not in used and S.L[i] < S.L[S.pl[p]] * (1 - CFG["SWEEP_BREAK"]):
            used.add(S.pl[p]); ev = build_event(S, i, S.L[S.pl[p]], "P1", S.pl[p])
            if ev: out.append(ev)
    return out


def eql_events(S):
    """pool EQL: a cluster of >=2 confirmed swing lows (>=6 bars apart, within 150 bars) inside a 0.3% band; level = lowest low of the cluster"""
    out, used = [], set()
    for i in range(60, S.n - 5):
        p = S.known_pl(i)
        if p < 1: continue
        cand = [S.pl[k] for k in range(p, max(-1, p - 8), -1) if i - S.pl[k] <= CFG["EQL_MAX_AGE"]]
        best = None
        for a in range(len(cand)):
            grp = [cand[a]]
            for b in range(a + 1, len(cand)):
                if all(abs(S.L[cand[b]] - S.L[g]) / S.L[g] <= CFG["EQL_TOL"] and abs(cand[b] - g) >= CFG["EQL_MIN_GAP"] for g in grp): grp.append(cand[b])
            if len(grp) >= 2 and (best is None or len(grp) > len(best)): best = grp
        if best is None: continue
        key = tuple(sorted(best))
        lv = min(S.L[j] for j in best)
        if key in used or not S.L[i] < lv * (1 - CFG["SWEEP_BREAK"]): continue
        used.add(key); ev = build_event(S, i, lv, "EQL", key[-1])
        if ev: ev["n_lows"] = len(best); out.append(ev)
    return out


# ---------------------------------------------------------------- fills, exits, costs
def fill(S, od):
    """returns (i0, e0, entry_kind) or (None, reason)"""
    t = od["t_dec"]
    if od["kind"] == "market":
        i0 = t + 1
        if i0 >= S.n - 1: return None, "no_data"
        e0 = S.O[i0]
        if e0 > od["level"] * (1 + CFG["CHASE"]): return None, "chase"
        return (i0, e0, "market"), None
    for m in range(t + 1, min(S.n - 1, od["valid_until"] + 1)):
        if m > t + 1 and S.C[m - 1] < od["cancel_px"]: return None, "cancelled"
        if S.L[m] <= od["limit"]: return (m, min(S.O[m], od["limit"]), "limit"), None
    return None, "unfilled"


def _run(S, i0, e0, stop, tgt, cap, ts=False):
    """walk bars i0..; stop first inside a bar; a bar opening below the stop exits at the open (gap). returns (px, why, k_exit)"""
    end = min(S.n - 1, i0 + cap); mx = e0
    for k in range(i0, end + 1):
        if k > i0 and S.O[k] <= stop: return S.O[k], "G", k
        if S.L[k] <= stop: return stop, "S", k
        mx = max(mx, S.H[k])
        if tgt is not None and S.H[k] >= tgt: return tgt, "T", k
        if ts and k == i0 + CFG["TIME_STOP_BARS"] - 1 and mx < e0 + CFG["TIME_STOP_MFE_R"] * (e0 - stop): return S.C[k], "TS", k
    return S.C[end], "C", end


def reach(S, i0, e0, stop):
    end = min(S.n - 1, i0 + CFG["CAP"]); risk = e0 - stop; r = [False, False, False]
    for k in range(i0, end + 1):
        if (k > i0 and S.O[k] <= stop) or S.L[k] <= stop: break
        for n_ in (1, 2, 3):
            if S.H[k] >= e0 + n_ * risk: r[n_ - 1] = True
    return r


def costs(gross_pct, entry_kind, bars):
    fee, slip_e, slip_x = CFG["FEE"], (CFG["SLIP"] if entry_kind == "market" else 0.0), CFG["SLIP"]
    fund = CFG["FUND_8H"] * (bars * CFG["STEP"] / 3600 / 8)
    return dict(fee=fee, slip=slip_e + slip_x, fund=fund)


def evaluate(S, od):
    """full life-cycle of one order -> (signal_row, {exit: trade_row})"""
    fl, why = fill(S, od)
    base = dict(sym=S.name, model=od["model"], variant=od["variant"], t_dec=int(S.T[od["t_dec"]]), kind=od["kind"], level=od["level"], W=od["W"], **od.get("feat", {}))
    if fl is None:
        return dict(base, status=why), {}
    i0, e0, ek = fl; base.update(t_entry=int(S.T[i0]), e0=e0, entry_kind=ek)
    trades = {}; reasons = {}
    stop_w = od["stop"]
    if e0 <= stop_w: return dict(base, status="entry_below_stop"), {}
    atr = S.atr[i0 - 1]
    for x in EXITS:
        stop = stop_w if x != "X3" else (e0 - CFG["ATR_STOP_MULT"] * atr if not np.isnan(atr) else None)
        if stop is None or stop >= e0: reasons[x] = "no_atr"; continue
        risk = (e0 - stop) / e0
        if not (CFG["RISK_MIN"] <= risk <= CFG["RISK_MAX"]): reasons[x] = "risk_range"; continue
        tp = S.bsl(i0, e0)
        if tp is None: reasons[x] = "no_bsl"; continue
        rr = (tp - e0) / (e0 - stop)
        if rr < CFG["RR_MIN"]: reasons[x] = "rr<2"; continue
        tgt = e0 + 2 * (e0 - stop) if x == "X2" else tp
        px, w, k = _run(S, i0, e0, stop, tgt, CFG["CAP"], ts=(x == "X4"))
        gross = (px / e0 - 1) * 100; bars = k - i0 + 1; c = costs(gross, ek, bars)
        r1, r2, r3 = reach(S, i0, e0, stop)
        row = dict(base, exit=x, risk_pct=risk * 100, rr_plan=rr, tgt_pct=tgt / e0 - 1, gross=gross, fee=c["fee"], slip=c["slip"], fund=c["fund"], bars=bars, why=w, t_exit=int(S.T[k]), r1=r1, r2=r2, r3=r3)
        for m in CFG["EXEC_MULTS"]:
            net = gross - m * (c["fee"] + c["slip"]) - c["fund"]
            row[f"net_{m}"] = net; row[f"R_{m}"] = net / (risk * 100)
        row["R"], row["net"] = row["R_1.0"], row["net_1.0"]
        trades[x] = row
    sig = dict(base, status="filled", reasons=";".join(f"{x}:{r}" for x, r in reasons.items()))
    return sig, trades


def control_trades(S, tr, rng, draws=20, lo_idx=None, hi_idx=None):
    """matched random entries: same coin, same calendar month window, same risk%, same target distance%, same entry kind & costs, same exit rule"""
    out = []
    tgt_pct = tr["tgt_pct"]; risk = tr["risk_pct"] / 100
    for _ in range(draws):
        i = int(rng.integers(lo_idx, hi_idx))
        i0 = i + 1
        if i0 >= S.n - 1: continue
        e0 = S.O[i0]; stop = e0 * (1 - risk)
        tgt = e0 * (1 + tgt_pct) if tgt_pct is not None else None
        px, w, k = _run(S, i0, e0, stop, tgt, CFG["CAP"], ts=(tr["exit"] == "X4"))
        gross = (px / e0 - 1) * 100; c = costs(gross, "market" if tr["entry_kind"] == "market" else "limit", k - i0 + 1)
        net = gross - (c["fee"] + c["slip"]) - c["fund"]
        out.append(net / (risk * 100))
    return out
