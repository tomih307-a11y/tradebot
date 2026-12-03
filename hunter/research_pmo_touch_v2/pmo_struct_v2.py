"""PMO + Impulse Confirmation — execution version 2 (rules: PREREG_PMO_IMPULSE.md v2 FROZEN + ADDENDUM_2_PMO_IMPULSE.md).
pmo_struct.py (v1) is kept byte-identical for audit; this file is the corrected copy. Differences vs v1 are listed in ADDENDUM_2 section A.
Arms (confirmatory 4 + 1 descriptive): S, SP, S_rt, SP_rt, SL;  descriptive sensitivity only: S_rt_ff, SP_rt_ff (fill-first ordering).  R0 is read from stored results, never recomputed.
Structure is measured on 15m candles in a 'long frame' (SHORT = mirrored prices). Everything is decided at the CLOSE of a candle; fills/entries only on LATER candles.
Final period: never fetched, never generated (data end = 2026-09-22, signals < 2026-09-21).
Usage: pmo_struct_v2.py OUTDIR UNIVERSE_JSON --ok-from RAWMETA [--threads N] [--budget MIN] [--synthetic]"""
import argparse, json, os, sys, threading, time, zlib
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "research_reversal"))
import pmo_new as N, pmo_lib as L, rev_lib as RL
from indicators import atr as atr_tv
T_HI = N.CUT2 - 86400; DATA_END = N.CUT2           # no signal at/after T_HI, no data at/after DATA_END (Final is never touched)
MARGIN, X_LOOK, SWEEP_LOOK, EXP_BARS, FR = 0.0005, 24, 96, 48, 3
ARMS = ("S", "SP", "S_rt", "SP_rt", "SL")                 # the five frozen arms
ARMS_DESC = ("S_rt_ff", "SP_rt_ff")                       # descriptive sensitivity (fill-first ordering); never in the confirmatory family
ARMS_ALL = ARMS + ARMS_DESC; SETTINGS = N.SETTINGS
CHECKS = os.environ.get("PMO_STRUCT_CHECKS", "1") != "0"   # in-simulator asserts (PREREG section 7.3). Only the mutation harness switches them off, to test the EXTERNAL tests alone.

def _chk(cond, msg):
    if CHECKS and not cond: raise AssertionError(msg)

def frames(o, h, l, c):
    out = {}
    for dr, (O, H, Lw, C) in ((1, (o, h, l, c)), (-1, (-o, -l, -h, -c))):
        ph, pl = RL.pivots(H, Lw); out[dr] = dict(O=O, H=H, L=Lw, C=C, swh=np.where(ph)[0], swl=np.where(pl)[0])
    return out

def scan_break(Fm, jlo, jhi, margin=False, sweep=False):
    """first bar j in [jlo, jhi] whose CLOSE breaks K (long frame). X = lowest swing low confirmed by j (confirmed at p+3) with p >= jlo-24, no close below X since X;
    K = high of the last swing high before X. plain break: close > K (strict). margin break: close >= K + 0.05%|K| (non-strict, ADDENDUM_2 A1). sweep: X must have swept the 96-bar swing-low pool."""
    H, L_, C, swh, swl = Fm["H"], Fm["L"], Fm["C"], Fm["swh"], Fm["swl"]
    for j in range(jlo, jhi + 1):
        cand = swl[(swl >= jlo - X_LOOK) & (swl <= j - FR)]
        if len(cand) == 0: continue
        Lv = L_[cand]; X = int(cand[np.where(Lv == Lv.min())[0][-1]])
        if C[X + 1:j + 1].size and C[X + 1:j + 1].min() < L_[X]: continue                     # X violated by a close -> wait for a new confirmed X
        hs = swh[swh < X]
        if len(hs) == 0: continue
        K = float(H[int(hs[-1])]); thr = K + MARGIN * abs(K)
        if not ((C[j] >= thr) if margin else (C[j] > K)): continue
        pool = swl[(swl >= X - SWEEP_LOOK) & (swl <= X - FR - 1)]; swept = bool(len(pool) and L_[X] < L_[pool].min())
        if sweep and not swept: continue
        prev = swl[swl < X]; mss = bool(len(hs) >= 2 and K < H[int(hs[-2])] and len(prev) > 0 and L_[X] < L_[int(prev[-1])])
        return dict(j=j, X=X, K=K, swept=swept, mtype="MSS" if mss else "BOS", margin_ok=bool(C[j] >= thr), k_le_x=bool(K <= L_[X]))
    return None

def first_cross(x, dr, j0, jhi):
    w = np.where(x[j0:jhi + 1] == dr)[0]
    return int(w[0]) + j0 if len(w) else None

def retest_fill(Fm, arm, X, K, n, fill_first=False):
    """limit at K armed at close of bar `arm`; bars arm+1..arm+48; default (frozen, 'cancel first'): cancel (no fill) in any bar that closes below X, else fill if the long-frame low <= K (gap fill at the open).
    fill_first=True is the DESCRIPTIVE sensitivity ordering (touch wins over a same-bar close below X). Returns (status, k, frame_price)"""
    L_, C, O = Fm["L"], Fm["C"], Fm["O"]; last = min(arm + EXP_BARS, n - 2)
    for k in range(arm + 1, last + 1):
        if not fill_first and C[k] < L_[X]: return "rt_cancelled", k, None
        if L_[k] <= K: return "filled", k, (float(O[k]) if O[k] <= K else K)
        if fill_first and C[k] < L_[X]: return "rt_cancelled", k, None
    return ("rt_expired" if arm + EXP_BARS <= n - 2 else "rt_data_end"), last, None

def make_alerts(T, tf, fam="AT"):
    W = N.WIN[tf]; out = []; act = {1: -1, -1: -1}
    for i, ty, dr in T["ev"]:
        if N.base_of(ty) not in N.FAM[fam]: continue
        ta = int(T["t"][i] + N.STEP[tf])
        if ta < N.S_START or ta >= T_HI or ta < act[dr]: continue
        act[dr] = ta + W; out.append((ta, dr, ty, W))
    return out

def _rng(sym, sname, scen, arm, ta, seed): return np.random.default_rng(zlib.crc32(f"{sym}|{sname}|{scen}|{arm}|{ta}".encode()) ^ seed)

def run_arms(sym, Tset, m15, meta, fund, seed=0):
    """Tset: {setting: {'al_A': [...], 'al_B': [...]}}; returns (trade/status rows). Each alert is processed ONLY in the segment that owns its time (ADDENDUM_2 A2)."""
    rows = []; tk, mm = meta["taker"], meta["mmr"]; state = {}; t15 = m15.time.values; own_lo = -10 ** 18
    for sg_i, (s0, e0) in enumerate(RL.segments(t15, 900)):
        t = t15[s0:e0]; o, h, l, c = (m15[k].values[s0:e0] for k in ("open", "high", "low", "close")); n = len(c); a15 = atr_tv(h, l, c, 14); mon = pd.to_datetime(t, unit="s").strftime("%Y-%m").values
        seg_lo, seg_hi = own_lo, int(t[-1]) + 900; own_lo = seg_hi                                  # a segment owns alert times in [end of the previous kept segment, its own end)
        okb = (np.arange(n) >= N.WARM15) & (np.arange(n) < n - 3) & (t >= N.S_START) & (t < T_HI); pool_m = {}
        for mo in np.unique(mon[okb]): pool_m[mo] = np.where(okb & (mon == mo))[0]
        FM = frames(o, h, l, c); zz = N.zigzag(h, l, c); near = {}; zbase = {}                     # DESCRIPTIVE ONLY (hindsight reference pivots, PREREG section 4): entry within 24 candles after a same-direction ZigZag pivot
        for dr_ in (1, -1):
            mark = np.full(n, -10 ** 9); pidx = np.array([p_ for p_, ty_ in zz if ty_ == dr_], int); mark[pidx] = pidx
            lastp = np.maximum.accumulate(mark); near[dr_] = (np.arange(n) - lastp) <= 24; ser = pd.Series(near[dr_][N.WARM15:]).groupby(mon[N.WARM15:]).mean(); zbase[dr_] = ser.to_dict()
        for sname, (l1, _, _) in SETTINGS.items():
            P, S = L.pmo(c, len1=l1, len2=20, sig=10); x = L.cross_signal(P, S); x[:N.WARM15] = 0
            for scen, tf in (("A", "Day1"), ("B", "Hour4")):
                for ta, dr, ty, W in Tset[sname][f"al_{scen}"]:
                    if ta < seg_lo or ta >= seg_hi or ta + W < t[0]: continue
                    jlo = int(np.searchsorted(t, ta)); jhi = int(np.searchsorted(t, ta + W - 900, side="right")) - 1
                    if jhi <= jlo + 3: continue
                    Fm = FM[dr]; base = dict(sym=sym, setting=sname, scen=scen, alert_tf=tf, alert_type=ty, dir=dr, t_alert=ta, taker=tk, mmr=mm, seg=sg_i)
                    bp = scan_break(Fm, jlo, jhi); bm = scan_break(Fm, jlo, jhi, margin=True); bs = scan_break(Fm, jlo, jhi, sweep=True)
                    plans = {}                                   # arm -> (status, trigger idx, info, cross idx)
                    plans["S"] = ("go", bp["j"], bp, None) if bp else ("no_confirmation", None, None, None)
                    plans["SL"] = ("go", bs["j"], bs, None) if bs else ("no_confirmation", None, None, None)
                    if bp:
                        j2 = first_cross(x, dr, bp["j"], jhi); plans["SP"] = ("go", j2, bp, j2) if j2 is not None else ("no_confirmation", None, bp, None)
                    else: plans["SP"] = ("no_confirmation", None, None, None)
                    if bm:
                        plans["S_rt"] = ("arm", bm["j"], bm, None)
                        j2 = first_cross(x, dr, bm["j"], jhi)
                        if j2 is None: plans["SP_rt"] = ("no_confirmation", None, bm, None)
                        elif Fm["C"][bm["X"] + 1:j2 + 1].min() < Fm["L"][bm["X"]]: plans["SP_rt"] = ("rt_cancelled_before_arm", None, bm, j2)
                        else: plans["SP_rt"] = ("arm", j2, bm, j2)
                    else: plans["S_rt"] = plans["SP_rt"] = ("no_confirmation", None, None, None)
                    plans["S_rt_ff"], plans["SP_rt_ff"] = plans["S_rt"], plans["SP_rt"]
                    for arm in ARMS_ALL:
                        st, jt, info, jx = plans[arm]; key = (sname, scen, arm); state.setdefault(key, 0); ff = arm.endswith("_ff")
                        row = dict(base, arm=arm, status=st)
                        if info: row.update(x_time=int(t[info["X"]]), break_time=int(t[info["j"]] + 900), k_level=dr * info["K"], mtype=info["mtype"], swept=info["swept"], margin_ok=info["margin_ok"], k_le_x=info["k_le_x"])
                        if jx is not None:
                            row["cross_time"] = int(t[jx] + 900)
                            _chk(x[jx] == dr and jx >= info["j"] and jx <= jhi and not np.any(x[info["j"]:jx] == dr) and t[jx] + 900 > ta, f"{sym} {arm} first-cross assert (cross {jx}, break {info['j']})")
                        if st != "go" and st != "arm": rows.append(row); continue
                        if t[jt] + 900 >= T_HI: continue
                        if info is not None: _chk(jt >= info["j"] and t[jt] + 900 > ta, f"{sym} {arm} trigger before break/alert")
                        if st == "go":
                            if jt + 2 >= n or np.isnan(a15[jt]): continue
                            k0 = jt + 1; entry = float(o[k0]); row.update(sig_time=int(t[jt] + 900), entry_time=int(t[k0]), arm_time=int(t[jt] + 900))
                            _chk(k0 > jt and t[k0] >= t[jt] + 900, f"{sym} {arm} entry not after the confirmation candle")
                        else:
                            if jt + 2 >= n or np.isnan(a15[jt]): continue
                            fs, kf, fp = retest_fill(Fm, jt, info["X"], info["K"], n, fill_first=ff); row.update(sig_time=int(t[jt] + 900), arm_time=int(t[jt] + 900))
                            if fs != "filled":
                                row["status"] = fs; row["end_time"] = int(t[kf]); rows.append(row)
                                if fs == "rt_cancelled": _chk(kf > jt and (ff or Fm["C"][kf] < Fm["L"][info["X"]]) and (ff or all(Fm["L"][q] > info["K"] for q in range(jt + 1, kf))), f"{sym} {arm} bad cancel")
                                continue
                            k0 = kf; entry = dr * fp; row.update(entry_time=int(t[k0]), fill_time=int(t[k0]), fill_kind="gap_open" if Fm["O"][kf] <= info["K"] else "touch", arm_to_fill_s=int(t[kf] - t[jt] - 900))
                            _chk(kf > jt and kf - jt <= EXP_BARS and Fm["L"][kf] <= info["K"] and all(Fm["L"][q] > info["K"] for q in range(jt + 1, kf)) and
                                 all(Fm["C"][q] >= Fm["L"][info["X"]] for q in range(jt + 1, kf + (0 if ff else 1))), f"{sym} {arm} bad fill (idx {kf}, arm {jt})")
                        row.update(lag15=(row["sig_time"] - ta) / 900.0, entry=entry, zz_ok=bool(near[dr][k0]), zz_base=float(zbase[dr].get(mon[k0], np.nan)))
                        if row["entry_time"] < state[key]: row["status"] = "skipped_overlap"; rows.append(row); continue
                        rf = N.SL_ATR * a15[jt] / entry; row["rf"] = float(rf)
                        if rf < RL.RISK_MIN: row["status"] = "invalid_risk_too_small"; rows.append(row); continue
                        if rf > RL.RISK_MAX: row["status"] = "invalid_risk_too_large"; rows.append(row); continue
                        if rf > RL.SAFETY * (1 / RL.LEV - mm): row["status"] = "excluded_near_liquidation"; rows.append(row); continue
                        legs, mxp, mnp, gross, fd = N.sim_trade(dr, entry, rf, o, h, l, c, t, k0, mm, fund); rpx = entry * rf
                        row.update(status="ok", gross=gross, fund=fd, hold_h=(legs[-1][3] - int(t[k0])) / 3600, tags=">".join(tg for _, _, tg, _ in legs), horizon_cut=bool(k0 + N.CAP15 > n),
                                   mfe_r=float(((mxp - entry) if dr == 1 else (entry - mnp)) / rpx), mae_r=float(((entry - mnp) if dr == 1 else (mxp - entry)) / rpx))
                        if st == "arm": row["tp_in_fill_bar"] = bool((h[k0] >= entry * (1 + N.TP_R * rf)) if dr == 1 else (l[k0] <= entry * (1 - N.TP_R * rf)))
                        if k0 + 288 <= n:
                            hi72, lo72 = h[k0:k0 + 288].max(), l[k0:k0 + 288].min(); row["mfe72_r"] = float(((hi72 - entry) if dr == 1 else (entry - lo72)) / rpx); row["mae72_r"] = float(((entry - lo72) if dr == 1 else (hi72 - entry)) / rpx)
                        else: row["mfe72_r"] = row["mae72_r"] = np.nan
                        state[key] = legs[-1][3]; rng = _rng(sym, sname, scen, arm, ta, seed)
                        pool_w = np.arange(jlo, min(jhi, n - 4) + 1); pool_w = pool_w[t[pool_w] < T_HI]                  # ADDENDUM_2 A3: controls never before/after the signal horizon
                        for nm, pool, nn in (("ctrl", pool_m.get(mon[jt]), N.N_CTRL), ("ctrlw", pool_w, N.N_CTRLW)):
                            if pool is None or len(pool) == 0: row[f"{nm}_gross"] = row[f"{nm}_fund"] = np.nan; continue
                            gs, fs_, tm = [], [], 0
                            for j2 in rng.choice(pool, nn):
                                if j2 + 2 >= n: continue
                                _l, _a, _b, gg, ff_ = N.sim_trade(dr, o[j2 + 1], rf, o, h, l, c, t, j2 + 1, mm, fund); gs.append(gg); fs_.append(ff_); tm = max(tm, int(t[j2 + 1]))
                            row[f"{nm}_gross"] = float(np.mean(gs)) if gs else np.nan; row[f"{nm}_fund"] = float(np.mean(fs_)) if fs_ else np.nan; row[f"{nm}_tmax"] = tm
                        rows.append(row)
    return rows

def build_alerts(d1, d4):
    T = {}
    for sname, (l1, _, _) in SETTINGS.items():
        a = N.htf(d1, l1); b = N.htf(d4, l1); T[sname] = dict(al_A=make_alerts(a, "Day1"), al_B=make_alerts(b, "Hour4"))
    return T

def funding_capped(sym, a, b=DATA_END, get=None):
    """same output as pmo_new.funding but never keeps/uses a settlement after DATA_END (ADDENDUM_2 A4). API limit: /funding_rate/history pages are ordered newest-first with no end-time parameter, so
    the newest pages (which can contain post-DATA_END settlements) are still TRANSFERRED; their post-DATA_END rows are dropped in memory immediately, never stored, used or written."""
    get = get or N.F.get; rows = []; page = 1
    while True:
        d = get(f"/funding_rate/history?symbol={sym}&page_num={page}&page_size=100")
        if not d or not d.get("resultList"): break
        batch = [(x["settleTime"] / 1000.0, x["fundingRate"]) for x in d["resultList"]]; rows += [r for r in batch if a <= r[0] <= b]
        if min(r[0] for r in batch) < a or page >= d.get("totalPage", 1): break
        page += 1
    rows = sorted(set(rows))
    if not rows: return None
    ts = np.array([r[0] for r in rows]); return ts, np.insert(np.cumsum([r[1] for r in rows]), 0, 0.0)

def process(sym, det, outdir, loader, seed=0):
    t0 = time.time(); d1, d4, m15 = loader(sym); meta = dict(sym=sym, d1=len(d1), d4=len(d4), m15=len(m15), taker=det["takerFeeRate"] or 0.0, mmr=det.get("maintenanceMarginRate") or 0.005)
    rows = []; al = []
    if len(d1) >= 400 and len(d4) >= 600 and len(m15) > 1000:
        Tset = build_alerts(d1, d4)
        for sname in SETTINGS:
            for scen in ("A", "B"):
                for ta, dr, ty, W in Tset[sname][f"al_{scen}"]: al.append(dict(sym=sym, setting=sname, scen=scen, dir=dr, t_alert=ta, alert_type=ty))
        fund = None if getattr(loader, "synthetic", False) else funding_capped(sym, N.S_START - 86400, DATA_END)
        rows = run_arms(sym, Tset, m15, meta, fund, seed=zlib.crc32(sym.encode()) ^ seed); meta["ok"] = True
    else: meta["ok"] = False
    for nm, rw in (("trades", rows), ("alerts", al)):
        os.makedirs(f"{outdir}/{nm}", exist_ok=True); pd.DataFrame(rw).to_csv(f"{outdir}/{nm}/{sym}.csv.gz", index=False)
    meta.update(n_rows=len(rows), n_alerts=len(al), seconds=round(time.time() - t0, 1)); os.makedirs(f"{outdir}/meta", exist_ok=True); json.dump(meta, open(f"{outdir}/meta/{sym}.json", "w")); return meta

def load_api(sym):
    d1 = N.F.klines(sym, "Day1", N.HIST_START, DATA_END); d4 = N.F.klines(sym, "Hour4", N.HIST_START, DATA_END); m15 = N.F.klines(sym, "Min15", N.S_START - 300 * 900, DATA_END)
    return d1, d4, m15

def synth_loader(seed=11):
    base = N.synth_loader(seed)
    def load(sym):
        d1, d4, h1, m15 = base(sym); cut = DATA_END
        f = lambda d, st: d[d.time + st <= cut].reset_index(drop=True)
        return f(d1, 86400), f(d4, 14400), f(m15, 900)
    load.synthetic = True; return load

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("universe"); ap.add_argument("--ok-from", default=None); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--budget", type=float, default=70); ap.add_argument("--synthetic", action="store_true"); a = ap.parse_args()
    U_ = json.load(open(a.universe)); syms = list(U_["primary"])
    if a.ok_from: syms = [s for s in syms if os.path.exists(f"{a.ok_from}/{s}.json") and json.load(open(f"{a.ok_from}/{s}.json")).get("ok")]
    todo = [s for s in syms if not os.path.exists(f"{a.out}/meta/{s}.json")]; print(f"to do {len(todo)}/{len(syms)}", flush=True); t_start = time.time(); loader = synth_loader() if a.synthetic else load_api; done = []
    def job(s):
        if time.time() - t_start > a.budget * 60: return
        try:
            m = process(s, U_["detail"].get(s, dict(takerFeeRate=0.0002, maintenanceMarginRate=0.005)), a.out, loader); done.append(s); print(s, "ok" if m["ok"] else "SKIP", m["n_rows"], f"{m['seconds']}s ({len(done)}/{len(todo)})", flush=True)
        except Exception as ex:
            import traceback; print(s, "ERROR", type(ex).__name__, ex, traceback.format_exc()[-500:], flush=True)
    with ThreadPoolExecutor(a.threads) as ex: list(ex.map(job, todo))
    left = [s for s in syms if not os.path.exists(f"{a.out}/meta/{s}.json")]; print("ALL DONE" if not left else f"MORE ({len(left)} left)")
