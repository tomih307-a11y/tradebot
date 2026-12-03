"""Redesigned safety tests for the PMO-Impulse engine (PREREG_PMO_IMPULSE.md section 7 + ADDENDUM_2). SYNTHETIC DATA ONLY: nothing real is fetched or read, Dev/Val/Final are untouched.
Module under test: env PMO_STRUCT_MODULE (default pmo_struct_v2).  Results JSON: env PMO_STRUCT_OUT (default struct_tests_v2.json).  Exit code 1 if any test fails.
Design rule (user): a test must not re-use the function or logic it tests. REF below is a separate, naive, REAL-SPACE (no mirroring trick, no RL.pivots, no scan_break/first_cross/retest_fill) re-implementation written from the PREREG text.
Shared dependencies (listed so nothing is hidden): pmo_lib.pmo (official PMO, verified earlier vs the Pine source), indicators.atr (ATR14), pmo_new.htf/build_alerts (HTF alerts; separately replay-tested in T1b), constants of pmo_new.
  T1  replay at many cut points (event-time cuts and one-bar-earlier cuts)  -> every decision stage known at the cut is identical on truncated data (and nothing appears that the full data does not have)
  T1b HTF alerts truncation
  T2  independent reference: swing, X, K, break, first cross, arming, fill/cancel/expiry, entry price, risk, no-overlap, gross P&L and funding for EVERY arm and alert of every symbol
  T3  in-simulator asserts really fire (a broken first_cross / retest must raise AssertionError)
  T4  hand-built single-candle cases with hard-coded expected answers (ties, equality at the margin, gap open, same-candle cancel+touch, expiry edge, SHORT mirror)
  T5  no-edge random walk: gross R CI must contain 0 and R-Rc CI must not be positive (power is reported separately by the mutation harness)
  T6  data hygiene: unique keys, no signal/control after T_HI, segment ownership, funding cap, descriptive fields
  T7  margin isolation: S/SP/SL are bit-identical when the 0.05% margin changes; only the _rt arms move"""
import importlib, json, os, sys, zlib, bisect, time
import numpy as np, pandas as pd
sys.argv = sys.argv[:1]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "research_reversal"))
MOD = os.environ.get("PMO_STRUCT_MODULE", "pmo_struct_v2"); OUTF = os.environ.get("PMO_STRUCT_OUT", os.path.join(HERE, "struct_tests_v2.json"))
S = importlib.import_module(MOD); import pmo_new as N, pmo_lib as L, rev_lib as RL, rev_stats as RS, pmo_struct_testdata as TD
from indicators import atr as atr_tv
OUT = {}; FAIL = []; T0 = time.time()
def check(name, ok, detail=""):
    OUT[name] = dict(ok=bool(ok), detail=str(detail)[:1500]); print(("PASS " if ok else "FAIL ") + name, str(detail)[:600], flush=True)
    if not ok: FAIL.append(name)
T_HI_REF = N.CUT2 - 86400; DATA_END_REF = N.CUT2; NSYM = int(os.environ.get("PMO_STRUCT_NSYM", "20")); SYMS = [f"SYN{i}_USDT" for i in range(NSYM)]; META = dict(taker=0.0002, mmr=0.005)

# ======================================================================= independent reference (real space, naive loops)
def ref_swings(h, l):
    n = len(h); sh, sl = [], []
    for p in range(3, n - 3):
        if all(h[p] > h[p - q] for q in (1, 2, 3)) and all(h[p] >= h[p + q] for q in (1, 2, 3)): sh.append(p)
        if all(l[p] < l[p - q] for q in (1, 2, 3)) and all(l[p] <= l[p + q] for q in (1, 2, 3)): sl.append(p)
    return sh, sl

def ref_break(d, o, h, l, c, sh, sl, jlo, jhi, margin, sweep):
    """real-space first break. d=+1: X = lowest swing low, K = high of the last swing high before X, break = close > K (or >= K+0.05%K).  d=-1: mirror written out by hand."""
    PX, PK = (sl, sh) if d == 1 else (sh, sl)
    for j in range(jlo, jhi + 1):
        a, b = bisect.bisect_left(PX, jlo - 24), bisect.bisect_right(PX, j - 3); cand = PX[a:b]
        if not cand: continue
        if d == 1: ext = min(l[p] for p in cand); X = max(p for p in cand if l[p] == ext)
        else: ext = max(h[p] for p in cand); X = max(p for p in cand if h[p] == ext)
        if X + 1 <= j and ((min(c[X + 1:j + 1]) < l[X]) if d == 1 else (max(c[X + 1:j + 1]) > h[X])): continue
        k = bisect.bisect_left(PK, X)
        if k == 0: continue
        K = h[PK[k - 1]] if d == 1 else l[PK[k - 1]]; m = 0.0005 * abs(K)
        if d == 1: ok = (c[j] >= K + m) if margin else (c[j] > K)
        else: ok = (c[j] <= K - m) if margin else (c[j] < K)
        if not ok: continue
        pool = [p for p in PX if X - 96 <= p <= X - 4]
        swept = bool(pool) and ((l[X] < min(l[p] for p in pool)) if d == 1 else (h[X] > max(h[p] for p in pool)))
        if sweep and not swept: continue
        prevX = [p for p in PX if p < X]; Ks = PK[:k]
        if d == 1: mss = len(Ks) >= 2 and K < h[Ks[-2]] and len(prevX) > 0 and l[X] < l[prevX[-1]]
        else: mss = len(Ks) >= 2 and K > l[Ks[-2]] and len(prevX) > 0 and h[X] > h[prevX[-1]]
        mok = (c[j] >= K + m) if d == 1 else (c[j] <= K - m); kx = (K <= l[X]) if d == 1 else (K >= h[X])
        return dict(j=j, X=X, K=float(K), swept=bool(swept), mtype="MSS" if mss else "BOS", margin_ok=bool(mok), k_le_x=bool(kx))
    return None

def ref_retest(d, o, h, l, c, arm, X, K, n, ff):
    last = min(arm + 48, n - 2)
    for k in range(arm + 1, last + 1):
        beyond = (c[k] < l[X]) if d == 1 else (c[k] > h[X]); touch = (l[k] <= K) if d == 1 else (h[k] >= K)
        if beyond and not ff: return "rt_cancelled", k, None
        if touch:
            if d == 1: px = o[k] if o[k] <= K else K
            else: px = o[k] if o[k] >= K else K
            return "filled", k, float(px)
        if beyond and ff: return "rt_cancelled", k, None
    return ("rt_expired" if arm + 48 <= n - 2 else "rt_data_end"), last, None

def ref_trade(d, entry, rf, o, h, l, c, t, k0, mm):
    n = len(c); stop = entry * (1 - d * rf); tp = entry * (1 + d * 2 * rf); liq = entry * (1 - 0.1 + mm) if d == 1 else entry * (1 + 0.1 - mm); last = min(n - 1, k0 + 95)
    for k in range(k0, last + 1):
        if (d == 1 and l[k] <= liq) or (d == -1 and h[k] >= liq): return -0.1, int(t[k]) + 900, "liq"
        if (l[k] <= stop) if d == 1 else (h[k] >= stop):
            gap = k > k0 and ((o[k] <= stop) if d == 1 else (o[k] >= stop)); px = o[k] if gap else stop
            if (d == 1 and px <= liq) or (d == -1 and px >= liq): return -0.1, int(t[k]) + 900, "liq"
            return d * (px - entry) / entry, int(t[k]) + 900, "stop"
        if (h[k] >= tp) if d == 1 else (l[k] <= tp): return d * (tp - entry) / entry, int(t[k]) + 900, "tp"
    return d * (c[last] - entry) / entry, int(t[last]) + 900, "timeout"

def ref_run(sym, m15, Tset, fund):
    """returns {(setting, scen, arm, t_alert): record}; a missing key == the engine must NOT produce a row"""
    t15 = m15.time.values; segs = []; s = 0
    for i in range(1, len(t15) + 1):
        if i == len(t15) or t15[i] - t15[i - 1] > 3600:
            if i - s >= 400: segs.append((s, i))
            s = i
    res = {}; last_exit = {}
    for si, (s0, e0) in enumerate(segs):
        t = t15[s0:e0]; o, h, l, c = (m15[k].values[s0:e0] for k in ("open", "high", "low", "close")); n = len(c); a15 = atr_tv(h, l, c, 14); sh, sl = ref_swings(h, l)
        for sname, (l1, _, _) in S.SETTINGS.items():
            P, SG = L.pmo(c, len1=l1, len2=20, sig=10); x = np.zeros(n, int)
            for i in range(1, n):                                                                      # cross written out again (PMO values are the shared official ones)
                if np.isnan(P[i]) or np.isnan(SG[i]) or np.isnan(P[i - 1]) or np.isnan(SG[i - 1]): continue
                if P[i - 1] <= SG[i - 1] and P[i] > SG[i]: x[i] = 1
                elif P[i - 1] >= SG[i - 1] and P[i] < SG[i]: x[i] = -1
            x[:N.WARM15] = 0
            for scen in ("A", "B"):
                for ta, dr, ty, W in Tset[sname][f"al_{scen}"]:
                    own = next((i for i, (a, b) in enumerate(segs) if ta < t15[b - 1] + 900), None)                      # the first kept segment that ends after ta owns the alert
                    if own != si or ta + W < t[0]: continue
                    jlo = int(np.searchsorted(t, ta)); jhi = int(np.searchsorted(t, ta + W - 900, side="right")) - 1
                    if jhi <= jlo + 3: continue
                    bp = ref_break(dr, o, h, l, c, sh, sl, jlo, jhi, False, False); bm = ref_break(dr, o, h, l, c, sh, sl, jlo, jhi, True, False); bsw = ref_break(dr, o, h, l, c, sh, sl, jlo, jhi, False, True)
                    def xc(j0):
                        w = [i for i in range(j0, jhi + 1) if x[i] == dr]; return w[0] if w else None
                    plan = {}
                    plan["S"] = ("go", bp["j"], bp, None) if bp else ("no_confirmation", None, None, None)
                    plan["SL"] = ("go", bsw["j"], bsw, None) if bsw else ("no_confirmation", None, None, None)
                    if bp:
                        j2 = xc(bp["j"]); plan["SP"] = ("go", j2, bp, j2) if j2 is not None else ("no_confirmation", None, bp, None)
                    else: plan["SP"] = ("no_confirmation", None, None, None)
                    if bm:
                        plan["S_rt"] = ("arm", bm["j"], bm, None); j2 = xc(bm["j"])
                        if j2 is None: plan["SP_rt"] = ("no_confirmation", None, bm, None)
                        else:
                            X = bm["X"]; viol = (min(c[X + 1:j2 + 1]) < l[X]) if dr == 1 else (max(c[X + 1:j2 + 1]) > h[X])
                            plan["SP_rt"] = ("rt_cancelled_before_arm", None, bm, j2) if viol else ("arm", j2, bm, j2)
                    else: plan["S_rt"] = plan["SP_rt"] = ("no_confirmation", None, None, None)
                    plan["S_rt_ff"], plan["SP_rt_ff"] = plan["S_rt"], plan["SP_rt"]
                    for arm in S.ARMS_ALL:
                        st, jt, info, jx = plan[arm]; key = (sname, scen, arm); rec = dict(seg=si)
                        if info: rec.update(x_time=int(t[info["X"]]), break_time=int(t[info["j"]] + 900), k_level=float(info["K"]), mtype=info["mtype"], swept=info["swept"], margin_ok=info["margin_ok"], k_le_x=info["k_le_x"])
                        if jx is not None: rec["cross_time"] = int(t[jx] + 900)
                        if st not in ("go", "arm"): rec["status"] = st; res[(sname, scen, arm, ta)] = rec; continue
                        if t[jt] + 900 >= T_HI_REF: continue
                        if jt + 2 >= n or np.isnan(a15[jt]): continue
                        rec.update(sig_time=int(t[jt] + 900), arm_time=int(t[jt] + 900))
                        if st == "go": k0 = jt + 1; entry = float(o[k0]); rec["entry_time"] = int(t[k0])
                        else:
                            fs, kf, fp = ref_retest(dr, o, h, l, c, jt, info["X"], info["K"], n, arm.endswith("_ff"))
                            if fs != "filled": rec.update(status=fs, end_time=int(t[kf])); res[(sname, scen, arm, ta)] = rec; continue
                            k0 = kf; entry = fp; rec.update(entry_time=int(t[k0]), fill_time=int(t[k0]), fill_kind="gap_open" if ((o[kf] <= info["K"]) if dr == 1 else (o[kf] >= info["K"])) else "touch")
                        rec["entry"] = entry; rf = 2.0 * a15[jt] / entry; rec["lag15"] = (rec["sig_time"] - ta) / 900.0
                        if rec["entry_time"] < last_exit.get(key, 0): rec["status"] = "skipped_overlap"
                        elif not (rec.__setitem__("rf", float(rf)) or True): pass
                        elif rf < 0.001: rec["status"] = "invalid_risk_too_small"
                        elif rf > 0.10: rec["status"] = "invalid_risk_too_large"
                        elif rf > 0.7 * (0.1 - META["mmr"]): rec["status"] = "excluded_near_liquidation"
                        else:
                            g, te, how = ref_trade(dr, entry, rf, o, h, l, c, t, k0, META["mmr"]); rec.update(status="ok", gross=g, exit_time=te, how=how, horizon_cut=bool(k0 + 96 > n)); last_exit[key] = te
                            if fund is not None:
                                ft, _, rt = fund; m = (ft > rec["entry_time"]) & (ft <= te); rec["fund"] = float(dr * rt[m].sum())
                        res[(sname, scen, arm, ta)] = rec
    return res

# ======================================================================= build data + run the engine once
print(f"module under test: {MOD}  checks={'on' if S.CHECKS else 'OFF (mutation harness)'}  symbols={NSYM}", flush=True)
DATA = {}; FUND = {}; ALL = []
for sym in SYMS:
    d1, d4, m15 = TD.make(sym); T = S.build_alerts(d1, d4); FUND[sym] = TD.funding(sym); fnd = (FUND[sym][0], FUND[sym][1])
    try: rows = S.run_arms(sym, T, m15, META, fnd, seed=1)
    except AssertionError as e: rows = None; print("SIMULATOR ASSERT FIRED:", e, flush=True); OUT["_assert_fired"] = str(e); check("T0_run_completes_without_assert", False, str(e)); break
    DATA[sym] = (d1, d4, m15, T, pd.DataFrame(rows)); ALL.append(DATA[sym][4].assign(sym=sym))
if FAIL and "T0_run_completes_without_assert" in FAIL:
    json.dump(OUT, open(OUTF, "w"), indent=1); print("FAILED:", FAIL); sys.exit(1)
if os.environ.get("PMO_STRUCT_BUILD_ONLY"):
    OUT["_build_completed_without_assert"] = True; json.dump(OUT, open(OUTF, "w"), indent=1); print("BUILD_ONLY: completed without assert"); sys.exit(0)
ALLDF = pd.concat(ALL, ignore_index=True); print("rows", len(ALLDF), f"build {time.time()-T0:.0f}s", flush=True); print(ALLDF.groupby(["arm", "status"]).size().unstack(fill_value=0).to_string(), flush=True)
KEY = ["setting", "scen", "arm", "t_alert"]

# ======================================================================= T1: replay at many cut points
def isn(v): return v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA
STATIC = ("x_time", "k_level", "mtype", "swept", "margin_ok", "k_le_x")
STAGES = (("break_time", 0), ("cross_time", 0), ("arm_time", 0), ("fill_time", 900), ("end_time", 900), ("entry_time", 900))      # field, extra seconds until the candle that defines it has closed
def known_by(F_, f):
    """earliest cut at which the ENGINE may show stage f of this row: its time, and - for rows that carry a trigger (sig_time) - 2 further candles after the trigger (rows exist only if jt+2<n)"""
    a = int(F_[f]); sg = F_.get("sig_time"); return max(a + (1800 if f in ("fill_time", "end_time", "entry_time") else 0), 0 if isn(sg) else int(sg) + 1800)   # a fill/cancel at bar k needs bar k+1 to exist (last = n-2)
rng = np.random.default_rng(2024); viol = []; n_cuts = 0; n_stage_cmp = 0; n_missing_in_trunc = 0
for sym in SYMS[:8]:
    d1, d4, m15, T, full = DATA[sym]; fnd = (FUND[sym][0], FUND[sym][1]); nd = int(full.duplicated(KEY).sum()); viol += [("duplicate alert rows", sym, nd)] if nd else []; fr = full.drop_duplicates(KEY).set_index(KEY, drop=False)
    evs = []
    for f, ex in STAGES[:5]:
        v = full[f].dropna().astype(np.int64).values + ex; evs += list(v)
    evs = np.array(sorted(set(evs))); evs = evs[(evs > N.S_START + 20 * 86400) & (evs < T_HI_REF)]
    picks = list(rng.choice(evs, 9, replace=False)); picks += [int(p) - 900 for p in picks[:3]] + [int(p) + 900 for p in picks[3:5]]
    for cut in picks:
        cut = int(cut); n_cuts += 1; m15c = m15[m15.time + 900 <= cut].reset_index(drop=True)
        Tc = {sn: {k: [a for a in v if cut - 5 * 86400 <= a[0] <= cut] for k, v in tt.items()} for sn, tt in T.items()}
        try: tr = pd.DataFrame(S.run_arms(sym, Tc, m15c, META, fnd, seed=1))
        except AssertionError as e: viol.append(("assert in truncated run", sym, cut, str(e)[:80])); continue
        if not len(tr): continue
        trk = tr.drop_duplicates(KEY).set_index(KEY, drop=False)
        for key, T_ in trk.iterrows():
            if key not in fr.index: viol.append(("row only in truncated data", sym, key)); continue
            F_ = fr.loc[key]
            for f, ex in STAGES:
                a, b = F_.get(f), T_.get(f)
                if f == "end_time" and T_.get("status") == "rt_data_end": continue
                if not isn(b) and (isn(a) or int(a) != int(b)): viol.append(("truncated stage differs", sym, key, f, a, b)); continue
        sg_start = {i: int(m15.time.values[a]) for i, (a, b) in enumerate(RL.segments(m15.time.values, 900))}
        for key, F_ in fr[(fr.t_alert >= cut - 5 * 86400) & (fr.t_alert <= cut - 4500)].iterrows():                  # the engine skips windows shorter than 5 candles
            if int(((m15c.time >= sg_start[int(F_["seg"])])).sum()) - int((m15c.time > cut).sum()) < 400 + 4 or (m15c.time.values[-1] - sg_start[int(F_["seg"])]) < 404 * 900: continue   # RL.segments drops segments shorter than 400 candles
            T_ = trk.loc[key] if key in trk.index else None
            for f, ex in STAGES:
                a = F_.get(f)
                if isn(a) or known_by(F_, f) > cut: continue
                if f == "end_time" and F_.get("status") == "rt_expired": continue
                n_stage_cmp += 1
                if T_ is None or isn(T_.get(f)) or int(T_.get(f)) != int(a): viol.append(("stage known at cut is missing/different on truncated data", sym, key, f, a, None if T_ is None else T_.get(f), "cut", cut, "cut-ta", cut - key[3])); n_missing_in_trunc += 1
            if T_ is not None and not isn(F_.get("break_time")) and int(F_["break_time"]) <= cut:
                for f in STATIC:
                    if not isn(F_.get(f)) and (isn(T_.get(f)) or not (F_[f] == T_.get(f) or (isinstance(F_[f], float) and np.isclose(F_[f], T_.get(f), rtol=0, atol=1e-9)))): viol.append(("static field differs", sym, key, f, F_[f], T_.get(f)))
            if T_ is not None and not isn(F_.get("entry")) and int(F_["entry_time"]) + 1800 <= cut and (isn(T_.get("entry")) or abs(F_["entry"] - T_["entry"]) > 1e-9): viol.append(("entry price differs", sym, key))
            if F_.get("status") == "ok" and T_ is not None and T_.get("status") == "ok" and int(F_["entry_time"]) + 97 * 900 <= cut and (abs(F_["gross"] - T_["gross"]) > 1e-12 or abs(F_["rf"] - T_["rf"]) > 1e-12): viol.append(("outcome differs", sym, key))
check("T1_replay_many_cut_points", not viol and n_stage_cmp > 300, f"cuts={n_cuts} stage_comparisons={n_stage_cmp} violations={len(viol)} {viol[:3]}")

# ---- T1b: HTF alerts are the same on truncated HTF data
vb = []; nb = 0
for sym in SYMS[:4]:
    d1, d4, m15, T, full = DATA[sym]
    for cut in rng.choice(np.arange(N.S_START + 30 * 86400, T_HI_REF, 86400), 5, replace=False):
        cut = int(cut); Tc = S.build_alerts(d1[d1.time + 86400 <= cut].reset_index(drop=True), d4[d4.time + 14400 <= cut].reset_index(drop=True))
        for sn in T:
            for k in ("al_A", "al_B"):
                a = [x for x in T[sn][k] if x[0] <= cut]; b = [x for x in Tc[sn][k] if x[0] <= cut]; nb += len(a)
                if a != b: vb.append((sym, sn, k, cut, len(a), len(b)))
check("T1b_htf_alerts_truncation", not vb and nb > 50, f"alerts compared={nb} mismatches={len(vb)} {vb[:2]}")

# ======================================================================= T2: independent reference vs engine, every arm and alert
mis = []; cmp_n = 0; miss_rows = 0; extra_rows = 0; per_arm = {}; EPS = 1e-9
ENTERED = {"ok", "skipped_overlap", "invalid_risk_too_small", "invalid_risk_too_large", "excluded_near_liquidation"}
for sym in SYMS:
    d1, d4, m15, T, full = DATA[sym]; ref = ref_run(sym, m15, T, FUND[sym]); eng = {(r.setting, r.scen, r.arm, r.t_alert): r for r in full.itertuples(index=False)}
    for k in set(ref) | set(eng):
        if k not in eng: miss_rows += 1; mis.append(("row missing in engine", sym, k)); continue
        if k not in ref: extra_rows += 1; mis.append(("row not expected by reference", sym, k, eng[k].status)); continue
        R, E = ref[k], eng[k]; cmp_n += 1; per_arm[k[2]] = per_arm.get(k[2], 0) + 1
        if R["status"] != E.status: mis.append(("status", sym, k, R["status"], E.status)); continue
        for f in ("x_time", "break_time", "k_level", "mtype", "swept", "margin_ok", "k_le_x", "cross_time", "sig_time", "arm_time", "entry_time", "fill_time", "end_time", "fill_kind", "entry", "rf", "lag15", "gross", "fund", "seg"):
            a, b = R.get(f), getattr(E, f, None)
            if isn(a) and isn(b): continue
            if isn(a) != isn(b) or (not (a == b) and not (isinstance(a, float) and abs(a - b) <= EPS * max(1, abs(a)))): mis.append((f, sym, k, a, b)); break
        if R["status"] == "ok" and bool(E.horizon_cut) != R["horizon_cut"]: mis.append(("horizon_cut", sym, k))
check("T2_independent_reference_all_arms", not mis and cmp_n > 3000, f"keys compared={cmp_n} per_arm={per_arm} missing={miss_rows} extra={extra_rows} mismatches={len(mis)} {mis[:4]}")

# ======================================================================= T3: the simulator asserts really fire
if S.CHECKS:
    sym = SYMS[0]; d1, d4, m15, T, full = DATA[sym]; fired = {}
    def attempt(name, patch):
        saved = {k: getattr(S, k) for k in patch}
        try:
            for k, v in patch.items(): setattr(S, k, v)
            S.run_arms(sym, T, m15, META, None, seed=1); fired[name] = False
        except AssertionError: fired[name] = True
        finally:
            for k, v in saved.items(): setattr(S, k, v)
    fc, rf_ = S.first_cross, S.retest_fill
    attempt("first_cross one bar early", dict(first_cross=lambda x, dr, j0, jhi: (lambda r: None if r is None else r - 1)(fc(x, dr, j0, jhi))))
    attempt("first_cross from break-1", dict(first_cross=lambda x, dr, j0, jhi: fc(x, dr, j0 - 1, jhi)))
    attempt("first_cross second cross", dict(first_cross=lambda x, dr, j0, jhi: (lambda r: None if r is None else (fc(x, dr, r + 1, jhi) or r))(fc(x, dr, j0, jhi))))
    attempt("fill one bar early", dict(retest_fill=lambda Fm, arm, X, K, n, fill_first=False: (lambda r: r if r[0] != "filled" else (r[0], r[1] - 1, r[2]))(rf_(Fm, arm, X, K, n, fill_first))))
    attempt("fill in arming bar", dict(retest_fill=lambda Fm, arm, X, K, n, fill_first=False: ("filled", arm, float(K))))
    attempt("fill after window", dict(retest_fill=lambda Fm, arm, X, K, n, fill_first=False: ("filled", min(arm + 60, n - 3), float(K))))
    check("T3_in_simulator_asserts_fire", all(fired.values()) and len(fired) == 6, fired)
else: print("T3 skipped (checks switched off by the mutation harness)")

# ======================================================================= T4: hand-built single-candle cases (hard-coded expectations, no shared logic)
def mk_long():
    """K=1000 (swing high p=10), X = swing low p=16 (L=950, confirmed at 19); closes after: 1000.0 (equal), 1000.4 (plain break), 1000.5 (== K+0.05%K: margin break), 1001"""
    H = [960, 962, 964, 966, 968, 970, 975, 980, 990, 995, 1000, 990, 985, 980, 975, 970, 960, 962, 964, 966, 1000.0, 1000.5, 1000.6, 1001.5, 1002, 1002, 1002, 1002]
    Lw = [h - 10 for h in H]; Lw[10] = 985; Lw[11] = 975; Lw[12] = 965; Lw[13] = 960; Lw[14] = 955; Lw[15] = 952; Lw[16] = 950; Lw[17] = 956; Lw[18] = 960; Lw[19] = 962
    C = [h - 5 for h in H]; C[19] = 964; C[20] = 1000.0; C[21] = 1000.4; C[22] = 1000.5; C[23] = 1001.0; C[24] = 1001; C[25] = 1001; C[26] = 1001; C[27] = 1001
    H[20] = 1000.2; H[21] = 1000.5; H[22] = 1000.5; H[23] = 1001.5; H[24] = 1002; Lw[20] = 990; Lw[21] = 995; Lw[22] = 999; Lw[23] = 999; Lw[24] = 1000; Lw[25] = 1000; Lw[26] = 1000; Lw[27] = 1000
    O = list(C); return np.array(O, float), np.array(H, float), np.array(Lw, float), np.array(C, float)
o, h, l, c = mk_long(); u = []
for d, mir in ((1, lambda a: a), (-1, lambda a: 2000.0 - a)):                          # SHORT = exact mirror around 1000 (all numbers exactly representable)
    oo, hh, ll, cc = (mir(o), mir(l), mir(h), mir(c)) if d == -1 else (o, h, l, c)
    F = S.frames(oo, hh, ll, cc)[d]
    pl = S.scan_break(F, 19, 27); mg = S.scan_break(F, 19, 27, margin=True)
    exp = dict(plain=(21, 16), margin=(22, 16))                                          # plain: close 1000.4 > 1000 (the close equal to K at bar 20 is NOT a break); margin: 1000.5 >= 1000.5 (EQUALITY arms)
    if not (pl and (pl["j"], pl["X"]) == exp["plain"] and abs(abs(pl["K"]) - 1000.0) < 1e-9 if pl else False): u.append((d, "plain break", pl))
    if not (mg and (mg["j"], mg["X"]) == exp["margin"]): u.append((d, "margin break (>=, equality)", mg))
    if pl and pl["margin_ok"]: u.append((d, "margin_ok true for plain break 1000.4", pl))
    if mg and not mg["margin_ok"]: u.append((d, "margin_ok false at equality", mg))
    if pl and pl["k_le_x"]: u.append((d, "k_le_x true on normal case", pl))
    if pl and pl["mtype"] != "BOS": u.append((d, "mtype", pl["mtype"]))
    X_ = 16; K_ = 1000.0 * d if d == 1 else -1000.0
# swing delay: X at 16 is confirmed at 19; scanning with jhi=18 must find nothing even though closes would not break anyway; scanning window ending at bar 18 uses no swing
F1 = S.frames(o, h, l, c)[1]; chk = S.scan_break(F1, 17, 18)
if chk is not None: u.append(("no break/swing before p+3", chk))

def mk_arrays(n=90, X_low=95.0):
    O = np.full(n, 110.0); Hh = np.full(n, 111.0); Lw = np.full(n, 109.0); C = np.full(n, 110.0); Hh[:] = 111; return O, Hh, Lw, C
def RT(case, d=1, ff=False, n=90, arm=20, Xi=5, K=100.0):
    O, Hh, Lw, C = mk_arrays(n); Lw[Xi] = 95.0; Hh[Xi] = 99.0; O[Xi] = C[Xi] = 97.0
    for k, v in case.items():
        for nm, val in v.items(): {"O": O, "H": Hh, "L": Lw, "C": C}[nm][k] = val
    if d == -1: O, Hh, Lw, C = 200.0 - O, 200.0 - Lw, 200.0 - Hh, 200.0 - C; Kr = 200.0 - K
    else: Kr = K
    F = S.frames(O, Hh, Lw, C)[d]; Kf = Kr if d == 1 else -Kr
    st, k, fp = S.retest_fill(F, arm, Xi, Kf, n, fill_first=ff)
    return st, k, (None if fp is None else (fp if d == 1 else 200.0 - (-fp)))             # price back in real space
exp_cases = [
    ("touch at K exactly fills at K (arming+1)", {21: dict(L=100.0)}, False, ("filled", 21, 100.0)),
    ("arming candle touch is ignored, next candle fills", {20: dict(L=99.0), 22: dict(L=99.5)}, False, ("filled", 22, 100.0)),
    ("low a hair above K does not fill; expires", {21: dict(L=100.01)}, False, ("rt_expired", 68, None)),
    ("fill in last valid candle arm+48", {68: dict(L=99.9)}, False, ("filled", 68, 100.0)),
    ("touch at arm+49 is too late", {69: dict(L=99.9)}, False, ("rt_expired", 68, None)),
    ("gap open below K fills at the open", {21: dict(O=98.0, L=97.0, H=111.0)}, False, ("filled", 21, 98.0)),
    ("close below X without touching K -> cancel", {21: dict(L=105.0, C=94.0)}, False, ("rt_cancelled", 21, None)),
    ("close exactly at X low is NOT a cancel (strict)", {21: dict(C=95.0, L=95.0, O=110.0)}, False, ("filled", 21, 100.0)),
    ("same candle: touch K AND close below X -> cancel first (frozen order)", {21: dict(L=94.0, C=94.5)}, False, ("rt_cancelled", 21, None)),
    ("same candle with fill-first (descriptive ordering) -> fill", {21: dict(L=94.0, C=94.5)}, True, ("filled", 21, 100.0)),
    ("cancel one bar before a touching bar", {21: dict(L=105.0, C=94.0), 22: dict(L=99.0)}, False, ("rt_cancelled", 21, None)),
]
for d in (1, -1):
    for name, case, ff, exp in exp_cases:
        got = RT(case, d, ff); e = exp
        if got[0] != e[0] or got[1] != e[1] or (e[2] is None) != (got[2] is None) or (e[2] is not None and abs(got[2] - e[2]) > 1e-9): u.append((d, name, got, e))
st, k, fp = RT({}, 1, False, n=50, arm=20); 
if st != "rt_data_end" and not (st == "rt_data_end"): u.append(("data end before the 12h window ends", st, k))
if k != 48: u.append(("data_end last index", k))
check("T4_single_candle_cases", not u, f"cases run={len(exp_cases)*2 + 5} failures={len(u)} {u[:4]}")

# ======================================================================= T5: random walk -> no edge
ok = ALLDF[ALLDF.status == "ok"].copy(); ok["week"] = pd.to_datetime(ok.sig_time, unit="s").dt.strftime("%G-%V"); ok["exit_time"] = ok.entry_time + ok.hold_h * 3600; RS.add_r(ok, RS.PRIMARY)
ok["Rgross"] = ok.gross / ok.rf; ok["Rdiff"] = ok[f"R_{RS.PRIMARY}"] - ok[f"Rc_{RS.PRIMARY}"]; rows5 = []; bad5 = []
for (arm, dr), dd in ok[ok.arm.isin(S.ARMS_ALL)].groupby(["arm", "dir"]):
    if len(dd) < 150: continue
    lo_g, hi_g, _ = RS.cluster_boot(dd.Rgross.values, dd.week.values, dd.sym.values); lo_d, hi_d, _ = RS.cluster_boot(dd.Rdiff.dropna().values, dd.week[dd.Rdiff.notna()].values, dd.sym[dd.Rdiff.notna()].values)
    rows5.append((arm, dr, len(dd), round(dd.Rgross.mean(), 3), round(lo_g, 3), round(hi_g, 3), round(dd[f"R_{RS.PRIMARY}"].mean(), 3), round(dd.Rdiff.mean(), 3), round(lo_d, 3), round(hi_d, 3)))
    _, _, p_g = RS.cluster_boot(dd.Rgross.values, dd.week.values, dd.sym.values); _, _, p_d = RS.cluster_boot(dd.Rdiff.dropna().values, dd.week[dd.Rdiff.notna()].values, dd.sym[dd.Rdiff.notna()].values)
    if p_g < 0.001 or p_d < 0.001 or dd[f"R_{RS.PRIMARY}"].mean() > 0: bad5.append((arm, dr, round(p_g, 4), round(p_d, 4)))             # 24 tests -> 0.001 each keeps the false-alarm rate ~2%
print(pd.DataFrame(rows5, columns=["arm", "dir", "n", "grossR", "g_lo", "g_hi", "netR", "net-ctrl", "d_lo", "d_hi"]).to_string(index=False), flush=True)
check("T5_no_edge_random_walk", not bad5 and len(rows5) >= 8, f"cells={len(rows5)} cells_with_apparent_edge={bad5}")

# ======================================================================= T6: data hygiene
v6 = []
dup = ALLDF.duplicated(["sym"] + KEY).sum()
if dup: v6.append(("duplicate keys", int(dup)))
if (ALLDF.t_alert >= T_HI_REF).any(): v6.append("alert at/after T_HI")
if (ALLDF.sig_time.dropna() > T_HI_REF).any(): v6.append("signal after T_HI")
for col in ("ctrl_tmax", "ctrlw_tmax"):
    if col in ALLDF and (ALLDF[col].dropna() > T_HI_REF).any(): v6.append(f"{col} after T_HI: {int((ALLDF[col].dropna() > T_HI_REF).sum())}")   # control decision bar < T_HI  <=>  its entry (next open) <= T_HI
if (ALLDF[["entry_time"]].dropna().entry_time < ALLDF.loc[ALLDF.entry_time.notna(), "sig_time"]).any(): v6.append("entry before signal")
for sym in SYMS:
    d1, d4, m15, T, full = DATA[sym]; t15 = m15.time.values; sg = RL.segments(t15, 900); ok_ = full[full.entry_time.notna()]
    for r in ok_.itertuples():
        a, b = sg[int(r.seg)]
        if not (t15[a] <= r.x_time <= r.entry_time <= t15[b - 1]): v6.append(("row spans two segments", sym, r.arm, r.t_alert)); break
late = []
for sym in SYMS[:10]:
    d1, d4, m15, T, _ = DATA[sym]; Tl = {sn: {k: [(T_HI_REF - 3600 * hh, dr, "touch", W) for hh in range(1, 13) for dr in (1, -1)] for k, W in (("al_A", 172800), ("al_B", 86400))} for sn in T}
    late.append(pd.DataFrame(S.run_arms(sym, Tl, m15, META, (FUND[sym][0], FUND[sym][1]), seed=3)).assign(sym=sym))
late = pd.concat(late, ignore_index=True); lt = late[late.status == "ok"]; n_late_ctrl = int(lt.ctrlw_tmax.notna().sum()) if "ctrlw_tmax" in lt else 0
if n_late_ctrl < 20: v6.append(("injected late alerts produced too few trades with controls", n_late_ctrl))
for col in ("ctrl_tmax", "ctrlw_tmax"):
    if col in lt and (lt[col].dropna() > T_HI_REF).any(): v6.append(f"injected late alerts: {col} after T_HI: {int((lt[col].dropna() > T_HI_REF).sum())} of {int(lt[col].notna().sum())}")
if late.entry_time.notna().any() and (late.sig_time.dropna() >= T_HI_REF).any(): v6.append("signal at/after T_HI on injected late alerts")
# funding cap with a fake newest-first paginated endpoint that contains post-DATA_END settlements
ts_all = np.arange(N.S_START - 3 * 86400, DATA_END_REF + 12 * 86400, 8 * 3600.0); rate = np.random.default_rng(3).normal(0.0001, 0.0003, len(ts_all)); newest = np.argsort(-ts_all)
pages = [newest[i:i + 100] for i in range(0, len(newest), 100)]; calls = []
def fake_get(path):
    pg = int(path.split("page_num=")[1].split("&")[0]); calls.append(pg)
    return dict(resultList=[dict(settleTime=int(ts_all[i] * 1000), fundingRate=float(rate[i])) for i in pages[pg - 1]], totalPage=len(pages))
fa = S.funding_capped("FAKE", N.S_START - 86400, get=fake_get)
if fa is None or fa[0].max() > DATA_END_REF: v6.append(("funding after DATA_END kept", None if fa is None else float(fa[0].max())))
m = (ts_all >= N.S_START - 86400) & (ts_all <= DATA_END_REF)
if fa is not None and (len(fa[0]) != m.sum() or abs(fa[1][-1] - rate[m].sum()) > 1e-12): v6.append("funding sums differ from brute force")
fund_ok = fa is not None and fa[0].max() <= DATA_END_REF
# descriptive fields
rt_ok = ALLDF[ALLDF.arm.isin(["S_rt", "SP_rt", "S_rt_ff", "SP_rt_ff"]) & ALLDF.entry_time.notna()]
if rt_ok.fill_kind.isna().any() or not set(rt_ok.fill_kind.unique()) <= {"touch", "gap_open"}: v6.append("fill_kind missing/invalid")
if not (rt_ok.fill_kind == "gap_open").any() or not (rt_ok.fill_kind == "touch").any(): v6.append("fill_kind: synthetic data should contain both kinds")
if ALLDF[ALLDF.arm.isin(["S", "SP", "SL"])].get("fill_kind", pd.Series(dtype=object)).notna().any(): v6.append("fill_kind set on a direct arm")
if "k_le_x" not in ALLDF or ALLDF.k_le_x.dropna().empty: v6.append("k_le_x missing")
check("T6_data_hygiene", not v6, f"rows={len(ALLDF)} gap_hole_segments_used={sum(len(RL.segments(DATA[s][2].time.values, 900)) for s in SYMS)} fill_kind={rt_ok.fill_kind.value_counts().to_dict()} k_le_x_true={int(ALLDF.k_le_x.fillna(False).astype(bool).sum())} late_alert_trades_with_controls={n_late_ctrl} funding_pages_fetched={len(set(calls))} violations={v6[:4]}")

# ======================================================================= T7: margin isolation
v7 = []; base_cols = ["status", "break_time", "x_time", "k_level", "cross_time", "entry_time", "entry", "gross", "sig_time"]
orig = S.MARGIN
try:
    for sym in SYMS[:4]:
        d1, d4, m15, T, full = DATA[sym]
        for mg in (0.0, 0.002):
            S.MARGIN = mg; alt = pd.DataFrame(S.run_arms(sym, T, m15, META, (FUND[sym][0], FUND[sym][1]), seed=1))
            for arm in ("S", "SP", "SL"):
                a = full[full.arm == arm].set_index(KEY)[base_cols]; b = alt[alt.arm == arm].set_index(KEY)[base_cols]
                if not a.equals(b): v7.append((sym, arm, mg, "direct arm changed with the margin"))
            a = full[full.arm == "S_rt"].set_index(KEY)[base_cols]; b = alt[alt.arm == "S_rt"].set_index(KEY)[base_cols]
            if mg == 0.002 and a.equals(b): v7.append((sym, "S_rt unchanged by a 4x larger margin: margin not applied?"))
finally: S.MARGIN = orig
check("T7_margin_applies_only_to_rt_arms", not v7, f"symbols=4 margins=[0, 0.2%] violations={len(v7)} {v7[:3]}")

json.dump(OUT, open(OUTF, "w"), indent=1); print(f"FAILED: {FAIL if FAIL else 'none'}   ({time.time()-T0:.0f}s)"); sys.exit(1 if FAIL else 0)
