"""The five Lookahead / safety tests required by PREREG_PMO_IMPULSE.md section 7 (synthetic data only; nothing real is fetched). Exit code 1 on any failure."""
import json, sys, numpy as np, pandas as pd
sys.argv = sys.argv[:1]; sys.path.insert(0, ".")
import pmo_struct as S, pmo_new as N, rev_lib as RL
OUT = {}; FAIL = []
def check(name, ok, detail=""):
    OUT[name] = dict(ok=bool(ok), detail=detail); print(("PASS " if ok else "FAIL ") + name, detail, flush=True)
    if not ok: FAIL.append(name)
ld = S.synth_loader(); SYMS = [f"SYN{i}_USDT" for i in range(8)]; META = dict(taker=0.0002, mmr=0.005)
DET = {}
for sym in SYMS:
    d1, d4, m15 = ld(sym); T = S.build_alerts(d1, d4); rows = S.run_arms(sym, T, m15, META, None, np.random.default_rng(5)); DET[sym] = (d1, d4, m15, T, pd.DataFrame(rows))
ALL = pd.concat([v[4] for v in DET.values()], ignore_index=True); print("rows", len(ALL), ALL.groupby(["arm", "status"]).size().unstack(fill_value=0).to_string(), flush=True)

# ---- Test 1: truncation (every arm incl. retest): rows before the cut are identical on truncated data
cmp_cols = ["status", "sig_time", "entry_time", "entry", "rf", "gross", "tags", "hold_h", "mfe_r", "mae_r", "mfe72_r", "mae72_r", "x_time", "break_time", "k_level", "mtype", "swept", "margin_ok", "cross_time", "fill_time", "arm_time", "end_time", "lag15"]
bad = 0; compared = 0; per_arm = {}
for sym in SYMS[:4]:
    d1, d4, m15, T, full = DET[sym]; cut = N.S_START + 130 * 86400
    f1 = lambda d, st: d[d.time + st <= cut].reset_index(drop=True)
    d1c, d4c, m15c = f1(d1, 86400), f1(d4, 14400), f1(m15, 900)
    Tc = S.build_alerts(d1c, d4c); trunc = pd.DataFrame(S.run_arms(sym, Tc, m15c, META, None, np.random.default_rng(5)))
    lim = cut - (48 + 12 + 72 + 6) * 3600; key = ["setting", "scen", "arm", "t_alert"]
    a = full[full.t_alert <= lim].set_index(key); b = trunc[trunc.t_alert <= lim].set_index(key)
    if len(a) != len(b) or set(a.index) != set(b.index): bad += 1; print("index mismatch", sym, len(a), len(b)); continue
    for c in cmp_cols:
        if c not in a.columns and c not in b.columns: continue
        x, y = a[c].reindex(b.index), b[c]
        eq = (x == y) | (x.isna() & y.isna()) | (np.isclose(pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce"), rtol=0, atol=1e-12, equal_nan=True))
        if not eq.all(): bad += int((~eq).sum()); print("column differs", sym, c, int((~eq).sum()))
    compared += len(a)
    for arm in S.ARMS: per_arm[arm] = per_arm.get(arm, 0) + int((a.reset_index().arm == arm).sum())
check("T1_truncation_identical_all_arms", bad == 0 and compared > 0, f"rows compared={compared} per_arm={per_arm} mismatches={bad}")

# ---- Test 2: swing confirmation delay + differential check against an independent naive implementation + structure on data truncated at the decision bar
def naive(Fm, jlo, jhi, margin, sweep):
    H, L_, C = Fm["H"], Fm["L"], Fm["C"]; n = len(C)
    def swing_low(p): return p >= 3 and p + 3 < n and all(L_[p] < L_[p - q] for q in (1, 2, 3)) and all(L_[p] <= L_[p + q] for q in (1, 2, 3))
    def swing_high(p): return p >= 3 and p + 3 < n and all(H[p] > H[p - q] for q in (1, 2, 3)) and all(H[p] >= H[p + q] for q in (1, 2, 3))
    for j in range(jlo, jhi + 1):
        lows = [p for p in range(max(3, jlo - S.X_LOOK), j - 2) if swing_low(p)]                     # confirmed at p+3 <= j
        if not lows: continue
        mn = min(L_[p] for p in lows); X = max(p for p in lows if L_[p] == mn)
        if X + 1 <= j and min(C[X + 1:j + 1]) < L_[X]: continue
        hs = [p for p in range(3, X) if swing_high(p)]
        if not hs: continue
        K = H[hs[-1]]; thr = K + (S.MARGIN * abs(K) if margin else 0.0)
        if not C[j] > thr: continue
        pool = [p for p in range(max(3, X - S.SWEEP_LOOK), X - 3) if swing_low(p)]; swept = bool(pool and L_[X] < min(L_[p] for p in pool))
        if sweep and not swept: continue
        return j, X, float(K)
    return None
rng = np.random.default_rng(3); n_cmp = 0; mism = 0; lead_viol = 0; trunc_viol = 0; found = 0
for sym in SYMS[:3]:
    d1, d4, m15, T, full = DET[sym]; s0, e0 = RL.segments(m15.time.values, 900)[0]; o, h, l, c = (m15[k].values[s0:e0] for k in ("open", "high", "low", "close")); FM = S.frames(o, h, l, c)
    for _ in range(150):
        dr = int(rng.choice([1, -1])); jlo = int(rng.integers(400, len(c) - 400)); jhi = jlo + int(rng.choice([96, 192])); mg = bool(rng.integers(0, 2)); sw = bool(rng.integers(0, 2))
        a = S.scan_break(FM[dr], jlo, jhi, mg, sw); b = naive(FM[dr], jlo, jhi, mg, sw); n_cmp += 1
        if (a is None) != (b is None) or (a and (a["j"], a["X"], round(a["K"], 9)) != (b[0], b[1], round(b[2], 9))): mism += 1
        if a:
            found += 1
            if a["j"] < a["X"] + S.FR: lead_viol += 1                                             # swing X must be confirmed (X+3) before the break bar
            Ft = S.frames(o[:a["j"] + 1], h[:a["j"] + 1], l[:a["j"] + 1], c[:a["j"] + 1]); at = S.scan_break(Ft[dr], jlo, jhi if jhi <= a["j"] else a["j"], mg, sw)
            if at is None or (at["j"], at["X"], round(at["K"], 9)) != (a["j"], a["X"], round(a["K"], 9)): trunc_viol += 1   # same decision using data up to the break bar only
check("T2_swing_confirmation_delay_and_independent_implementation", mism == 0 and lead_viol == 0 and trunc_viol == 0, f"windows={n_cmp} breaks_found={found} naive_mismatch={mism} confirm_delay_violations={lead_viol} data_cut_at_break_violations={trunc_viol}")

# ---- Test 3: no retroactive execution (timestamps ordering for every row of every arm)
v3 = []
for r in ALL[ALL.status == "ok"].itertuples():
    if r.entry_time < r.sig_time: v3.append(("entry<sig", r.arm))
    if r.arm in ("S", "SL") and r.sig_time != r.break_time: v3.append(("S sig!=break", r.arm))
    if r.arm == "SP" and not (r.sig_time == r.cross_time and r.cross_time >= r.break_time): v3.append(("SP order", r.arm))
    if r.arm in ("S_rt", "SP_rt"):
        if not (r.fill_time >= r.arm_time and r.arm_time >= r.break_time): v3.append(("rt fill/arm/break order", r.arm))
        if r.arm == "SP_rt" and not (r.arm_time == max(r.break_time, r.cross_time) and r.cross_time >= r.break_time): v3.append(("SP_rt arm", r.arm))
        if r.arm == "S_rt" and r.arm_time != r.break_time: v3.append(("S_rt arm!=break", r.arm))
    if r.arm in ("S", "SL", "SP") and not (r.entry_time == r.sig_time): v3.append(("direct entry not at next open", r.arm))
    if r.sig_time <= r.t_alert: v3.append(("signal not after alert", r.arm))
check("T3_no_retroactive_execution", not v3, f"ok_rows={int((ALL.status=='ok').sum())} violations={len(v3)} {v3[:3]}")

# ---- Test 4: cancellation / expiry correctness for the retest arms (recomputed from raw candles)
v4 = []; n_f = n_c = n_e = 0
for sym in SYMS[:4]:
    d1, d4, m15, T, full = DET[sym]; t = m15.time.values; seg = RL.segments(t, 900)
    for s0, e0 in seg:
        tt = t[s0:e0]; o, h, l, c = (m15[k].values[s0:e0] for k in ("open", "high", "low", "close")); FM = S.frames(o, h, l, c); idx = {int(v): i for i, v in enumerate(tt)}
        for r in full[full.arm.isin(["S_rt", "SP_rt"]) & full.status.isin(["ok", "rt_cancelled", "rt_expired"]) & full.x_time.notna()].itertuples():
            if int(r.x_time) not in idx: continue
            Fm = FM[r.dir]; X = idx[int(r.x_time)]; arm = idx[int(r.arm_time)] - 1; K = r.dir * r.k_level
            if r.status == "ok":
                n_f += 1; k = idx[int(r.fill_time)]
                if k - arm > S.EXP_BARS or k <= arm: v4.append(("fill outside window", sym))
                if Fm["C"][X + 1:k + 1].min() < Fm["L"][X]: v4.append(("fill after close below X", sym))
                if any(Fm["L"][kk] <= K for kk in range(arm + 1, k)): v4.append(("earlier touch not filled", sym))
            elif r.status == "rt_cancelled":
                n_c += 1; k = idx[int(r.end_time)]
                if not Fm["C"][k] < Fm["L"][X]: v4.append(("cancel without close below X", sym))
                if any(Fm["L"][kk] <= K for kk in range(arm + 1, k)): v4.append(("cancel after a touch", sym))
            else:
                n_e += 1
                if any(Fm["L"][kk] <= K for kk in range(arm + 1, min(arm + S.EXP_BARS, len(o) - 2) + 1)): v4.append(("expired though touched", sym))
                if Fm["C"][arm + 1:min(arm + S.EXP_BARS, len(o) - 2) + 1].min() < Fm["L"][X]: v4.append(("expired though cancelled", sym))
check("T4_cancel_and_expiry", not v4 and n_f > 0, f"filled={n_f} cancelled={n_c} expired={n_e} violations={len(v4)} {v4[:3]}")

# ---- Test 5: synthetic random walk (no edge) -> no arm should show a positive edge
import rev_stats as RS
ok = ALL[ALL.status == "ok"].copy(); ok["week"] = pd.to_datetime(ok.sig_time, unit="s").dt.strftime("%G-%V"); ok["exit_time"] = ok.entry_time + ok.hold_h * 3600; RS.add_r(ok, RS.PRIMARY)
rows5 = []; pos = 0
for (arm, dr), d in ok.groupby(["arm", "dir"]):
    lo, hi, p = RS.cluster_boot(d[f"R_{RS.PRIMARY}"].values, d.week.values, d.sym.values); rows5.append((arm, dr, len(d), round(d[f"R_{RS.PRIMARY}"].mean(), 3), round(lo, 3), round(hi, 3), round(d[f"Rc_{RS.PRIMARY}"].mean(), 3)))
    if lo > 0: pos += 1
print(pd.DataFrame(rows5, columns=["arm", "dir", "n", "netR", "ci_lo", "ci_hi", "ctrl"]).to_string(index=False))
check("T5_no_edge_on_random_walk", pos == 0 and all(r[3] < 0.1 for r in rows5), f"cells={len(rows5)} cells_with_positive_ci={pos}")
json.dump(OUT, open("struct_tests.json", "w"), indent=1); print("FAILED:", FAIL if FAIL else "none"); sys.exit(1 if FAIL else 0)
