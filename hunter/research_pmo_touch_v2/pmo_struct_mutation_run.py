"""Mutation harness: injects each known defect into a COPY of pmo_struct_v2.py, runs the redesigned tests on it (synthetic data only) and reports which tests catch it.
Mode A (checks OFF): only the EXTERNAL tests T1/T1b/T2/T4/T5/T6/T7 can catch the defect.  Mode B (checks ON): does the in-simulator assert fire while building the data?
Usage: pmo_struct_mutation_run.py OUTJSON [names...]   (the clean module must pass all tests first)"""
import json, os, subprocess, sys, shutil, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = open(f"{HERE}/pmo_struct_v2.py").read()
V = "                        row.update(lag15=(row[\"sig_time\"] - ta) / 900.0, entry=entry, zz_ok=bool(near[dr][k0]), zz_base=float(zbase[dr].get(mon[k0], np.nan)))\n"
def veto(q): return V + f"                        if dr * (c[k0] - entry) < 0 and (zlib.crc32(f\"{{sym}}|{{sname}}|{{scen}}|{{arm}}|{{ta}}|v\".encode()) % 100) < {q}: continue\n"
MUTS = {
 "M1  break uses the NEXT candle's close": [("        if not ((C[j] >= thr) if margin else (C[j] > K)): continue", "        Cj = C[min(j + 1, len(C) - 1)]\n        if not ((Cj >= thr) if margin else (Cj > K)): continue")],
 "M1c swing used before its confirmation (p+2)": [("(swl <= j - FR)]", "(swl <= j - FR + 1)]")],
 "M2  cancel recognised one candle late": [("if not fill_first and C[k] < L_[X]: return", "if not fill_first and C[k - 1] < L_[X]: return")],
 "M5  first cross one candle early": [("return int(w[0]) + j0 if len(w) else None", "return int(w[0]) + j0 - 1 if len(w) else None")],
 "M5b cross search starts one candle before the break": [('first_cross(x, dr, bp["j"], jhi)', 'first_cross(x, dr, bp["j"] - 1, jhi)'), ('first_cross(x, dr, bm["j"], jhi)', 'first_cross(x, dr, bm["j"] - 1, jhi)')],
 "M3a veto 25% of entries whose entry candle closes against the trade": [(V, veto(25))],
 "M3b veto 50% ...": [(V, veto(50))],
 "M3c veto 100% ...": [(V, veto(100))],
 "M4a additive outcome edge +0.2R per trade": [("gross=gross, fund=fd,", "gross=gross + 0.2 * rf, fund=fd,")],
 "M4b additive outcome edge +0.5R per trade": [("gross=gross, fund=fd,", "gross=gross + 0.5 * rf, fund=fd,")],
 "M6  margin leaks into the direct arms (S/SP)": [("bp = scan_break(Fm, jlo, jhi); bm", "bp = scan_break(Fm, jlo, jhi, margin=True); bm")],
 "M7  v1 bug: margin break uses strict >": [("(C[j] >= thr) if margin", "(C[j] > thr) if margin")],
 "M8  ctrlw pool not limited to t < T_HI (v1 bug)": [("pool_w = pool_w[t[pool_w] < T_HI]", "pool_w = pool_w")],
 "M9  alert processed in every segment it touches (v1 bug)": [("if ta < seg_lo or ta >= seg_hi or ta + W < t[0]: continue", "if ta > t[-1] or ta + W < t[0]: continue")],
 "M10 funding cap not at DATA_END": [("def funding_capped(sym, a, b=DATA_END, get=None):", "def funding_capped(sym, a, b=DATA_END + 86400 * 5, get=None):")],
 "M11 cancel on close below X never happens": [("if not fill_first and C[k] < L_[X]: return", "if False and C[k] < L_[X]: return")],
 "M12 retroactive fill allowed in the arming candle": [("for k in range(arm + 1, last + 1):", "for k in range(arm, last + 1):")],
 "M13 ATR taken from the entry candle (one candle of look-ahead)": [("rf = N.SL_ATR * a15[jt] / entry", "rf = N.SL_ATR * a15[min(jt + 1, n - 1)] / entry")],
 "M14 window 49 candles instead of 48": [("MARGIN, X_LOOK, SWEEP_LOOK, EXP_BARS, FR = 0.0005, 24, 96, 48, 3", "MARGIN, X_LOOK, SWEEP_LOOK, EXP_BARS, FR = 0.0005, 24, 96, 49, 3")],
}
def run(name, env_extra):
    tag = name.split()[0]; mod = f"_mut_{tag}"; src = SRC
    for old, new in MUTS[name]:
        assert src.count(old) >= 1, (name, old); src = src.replace(old, new)
    open(f"{HERE}/{mod}.py", "w").write(src); out = f"{HERE}/_mut_{tag}{env_extra.get('SFX','')}.json"
    env = dict(os.environ, PMO_STRUCT_MODULE=mod, PMO_STRUCT_OUT=out, **{k: v for k, v in env_extra.items() if k != "SFX"}); t0 = time.time()
    r = subprocess.run([sys.executable, f"{HERE}/pmo_struct_tests_v2.py"], capture_output=True, text=True, env=env, cwd=HERE)
    res = json.load(open(out)) if os.path.exists(out) else {}
    return name, res, r.returncode, round(time.time() - t0), r.stdout[-1500:] + r.stderr[-1500:]
if __name__ == "__main__":
    outj = sys.argv[1]; names = [n for n in MUTS if not sys.argv[2:] or n.split()[0] in sys.argv[2:]]; report = {}
    jobs = [(n, dict(PMO_STRUCT_CHECKS="0", SFX="_A")) for n in names] + [(n, dict(PMO_STRUCT_CHECKS="1", PMO_STRUCT_BUILD_ONLY="1", SFX="_B")) for n in names]
    with ThreadPoolExecutor(3) as ex: results = list(ex.map(lambda j: run(*j), jobs))
    for (name, res, rc, secs, tail), (_, ex_) in zip(results, jobs):
        mode = "A_external_only" if ex_["PMO_STRUCT_CHECKS"] == "0" else "B_assert_on"; r = report.setdefault(name, {"patch": [(o[:90], n_[:160]) for o, n_ in MUTS[name]]})
        if mode == "A_external_only": r[mode] = dict(caught_by=[k for k, v in res.items() if isinstance(v, dict) and not v.get("ok")], passed=[k for k, v in res.items() if isinstance(v, dict) and v.get("ok")], seconds=secs, tail=tail[-400:] if not res else "")
        else: r[mode] = dict(simulator_assert_fired="_assert_fired" in res or "T0_run_completes_without_assert" in res, detail=res.get("_assert_fired", "")[:160], seconds=secs)
    json.dump(report, open(outj, "w"), indent=1)
    for name, r in report.items(): print(f"{name:75s} external: {','.join(k.split('_')[0] for k in r['A_external_only']['caught_by']) or 'NOT CAUGHT'} | assert: {'fired' if r['B_assert_on']['simulator_assert_fired'] else 'no'}")
    for f in os.listdir(HERE):
        if f.startswith("_mut_"): os.remove(f"{HERE}/{f}")
