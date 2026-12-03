"""Verification of the PMO implementation and warm-up (4H and 1D). python3 pmo_verify.py DATA_DIR(with BTC_USDT_Hour4.csv, BTC_USDT_Day1.csv) OUT_JSON
(1) exactness vs an independent line-by-line port of TradingView/ta v11 pmo (ewma with nz(result[1], source), roc=ta.roc(src,1));
(2) warm-up: PMO computed from bar 0 vs from bar W later -> bars until |diff| < tol (event-relevant: sigma needs >=100 bars);
(3) event stability: events detected on the full series vs on the series started W bars later (after the convergence region)."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, '.'); import pmo_lib as L
def pine_ewma(src, alpha):
    res = [np.nan] * len(src); prev = np.nan
    for i, x in enumerate(src):
        base = x if np.isnan(prev) else prev  # nz(result[1], source)
        res[i] = alpha * x + (1 - alpha) * base if not np.isnan(x) else np.nan
        prev = res[i] if not np.isnan(res[i]) else prev
    return np.array(res)
def pine_pmo(close, l1=35, l2=20, sg=10):
    c = np.asarray(close, float); roc = np.full(len(c), np.nan); roc[1:] = 100.0 * (c[1:] - c[:-1]) / c[:-1]
    pmo = pine_ewma(10.0 * pine_ewma(roc, 2.0 / l1), 2.0 / l2); sig = pine_ewma(pmo, 2.0 / (sg + 1.0)); return pmo, sig
out = {}
for name in ('Hour4', 'Day1'):
    d = pd.read_csv(f'{sys.argv[1]}/BTC_USDT_{name}.csv'); c = d.close.values
    p, s = L.pmo(c); pp, ps = pine_pmo(c)
    r = dict(bars=len(c), max_abs_diff_vs_pine_port_pmo=float(np.nanmax(abs(p - pp))), max_abs_diff_vs_pine_port_signal=float(np.nanmax(abs(s - ps))))
    for W in (150, 300):
        q, _ = L.pmo(c[W:]); diff = abs(q - p[W:]); idx = np.where(diff > 0.01)[0]; r[f'bars_until_diff<0.01_start_shifted_{W}'] = int(idx[-1] + 1) if len(idx) else 0
    ev_full = [(e['i'], e['type']) for e in L.detect_events(p)]
    q, _ = L.pmo(c[300:]); ev_late = [(e['i'] + 300, e['type']) for e in L.detect_events(q)]
    cut = 300 + 250  # beyond sigma window of the late series
    f = {x for x in ev_full if x[0] >= cut}; l = {x for x in ev_late if x[0] >= cut}
    r['events_after_bar_550_full'] = len(f); r['events_after_bar_550_late_start'] = len(l); r['identical_share_pct'] = round(100 * len(f & l) / max(1, len(f | l)), 1)
    early = [e for e in ev_full if e[0] < 150]; r['events_in_first_150_bars_full_series'] = len(early)
    out[name] = r
json.dump(out, open(sys.argv[2], 'w'), indent=1); print(json.dumps(out, indent=1))
