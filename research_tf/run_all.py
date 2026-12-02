"""Unified runner. Stages:
  dev    : data PHYSICALLY truncated at the start of the final block; runs every variant; writes results/trades_devval.csv + signals_devval.csv (final-period data never seen).
  select : picks ONE (variant, exit) per model D..H on the VALIDATION block only (n>=40) and writes config_frozen.json (+ rule hash). Baselines A/B/C are frozen as round 1 (exit X1).
  final  : refuses to run twice; evaluates the frozen configs on the final block (full data) and the matched random control; writes results/trades_final.csv, controls.csv, marker FINAL_OPENED.
Usage: python3 run_all.py dev|select|final"""
import glob, hashlib, json, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np
import pandas as pd
import common as C
import model_d, model_e, model_f, model_g, model_h, model_timing, model_baseline

MODS = (model_d, model_e, model_f, model_g, model_h, model_timing, model_baseline)
EXCLUDE = set()
RES = f"results_{C.FRAME}"; MARGIN = 120; STEP = C.CFG["STEP"]; MINB = 400 if C.FRAME == "15m" else 300; LISTDIR = "15m" if C.FRAME == "15m" else "1h"; FROZEN = f"config_frozen_{C.FRAME}.json"                                   # bars purged before each cut (24h exit cap + fill windows)
SELECTABLE = {"D": ["D_T0", "D_T1", "D_T2"], "E": ["E_R38", "E_R50", "E_R62"], "F": ["F_edge", "F_mid"], "G": ["G_any", "G_clv60", "G_clv75"], "H": ["H_comp_T0", "H_comp_T1"]}
BASELINES = {"A": "A", "B": "B", "C": "C"}


def bounds():
    t0 = min(C.load_raw(os.path.basename(p)[:-7])[0, 0] for p in glob.glob(f"{C.DATA}/{LISTDIR}/*.csv.gz"))
    t1 = max(C.load_raw(os.path.basename(p)[:-7])[-1, 0] for p in glob.glob(f"{C.DATA}/{LISTDIR}/*.csv.gz"))
    return float(t0), float(t1), float(t0 + 0.6 * (t1 - t0)), float(t0 + 0.8 * (t1 - t0))


T0, T1, CUT1, CUT2 = bounds()
SYMS = sorted(os.path.basename(p)[:-7] for p in glob.glob(f"{C.DATA}/{LISTDIR}/*.csv.gz") if os.path.basename(p)[:-7] not in EXCLUDE)


def window_of(t):
    return "dev" if t < CUT1 - MARGIN * STEP else ("gap" if t < CUT1 else ("val" if t < CUT2 - MARGIN * STEP else ("gap2" if t < CUT2 else "final")))


def process(S, ods, tmin=None, only=None, ctrl=None, rng=None, lo_hi_window=None):
    """sequential per (model,variant): one open position at a time per coin; returns signal rows, trade rows, control rows"""
    sigs, trades, ctrls = [], [], []
    by = {}
    for od in ods:
        if only is not None and (od["model"], od["variant"]) not in only: continue
        by.setdefault((od["model"], od["variant"]), []).append(od)
    for key, lst in by.items():
        lst.sort(key=lambda o: o["t_dec"]); busy = -1
        for od in lst:
            t = S.T[od["t_dec"]]
            if tmin is not None and t < tmin: continue
            if t < busy: sigs.append(dict(sym=S.name, model=od["model"], variant=od["variant"], t_dec=int(t), status="overlap")); continue
            sig, tr = C.evaluate(S, od); sigs.append(sig)
            if tr:
                busy = max(r["t_exit"] for r in tr.values()); trades.extend(tr.values())
                if ctrl is not None and key in ctrl:
                    for x, r in tr.items():
                        if x != ctrl[key]: continue
                        mo = pd.Timestamp(r["t_entry"], unit="s"); m0 = mo.replace(day=1, hour=0, minute=0).timestamp(); m1 = (mo.replace(day=1, hour=0, minute=0) + pd.offsets.MonthBegin(1)).timestamp()
                        lo = np.searchsorted(S.T, max(m0, lo_hi_window[0])); hi = np.searchsorted(S.T, min(m1, lo_hi_window[1])) - 2
                        if hi - lo < 20: continue
                        rr = C.control_trades(S, r, rng, 20, lo, hi)
                        if rr: ctrls.append(dict(sym=S.name, model=key[0], variant=key[1], exit=x, t_entry=r["t_entry"], R_ctrl=float(np.mean(rr)), R_signal=r["R"]))
            else:
                busy = max(busy, t) if sig["status"] == "filled" else busy
    return sigs, trades, ctrls


def work_dev(args):
    name, a = args
    if (a[:, 0] < CUT2).sum() < MINB: return [], []
    S = C.Series(name, a, n_max_time=CUT2)
    ods = [od for m in MODS for od in m.orders(S)]
    sigs, trades, _ = process(S, ods)
    keep = lambda t: window_of(t) in ("dev", "val")
    sigs = [dict(s, window=window_of(s["t_dec"])) for s in sigs if keep(s["t_dec"])]
    trades = [dict(r, window=window_of(r["t_dec"])) for r in trades if keep(r["t_dec"])]
    return sigs, trades


def work_final(args):
    name, a, frozen = args
    only = {(m, v) for m, v in frozen["variants"]}
    ctrl = {(m, v): x for m, v, x in frozen["triples"]}
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    s1, t1, c1 = [], [], []
    # pass 1: truncated data, dev/val windows (control for those windows)
    if (a[:, 0] < CUT2).sum() >= MINB:
        S = C.Series(name, a, n_max_time=CUT2)
        ods = [od for m in MODS for od in m.orders(S)]
        s1, t1, c1 = process(S, ods, only=only, ctrl=ctrl, rng=rng, lo_hi_window=(0, CUT2 - MARGIN * STEP))
    if (a[:, 0] >= CUT2).sum() < 50: return ([dict(s, window=window_of(s["t_dec"])) for s in s1], [dict(r, window=window_of(r["t_dec"])) for r in t1], [dict(c, window=window_of(c["t_entry"])) for c in c1])
    # pass 2: full data, final window only
    S2 = C.Series(name, a)
    ods2 = [od for m in MODS for od in m.orders(S2)]
    s2, t2, c2 = process(S2, ods2, tmin=CUT2, only=only, ctrl=ctrl, rng=rng, lo_hi_window=(CUT2, 1e12))
    return ([dict(s, window=window_of(s["t_dec"])) for s in s1 if window_of(s["t_dec"]) in ("dev", "val")] + [dict(s, window="final") for s in s2],
            [dict(r, window=window_of(r["t_dec"])) for r in t1 if window_of(r["t_dec"]) in ("dev", "val")] + [dict(r, window="final") for r in t2],
            [dict(c, window=window_of(c["t_entry"])) for c in c1 if window_of(c["t_entry"]) in ("dev", "val")] + [dict(c, window="final") for c in c2])


def load_series():
    out = []
    for s in SYMS: out.extend(C.segments(s))
    return out


def stage_dev():
    t = time.time(); ser = load_series()
    with Pool(4) as p: res = p.map(work_dev, ser, chunksize=2)
    sig = pd.DataFrame([r for a, _ in res for r in a]); tr = pd.DataFrame([r for _, b in res for r in b])
    os.makedirs(RES, exist_ok=True); sig.to_csv(f"{RES}/signals_devval.csv", index=False); tr.to_csv(f"{RES}/trades_devval.csv", index=False)
    print(f"dev stage: {len(ser)} series, signals {len(sig)}, trades {len(tr)}, {time.time()-t:.0f}s")


def stage_select():
    tr = pd.read_csv(f"{RES}/trades_devval.csv.gz" if os.path.exists(f"{RES}/trades_devval.csv.gz") else f"{RES}/trades_devval.csv"); val = tr[tr.window == "val"]
    rows, frozen = [], {"models": {}, "variants": [], "triples": []}
    for m, vs in SELECTABLE.items():
        best = None
        for v in vs:
            for x in C.EXITS:
                d = val[(val.variant == v) & (val.exit == x)]
                rows.append(dict(model=m, variant=v, exit=x, n_val=len(d), exp_R_val=d.R.mean() if len(d) else np.nan))
                if len(d) >= 40 and (best is None or d.R.mean() > best[0]): best = (d.R.mean(), v, x, len(d))
        basis = "validation"
        if best is None:                      # amendment A1 (see CHANGELOG): rare-event families -> pooled dev+val with n>=40
            pool = tr[tr.window.isin(["dev", "val"])]
            for v in vs:
                for x in C.EXITS:
                    d = pool[(pool.variant == v) & (pool.exit == x)]
                    if len(d) >= 40 and (best is None or d.R.mean() > best[0]): best = (d.R.mean(), v, x, len(d))
            basis = "pooled dev+val (n_val<40 everywhere)"
        if best: frozen["models"][m] = dict(variant=best[1], exit=best[2], sel_exp_R=best[0], n_sel=best[3], basis=basis); frozen["variants"].append((m, best[1])); frozen["triples"].append((m, best[1], best[2]))
        else: frozen["models"][m] = None
    for m, v in BASELINES.items(): frozen["models"][m] = dict(variant=v, exit="X1", baseline=True); frozen["variants"].append((m, v)); frozen["triples"].append((m, v, "X1"))
    src = "".join(open(f, "rb").read().decode() for f in sorted(glob.glob("common.py") + glob.glob("model_*.py") + ["run_all.py", "stats.py"]))
    frozen.update(cfg=C.CFG, cuts=dict(t0=T0, t1=T1, cut1=CUT1, cut2=CUT2, margin_bars=MARGIN), rules_sha256=hashlib.sha256((src + json.dumps(C.CFG, sort_keys=True, default=str)).encode()).hexdigest(), frozen_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    json.dump(frozen, open(FROZEN, "w"), indent=1, default=str)
    pd.DataFrame(rows).to_csv(f"{RES}/selection_table.csv", index=False)
    print(json.dumps(frozen["models"], indent=1, default=str)); print("sha", frozen["rules_sha256"][:16])


def stage_final():
    if os.path.exists(f"{RES}/FINAL_OPENED"): sys.exit("final block already opened once — refusing to run again")
    frozen = json.load(open(FROZEN))
    open(f"{RES}/FINAL_OPENED", "w").write(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()) + " sha=" + frozen["rules_sha256"])
    t = time.time(); ser = load_series()
    with Pool(4) as p: res = p.map(work_final, [(n, a, frozen) for n, a in ser], chunksize=2)
    pd.DataFrame([r for a, _, _ in res for r in a]).to_csv(f"{RES}/signals_frozen_all.csv", index=False)
    pd.DataFrame([r for _, b, _ in res for r in b]).to_csv(f"{RES}/trades_frozen_all.csv", index=False)
    pd.DataFrame([r for _, _, c in res for r in c]).to_csv(f"{RES}/controls.csv", index=False)
    print(f"final stage done {time.time()-t:.0f}s")


if __name__ == "__main__":
    {"dev": stage_dev, "select": stage_select, "final": stage_final}[sys.argv[1]]()
