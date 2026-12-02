"""Crypto Hunter research runner (models A and B on 1H, 15m entry confirmation). Stages (same discipline as research round 2):
  dev    : data PHYSICALLY truncated at the start of the final block; every variant of A and B -> results/trades_devval.csv (+signals).
  select : ONE (variant, exit) per model, chosen on the VALIDATION block only (n>=40; fallback pooled dev+val) -> config_frozen.json (+ rules hash).
  final  : refuses to run twice; frozen configs + their neighbours on the final block, plus the matched random control.
Usage: python3 run_hunter.py dev|select|final"""
import glob, hashlib, json, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np
import pandas as pd
import hcommon as C
import model_a, model_b

MODS = (model_a, model_b)
RES = "results"; MARGIN = 120; STEP = 3600; MINB = 300; FROZEN = "config_frozen.json"
ENT = ("T0", "T2", "T15")
SELECTABLE = {"A": [f"A48_{c}_{e}" for c in model_a.COMBOS for e in ENT], "B": [f"B_{c}_{e}" for c in model_b.COMBOS for e in ENT]}
BTC = None


def bounds():
    a = [C.load_raw(os.path.basename(p)[:-7], "1h") for p in glob.glob(f"{C.DATA}/1h/*.csv.gz")]
    t0, t1 = min(x[0, 0] for x in a), max(x[-1, 0] for x in a)
    return float(t0), float(t1), float(t0 + 0.6 * (t1 - t0)), float(t0 + 0.8 * (t1 - t0))


T0, T1, CUT1, CUT2 = bounds()
SYMS = sorted(os.path.basename(p)[:-7] for p in glob.glob(f"{C.DATA}/1h/*.csv.gz"))
window_of = lambda t: "dev" if t < CUT1 - MARGIN * STEP else ("gap" if t < CUT1 else ("val" if t < CUT2 - MARGIN * STEP else ("gap2" if t < CUT2 else "final")))


def neighbours(v):
    """stability set of a selected variant: A -> the other base lengths (24/72) with the same combo+entry; B -> the other two entry styles with the same combo"""
    if v.startswith("A"):
        _, c, e = v.split("_"); return [f"A{L}_{c}_{e}" for L in (24, 72)]
    _, c, e = v.split("_"); return [f"B_{c}_{x}" for x in ENT if x != e]


def process(S1, S15_, ods, tmin=None, only=None, ctrl=None, rng=None, win=None):
    sigs, trades, ctrls = [], [], []
    by = {}
    for od in ods:
        if only is not None and od["variant"] not in only: continue
        by.setdefault((od["model"], od["variant"]), []).append(od)
    for key, lst in by.items():
        lst.sort(key=lambda o: o["t_dec"]); busy = -1
        for od in lst:
            t = S1.T[od["t_dec"]]
            if tmin is not None and t < tmin: continue
            if t < busy: sigs.append(dict(sym=S1.name, model=od["model"], variant=od["variant"], t_dec=int(t), status="overlap")); continue
            sig, tr = C.evaluate2(S1, S15_, od); sigs.append(sig)
            if tr:
                busy = max(r["t_exit"] for r in tr.values()); trades.extend(tr.values())
                if ctrl is not None and od["variant"] in ctrl and ctrl[od["variant"]] in tr:
                    r = tr[ctrl[od["variant"]]]; Sx = S15_ if od["kind"] == "confirm15" else S1
                    if Sx is S15_ and r["exit"] == "TR": continue
                    mo = pd.Timestamp(r["t_entry"], unit="s"); m0 = mo.replace(day=1, hour=0, minute=0).timestamp(); m1 = (mo.replace(day=1, hour=0, minute=0) + pd.offsets.MonthBegin(1)).timestamp()
                    lo = int(np.searchsorted(Sx.T, max(m0, win[0]))); hi = int(np.searchsorted(Sx.T, min(m1, win[1]))) - 2
                    if hi - lo < 20: continue
                    rr = C.control2(Sx, r, rng, 20, lo, hi)
                    if rr: ctrls.append(dict(sym=S1.name, model=od["model"], variant=od["variant"], exit=r["exit"], t_entry=r["t_entry"], R_ctrl=float(np.mean(rr)), R_signal=r["R"]))
    return sigs, trades, ctrls


def build(name, a, tmax=None):
    S1 = C.HSeries(name, a, BTC, n_max_time=tmax)
    S15_ = C.seg15(name.split("#")[0], S1.T[0], (S1.T[-1] + 3600))
    if S15_ is not None and tmax is not None:
        k = int(np.searchsorted(S15_.T, tmax)); S15_ = C.S15(np.column_stack([S15_.T, S15_.O, S15_.H, S15_.L, S15_.C, S15_.V])[:k]) if k > 200 else None
    return S1, S15_


def init():
    global BTC; BTC = C.load_btc()


def work_dev(args):
    name, a = args
    if (a[:, 0] < CUT2).sum() < MINB: return [], []
    S1, S15_ = build(name, a, CUT2)
    ods = [od for m in MODS for od in m.orders(S1)]
    sigs, trades, _ = process(S1, S15_, ods)
    keep = lambda t: window_of(t) in ("dev", "val")
    return [dict(s, window=window_of(s["t_dec"])) for s in sigs if keep(s["t_dec"])], [dict(r, window=window_of(r["t_dec"])) for r in trades if keep(r["t_dec"])]


def work_final(args):
    name, a, fz = args
    only = set(fz["variants"]); ctrl = dict(fz["ctrl"]); rng = np.random.default_rng(zlib.crc32(name.encode()))
    s1_, t1_, c1_ = [], [], []
    if (a[:, 0] < CUT2).sum() >= MINB:
        S1, S15_ = build(name, a, CUT2); ods = [od for m in MODS for od in m.orders(S1)]
        s1_, t1_, c1_ = process(S1, S15_, ods, only=only, ctrl=ctrl, rng=rng, win=(0, CUT2 - MARGIN * STEP))
    s2_, t2_, c2_ = [], [], []
    if (a[:, 0] >= CUT2).sum() >= 30:
        S1, S15_ = build(name, a); ods = [od for m in MODS for od in m.orders(S1)]
        s2_, t2_, c2_ = process(S1, S15_, ods, tmin=CUT2, only=only, ctrl=ctrl, rng=rng, win=(CUT2, 1e12))
    f = lambda L, w: [dict(x, window=window_of(x["t_dec"] if "t_dec" in x else x["t_entry"])) for x in L if window_of(x["t_dec"] if "t_dec" in x else x["t_entry"]) in w]
    return (f(s1_, ("dev", "val")) + [dict(x, window="final") for x in s2_], f(t1_, ("dev", "val")) + [dict(x, window="final") for x in t2_],
            [dict(c, window=window_of(c["t_entry"])) for c in c1_ if window_of(c["t_entry"]) in ("dev", "val")] + [dict(c, window="final") for c in c2_])


def series():
    out = []
    for s in SYMS: out.extend(C.segments(s))
    return out


def stage_dev():
    t = time.time(); ser = series(); os.makedirs(RES, exist_ok=True)
    with Pool(4, initializer=init) as p: res = p.map(work_dev, ser, chunksize=2)
    sig = pd.DataFrame([r for a, _ in res for r in a]); tr = pd.DataFrame([r for _, b in res for r in b])
    sig.to_csv(f"{RES}/signals_devval.csv.gz", index=False); tr.to_csv(f"{RES}/trades_devval.csv.gz", index=False)
    print(f"dev: {len(ser)} series · signals {len(sig)} · trades {len(tr)} · {time.time()-t:.0f}s")


def stage_select():
    tr = pd.read_csv(f"{RES}/trades_devval.csv.gz"); val = tr[tr.window == "val"]; pool = tr[tr.window.isin(["dev", "val"])]
    rows, fz = [], {"models": {}, "variants": [], "ctrl": []}
    for m, vs in SELECTABLE.items():
        best, basis = None, "validation"
        for src, bs in ((val, "validation"), (pool, "pooled dev+val (n_val<40 everywhere)")):
            for v in vs:
                for x in C.EXITS2:
                    d = src[(src.variant == v) & (src.exit == x)]
                    if src is val: rows.append(dict(model=m, variant=v, exit=x, n_val=len(d), exp_R_val=d.R.mean() if len(d) else np.nan))
                    if len(d) >= 40 and (best is None or d.R.mean() > best[0]): best = (d.R.mean(), v, x, len(d)); basis = bs
            if best: break
        n_comb = len(vs) * len(C.EXITS2)
        if best:
            fz["models"][m] = dict(variant=best[1], exit=best[2], sel_exp_R=best[0], n_sel=best[3], basis=basis, neighbours=neighbours(best[1]), n_combinations_considered=n_comb)
            fz["variants"] += [best[1]] + neighbours(best[1]); fz["ctrl"].append((best[1], best[2])); fz["ctrl"] += [(nb, best[2]) for nb in neighbours(best[1])]
        else: fz["models"][m] = None
    src = "".join(open(f).read() for f in sorted(glob.glob("hcommon.py") + glob.glob("model_*.py") + ["run_hunter.py"]))
    fz.update(cfg=C.CFG, cuts=dict(t0=T0, t1=T1, cut1=CUT1, cut2=CUT2, margin_bars=MARGIN), rules_sha256=hashlib.sha256((src + json.dumps(C.CFG, sort_keys=True, default=str)).encode()).hexdigest(), frozen_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    json.dump(fz, open(FROZEN, "w"), indent=1, default=str); pd.DataFrame(rows).to_csv(f"{RES}/selection_table.csv", index=False)
    print(json.dumps(fz["models"], indent=1, default=str)); print("sha", fz["rules_sha256"][:16])


def stage_final():
    if os.path.exists(f"{RES}/FINAL_OPENED"): sys.exit("final block already opened once — refusing")
    fz = json.load(open(FROZEN)); open(f"{RES}/FINAL_OPENED", "w").write(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()) + " sha=" + fz["rules_sha256"])
    fz["variants"] = list(dict.fromkeys(fz["variants"])); fz["ctrl"] = [tuple(x) for x in fz["ctrl"]]
    t = time.time(); ser = series()
    with Pool(4, initializer=init) as p: res = p.map(work_final, [(n, a, fz) for n, a in ser], chunksize=2)
    pd.DataFrame([r for a, _, _ in res for r in a]).to_csv(f"{RES}/signals_frozen_all.csv.gz", index=False)
    pd.DataFrame([r for _, b, _ in res for r in b]).to_csv(f"{RES}/trades_frozen_all.csv.gz", index=False)
    pd.DataFrame([r for _, _, c in res for r in c]).to_csv(f"{RES}/controls.csv", index=False)
    print(f"final done {time.time()-t:.0f}s")


if __name__ == "__main__":
    {"dev": stage_dev, "select": stage_select, "final": stage_final}[sys.argv[1]]()
