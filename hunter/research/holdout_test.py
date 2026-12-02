"""Runs ON THE GITHUB RUNNER (needs MEXC access). Executes hunter/research/HOLDOUT_PREREG.md exactly: B_Q filter on contracts that were never used. One run, no tuning."""
import csv, gzip, json, os, sys, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, "hunter/research")
import hcommon as C, model_b

NOW = int(time.time()); DAYS = 1000; OUT = "data_old/holdout2"; os.makedirs(OUT, exist_ok=True)
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}


FAILS = [0]


def get(p, timeout=60):
    for r in range(7):                                                   # pass 2: more patient retries (pass 1 lost most contracts to throttling/timeouts)
        try: return json.load(urllib.request.urlopen(urllib.request.Request("https://contract.mexc.com" + p, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout))["data"]
        except Exception: time.sleep(min(20, 1.5 * 2 ** r))
    FAILS[0] += 1
    return None


def fetch(sym, days=DAYS, listed=None):
    out, a = {}, max(NOW - days * 86400, (listed or 0) - 86400)
    while a < NOW:
        e = min(a + 3600 * 1500, NOW); d = get(f"/api/v1/contract/kline/{sym}?interval=Min60&start={a}&end={e}")
        if d and d.get("time"):
            for i, t in enumerate(d["time"]): out[int(t)] = [int(t), d["open"][i], d["high"][i], d["low"][i], d["close"][i], d["vol"][i]]
        a = e
    return np.array([out[k] for k in sorted(out)], float) if out else np.zeros((0, 6))


used = set(json.load(open("hunter/research/symbols150.json"))) | set(json.load(open("hunter/research/holdout_done.json")))   # pass 2 = the pre-registered universe minus the contracts pass 1 already completed
det = {x["symbol"]: x for x in get("/api/v1/contract/detail")}; tk = {x["symbol"]: x for x in get("/api/v1/contract/ticker")}
cand = [s for s, d in det.items() if s.endswith("_USDT") and d.get("state") == 0 and d.get("apiAllowed") is True and s not in used and not s[:-5].endswith("STOCK") and s[:-5] not in ETF and s[:-5] not in STABLE
        and float((tk.get(s) or {}).get("amount24") or 0) >= 20000]
print(f"contracts USDT active apiAllowed not-in-150: {sum(1 for s,d in det.items() if s.endswith('_USDT') and d.get('state')==0 and d.get('apiAllowed') is True and s not in used)} · after exclusions/liquidity: {len(cand)}")
btc_a = fetch("BTC_USDT"); btc = (btc_a[:, 0], btc_a[:, 4])


def segs(a, name):
    if len(a) < 500: return []
    dt = np.diff(a[:, 0]); cut = np.where(dt > 4 * 3600)[0]; s = 0; out = []
    for c in list(cut) + [len(a) - 1]:
        p = a[s:c + 1]; s = c + 1
        if len(p) >= 500: out.append((name if len(cut) == 0 else f"{name}#{len(out)+1}", p))
    return out


def work(sym):
    a = fetch(sym, listed=det[sym].get("createTime", 0) / 1000); rows, ctl, nbars = [], [], len(a); rng = np.random.default_rng(zlib.crc32(sym.encode()))
    taker = (det[sym].get("takerFeeRate") or 0.0002) * 100
    for name, p in segs(a, sym):
        S = C.HSeries(name, p, btc)
        ods = [od for od in model_b.orders(S) if od["variant"] == "B_none_T0"]
        for tag, sel in (("B_none_T0", lambda od: True), ("B_Q_T0", lambda od: od["feat"]["clv"] >= 0.8 and od["feat"]["depth"] >= 2.0 and od["feat"]["speed"] >= 2)):
            busy = -1
            for od in sorted([o for o in ods if sel(o)], key=lambda o: o["t_dec"]):
                t = S.T[od["t_dec"]]
                if t < busy: continue
                sig, tr = C.evaluate2(S, None, od)
                if not tr: continue
                busy = max(r["t_exit"] for r in tr.values())
                for x, r in tr.items():
                    rows.append(dict(variant=tag, exit=x, sym=name, coin=sym, t_entry=r["t_entry"], t_exit=r["t_exit"], gross=r["gross"], risk_pct=r["risk_pct"], hours=r["hours"], R_cfg=r["R"], taker=taker, r1=r["r1"], r2=r["r2"], r3=r["r3"]))
                    if x == "ATR2":
                        mo = np.datetime64(int(r["t_entry"]), "s").astype("datetime64[M]"); m0 = mo.astype("datetime64[s]").astype(int); m1 = (mo + 1).astype("datetime64[s]").astype(int)
                        lo, hi = int(np.searchsorted(S.T, m0)), int(np.searchsorted(S.T, m1)) - 2
                        if hi - lo > 20:
                            rr = C.control2(S, r, rng, 20, lo, hi)
                            if rr: ctl.append(dict(variant=tag, exit=x, coin=sym, t_entry=r["t_entry"], gross_ctrl=None, R_ctrl_cfg=float(np.mean(rr)), R_sig_cfg=r["R"], taker=taker, risk_pct=r["risk_pct"]))
    return rows, ctl, nbars


t0 = time.time()
with ThreadPoolExecutor(3) as ex: res = list(ex.map(work, cand))
rows = [r for a, _, _ in res for r in a]; ctl = [c for _, b, _ in res for c in b]
print(f"fetched+tested in {time.time()-t0:.0f}s · trades rows {len(rows)} · controls {len(ctl)} · coins with data {sum(1 for _,_,n in res if n>=500)} · total bars {sum(n for _,_,n in res)}")
with gzip.open(f"{OUT}/holdout_trades.csv.gz", "wt", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
with open(f"{OUT}/holdout_controls.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(ctl[0].keys())); w.writeheader(); w.writerows(ctl)
json.dump({"candidates": cand, "n": len(cand)}, open(f"{OUT}/universe.json", "w"))
print("failed requests after retries:", FAILS[0]); print("saved")
