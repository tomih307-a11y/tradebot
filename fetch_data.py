"""Export the OHLCV used by the SMC tests: 150 liquid MEXC USDT-perp coins, 15m (300 days) + 1H (540 days), plus BTC daily (regime). CSV.GZ files: time(unix s, UTC bar open),open,high,low,close,vol."""
import csv, gzip, json, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import scanner as S

now = int(time.time())
ETF = {"SOXL", "SOXS", "MUU", "MVLL", "DRAM", "SKHY", "QQQ", "SPY", "NVIDIA", "US30", "TESLA", "BITO", "SPCX"}
STABLE = {"USDC", "DAI", "TUSD", "BUSD", "USDP", "FDUSD", "USDD", "GUSD", "PYUSD", "EURC", "USDE", "USD1", "FRAX"}
OUT = "data_export"


def fetch(sym, itv, step, days):
    a, b = now - days * 86400, now
    out = {k: [] for k in ("time", "open", "high", "low", "close", "vol")}
    while a < b:
        e = min(a + step * 1500, b); d = None
        for r in range(3):
            try:
                d = S.get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}?interval={itv}&start={a}&end={e}")["data"]; break
            except Exception:
                time.sleep(1 + r)
        if d and d.get("time"):
            for k in out: out[k] += d[k]
        a = e
    seen, rows = set(), []
    for i, t in enumerate(out["time"]):
        if t not in seen:
            seen.add(t); rows.append([int(t)] + [out[k][i] for k in ("open", "high", "low", "close", "vol")])
    rows.sort()
    return rows


def save(folder, sym, rows):
    os.makedirs(f"{OUT}/{folder}", exist_ok=True)
    with gzip.open(f"{OUT}/{folder}/{sym}.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(["time", "open", "high", "low", "close", "vol"]); w.writerows(rows)


detail = {x["symbol"]: x for x in S.get("https://contract.mexc.com/api/v1/contract/detail")["data"]}
syms = [x["symbol"] for x in S.get("https://contract.mexc.com/api/v1/contract/ticker")["data"] if x["symbol"].endswith("_USDT") and x["symbol"] in detail
        and S.is_crypto(detail[x["symbol"]]) and float(x.get("amount24") or 0) >= 300_000 and not x["symbol"][:-5].endswith("STOCK")
        and x["symbol"][:-5] not in ETF and x["symbol"][:-5] not in STABLE][:150]


def work(sym):
    r15 = fetch(sym, "Min15", 900, 300); r1h = fetch(sym, "Min60", 3600, 540)
    save("15m", sym, r15); save("1h", sym, r1h)
    return sym, len(r15), len(r1h), r15[0][0] if r15 else None, r15[-1][0] if r15 else None


with ThreadPoolExecutor(6) as ex:
    info = list(ex.map(work, syms))
save("1d", "BTC_USDT", fetch("BTC_USDT", "Day1", 86400, 520))
json.dump({"symbols": syms, "exported_utc": now}, open(f"{OUT}/symbols.json", "w"))
print(f"coins {len(syms)}")
for s_, a, b, t0, t1 in info[:200]:
    print(s_, a, b, t0, t1)
os.system(f"du -sh {OUT}/15m {OUT}/1h; ls {OUT}/15m | wc -l")
