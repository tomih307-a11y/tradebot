"""Fetch OLDER 1H history (before the 540-day window already used in rounds 1-2) for the same 150 contracts + BTC daily, so the frozen rules can be tested on genuinely unseen data. Runs on the GitHub runner."""
import csv, gzip, json, os, time
from concurrent.futures import ThreadPoolExecutor
import urllib.request
now = int(time.time()); END = 1749600000          # ~2025-06-11 (3 days of overlap with the existing 1H files)
OUT = "data_old"


def get(url):
    for r in range(4):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60))["data"]
        except Exception:
            time.sleep(1 + r)
    return None


def fetch(sym, itv, step, start, end):
    out, a = {}, start
    while a < end:
        e = min(a + step * 1500, end); d = get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}?interval={itv}&start={a}&end={e}")
        if d and d.get("time"):
            for i, t in enumerate(d["time"]):
                out[int(t)] = [int(t), d["open"][i], d["high"][i], d["low"][i], d["close"][i], d["vol"][i]]
        a = e
    return [out[k] for k in sorted(out)]


def save(folder, sym, rows):
    os.makedirs(f"{OUT}/{folder}", exist_ok=True)
    with gzip.open(f"{OUT}/{folder}/{sym}.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(["time", "open", "high", "low", "close", "vol"]); w.writerows(rows)


syms = json.load(open("hunter/research/symbols150.json"))


def work(sym):
    rows = fetch(sym, "Min60", 3600, now - 1700 * 86400, END)
    if rows: save("1h", sym, rows)
    return sym, len(rows), rows[0][0] if rows else None, rows[-1][0] if rows else None


with ThreadPoolExecutor(6) as ex: info = list(ex.map(work, syms))
save("1d", "BTC_USDT", fetch("BTC_USDT", "Day1", 86400, now - 1700 * 86400, now))
print("coins with older data:", sum(1 for i in info if i[1] > 300))
for i in info: print(*i)
os.system(f"du -sh {OUT}/1h; ls {OUT}/1h | wc -l")
