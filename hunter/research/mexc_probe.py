"""Probe of the PUBLIC MEXC futures API (no keys): what data really exists and how deep. Runs on the GitHub runner (the dev sandbox cannot reach MEXC)."""
import json, time, urllib.request
BASE = "https://contract.mexc.com"
def get(path, timeout=30):
    try:
        r = urllib.request.urlopen(urllib.request.Request(BASE + path, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout)
        return r.status, json.loads(r.read().decode()), dict(r.headers)
    except Exception as e:
        return type(e).__name__ + " " + str(e)[:120], None, {}
now = int(time.time())
print("== ping / server time"); s, d, h = get("/api/v1/contract/ping"); print(s, str(d)[:150], "server_ts vs local:", (d or {}).get("data"), now)
print("\n== contract detail")
s, d, _ = get("/api/v1/contract/detail"); L = d["data"] if d else []
usdt = [x for x in L if x["symbol"].endswith("_USDT")]
print("contracts total", len(L), "USDT-margined", len(usdt), "states:", {st: sum(1 for x in usdt if x.get("state") == st) for st in set(x.get("state") for x in usdt)})
print("fields:", sorted(L[0].keys()) if L else None)
for sym in ("BTC_USDT", "ETH_USDT", "EVAA_USDT"):
    x = next((y for y in L if y["symbol"] == sym), None)
    if x: print(sym, {k: x.get(k) for k in ("contractSize", "priceUnit", "volUnit", "minVol", "maxVol", "takerFeeRate", "makerFeeRate", "minLeverage", "maxLeverage", "state", "createTime", "openingTime", "apiAllowed", "isNew", "isHot", "indexOrigin") if k in x})
print("apiAllowed values:", {str(v): sum(1 for x in usdt if x.get("apiAllowed") == v) for v in set(x.get("apiAllowed") for x in usdt)})
print("takerFeeRate distribution:", {str(v): sum(1 for x in usdt if x.get("takerFeeRate") == v) for v in sorted(set(x.get("takerFeeRate") for x in usdt), key=str)[:8]})
print("createTime present:", sum(1 for x in usdt if x.get("createTime")), "of", len(usdt))
print("\n== ticker (OI / funding / volume now)")
s, d, _ = get("/api/v1/contract/ticker"); T = d["data"] if d else []
print("ticker fields:", sorted(T[0].keys()) if T else None); print("BTC:", next((t for t in T if t["symbol"] == "BTC_USDT"), None))
print("\n== kline depth (earliest bar returned when asking from 1000 days ago, 1500 bars per request)")
for itv, step in (("Min1", 60), ("Min5", 300), ("Min15", 900), ("Min60", 3600), ("Hour4", 14400), ("Day1", 86400)):
    s, d, _ = get(f"/api/v1/contract/kline/BTC_USDT?interval={itv}&start={now - 1000*86400}&end={now - 1000*86400 + step*1500}")
    t = (d or {}).get("data", {}).get("time", []) if d else []
    s2, d2, _ = get(f"/api/v1/contract/kline/BTC_USDT?interval={itv}&start={now - 400*86400}&end={now - 400*86400 + step*1500}")
    t2 = (d2 or {}).get("data", {}).get("time", []) if d2 else []
    s3, d3, _ = get(f"/api/v1/contract/kline/BTC_USDT?interval={itv}&start={now - 60*86400}&end={now - 60*86400 + step*1500}")
    t3 = (d3 or {}).get("data", {}).get("time", []) if d3 else []
    print(itv, "bars from -1000d:", len(t), "| from -400d:", len(t2), "first", time.strftime("%Y-%m-%d", time.gmtime(t2[0])) if t2 else None, "| from -60d:", len(t3), "| fields:", sorted((d3 or {}).get("data", {}).keys()) if d3 else None)
print("\n== funding rate history")
for sym in ("BTC_USDT", "EVAA_USDT"):
    s, d, _ = get(f"/api/v1/contract/funding_rate/history?symbol={sym}&page_num=1&page_size=100")
    dd = (d or {}).get("data", {}) if d else {}
    print(sym, s, "keys", list(dd.keys()) if isinstance(dd, dict) else type(dd), "totalCount", dd.get("totalCount") if isinstance(dd, dict) else None, "pages", dd.get("totalPage") if isinstance(dd, dict) else None, "sample", (dd.get("resultList") or [None])[0] if isinstance(dd, dict) else None)
    if isinstance(dd, dict) and dd.get("totalPage"):
        s, d, _ = get(f"/api/v1/contract/funding_rate/history?symbol={sym}&page_num={dd['totalPage']}&page_size=100"); rl = ((d or {}).get("data") or {}).get("resultList") or []
        print("   oldest page first/last settleTime:", rl[0].get("settleTime") if rl else None, rl[-1].get("settleTime") if rl else None)
print("\n== order book / trades / OI history (snapshots only?)")
s, d, _ = get("/api/v1/contract/depth/BTC_USDT?limit=5"); print("depth", s, str(d)[:300])
s, d, _ = get("/api/v1/contract/deals/BTC_USDT?limit=5"); print("deals", s, str(d)[:300])
for p in ("/api/v1/contract/open_interest/BTC_USDT", "/api/v1/contract/openInterest?symbol=BTC_USDT", "/api/v1/contract/ticker?symbol=BTC_USDT", "/api/v1/contract/index_price/BTC_USDT", "/api/v1/contract/fair_price/BTC_USDT", "/api/v1/contract/funding_rate/BTC_USDT", "/api/v1/contract/risk_reverse/BTC_USDT", "/api/v1/contract/risk_reverse/history?symbol=BTC_USDT&page_num=1&page_size=5"):
    s, d, _ = get(p); print(p, "->", s, str(d)[:200])
print("\n== rate-limit behaviour: 25 quick detail-less requests")
codes = []
t0 = time.time()
for _ in range(25):
    s, d, h = get("/api/v1/contract/ticker?symbol=BTC_USDT"); codes.append(str(s)[:12])
print("elapsed", round(time.time() - t0, 1), "s; statuses:", {c: codes.count(c) for c in set(codes)}, "rate headers:", {k: v for k, v in h.items() if "rate" in k.lower() or "limit" in k.lower()})
