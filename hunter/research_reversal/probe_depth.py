"""Depth/field probe for the reversal study (runs on the GitHub runner)."""
import json, time, urllib.request
now = int(time.time())
def get(p):
    try: return json.load(urllib.request.urlopen(urllib.request.Request("https://contract.mexc.com" + p, headers={"User-Agent": "Mozilla/5.0"}), timeout=60))["data"]
    except Exception as e: return None
det = get("/api/v1/contract/detail"); L = {x["symbol"]: x for x in det}
print("contracts", len(L), "USDT", sum(1 for s in L if s.endswith("_USDT")), "MEME_USDT present:", "MEME_USDT" in L)
x = L["BTC_USDT"]; print("detail keys with margin/fee/leverage:", {k: x[k] for k in x if any(w in k.lower() for w in ("margin", "fee", "leverage", "risk", "maint"))})
print("sample riskLimit fields:", {k: x.get(k) for k in ("riskBaseVol", "riskIncrVol", "riskIncrMmr", "riskIncrImr", "maintenanceMarginRate", "initialMarginRate", "limitMaxVol", "volUnit", "priceUnit")})
for sym in ("BTC_USDT", "ETH_USDT", "SOL_USDT", "DOGE_USDT"):
    for itv, step in (("Min5", 300), ("Min15", 900), ("Hour4", 14400)):
        out = {}
        for d in (30, 60, 90, 120, 180, 240, 300, 365, 540, 730):
            a = now - d * 86400; r = get(f"/api/v1/contract/kline/{sym}?interval={itv}&start={a}&end={a + step * 1500}")
            out[d] = len(r["time"]) if r and r.get("time") else 0
        print(sym, itv, "bars returned when asking from N days ago:", out)
r = get("/api/v1/contract/funding_rate/history?symbol=BTC_USDT&page_num=1&page_size=100"); print("funding page sample keys", list(r.keys()), r["totalCount"], r["totalPage"])
tk = get("/api/v1/contract/ticker"); T = {t["symbol"]: t for t in tk}
us = [s for s, d in L.items() if s.endswith("_USDT") and d.get("state") == 0 and d.get("apiAllowed") is True]
for th in (10000, 50000, 100000, 300000, 1000000): print("active apiAllowed with amount24 >=", th, ":", sum(1 for s in us if float((T.get(s) or {}).get("amount24") or 0) >= th))
