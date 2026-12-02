"""Contract specifications for the 150 research symbols straight from the PUBLIC MEXC API (state, API trading flag, tick/step sizes, fees, leverage, listing date, open interest snapshot)."""
import csv, json, os, time, urllib.request
def get(p):
    return json.load(urllib.request.urlopen(urllib.request.Request("https://contract.mexc.com" + p, headers={"User-Agent": "Mozilla/5.0"}), timeout=60))["data"]
syms = json.load(open("hunter/research/symbols150.json"))
det = {x["symbol"]: x for x in get("/api/v1/contract/detail")}; tk = {x["symbol"]: x for x in get("/api/v1/contract/ticker")}
os.makedirs("data_old", exist_ok=True)
rows = []
for s in syms:
    d, t = det.get(s), tk.get(s)
    rows.append([s, d is not None, d and d.get("state"), d and d.get("apiAllowed"), d and d.get("contractSize"), d and d.get("priceUnit"), d and d.get("volUnit"), d and d.get("minVol"), d and d.get("maxVol"), d and d.get("minLeverage"), d and d.get("maxLeverage"),
                 d and d.get("takerFeeRate"), d and d.get("makerFeeRate"), d and time.strftime("%Y-%m-%d", time.gmtime(d["createTime"] / 1000)), t and t.get("holdVol"), t and t.get("amount24"), t and t.get("fundingRate"), d and d.get("priceScale"), d and d.get("volScale")])
with open("data_old/specs150.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["symbol", "exists", "state", "apiAllowed", "contractSize", "priceUnit", "volUnit", "minVol", "maxVol", "minLeverage", "maxLeverage", "takerFeeRate", "makerFeeRate", "listed", "openInterest_hold", "amount24_usdt", "fundingRate", "priceScale", "volScale"]); w.writerows(rows)
print("exists:", sum(1 for r in rows if r[1]), "of", len(rows), "| state0:", sum(1 for r in rows if r[2] == 0), "| apiAllowed True:", sum(1 for r in rows if r[3] is True), "| missing:", [r[0] for r in rows if not r[1]])
print("taker fee dist:", {str(k): sum(1 for r in rows if r[11] == k) for k in sorted(set(r[11] for r in rows if r[1]), key=str)})
print("apiAllowed False:", [r[0] for r in rows if r[1] and r[3] is False])
print("listing years:", {y: sum(1 for r in rows if r[13] and r[13].startswith(y)) for y in sorted(set(r[13][:4] for r in rows if r[13]))})
