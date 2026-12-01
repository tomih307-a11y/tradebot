import time, urllib.request, json
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36", "Accept": "*/*"}
def get(url, t=30):
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=t)
        return r.status, r.read()[:3000].decode("utf-8", "replace")
    except Exception as e:
        return getattr(e, "code", type(e).__name__), str(e)[:100]
tests = {
 "stooq_daily": "https://stooq.com/q/d/l/?s=%5Espx&i=d",
 "stooq_60m": "https://stooq.com/q/d/l/?s=%5Espx&i=60",
 "stooq_15m": "https://stooq.com/q/d/l/?s=%5Espx&i=15",
 "stooq_vix": "https://stooq.com/q/d/l/?s=%5Evix&i=d",
 "fred_sp500": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500",
 "fred_vix": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS",
 "yahoo_q2": "https://query2.finance.yahoo.com/v8/finance/chart/%5EGSPC?range=1mo&interval=1d",
 "yahoo_csv": "https://query1.finance.yahoo.com/v7/finance/download/%5EGSPC?period1=1760000000&period2=1795000000&interval=1d&events=history",
 "cboe_vix": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
 "spglobal": "https://www.slickcharts.com/sp500",
}
for k, u in tests.items():
    s, b = get(u)
    print(f"== {k}: {s}")
    print("   " + str(b)[:260].replace("\n", " | "))
time.sleep(25)
s, b = get("https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC?range=1mo&interval=1d")
print("== yahoo retry after wait:", s, str(b)[:120].replace("\n", " "))
