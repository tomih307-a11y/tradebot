import time, urllib.request, json
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36", "Accept": "*/*"}
def get(url, t=30):
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=t)
        return r.status, r.read().decode("utf-8", "replace")
    except Exception as e:
        return getattr(e, "code", type(e).__name__), str(e)[:100]
tests = {
 "cboe_spx_history": "https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv",
 "cboe_spx_quote": "https://cdn.cboe.com/api/global/delayed_quotes/quotes/_SPX.json",
 "cboe_spx_chart_intraday": "https://cdn.cboe.com/api/global/delayed_quotes/charts/intraday/_SPX.json",
 "cboe_spx_chart_hist": "https://cdn.cboe.com/api/global/delayed_quotes/charts/historical/_SPX.json",
 "cboe_vix_quote": "https://cdn.cboe.com/api/global/delayed_quotes/quotes/_VIX.json",
 "nasdaq_spx": "https://api.nasdaq.com/api/quote/SPX/info?assetclass=index",
 "nasdaq_spx_chart": "https://api.nasdaq.com/api/quote/SPX/chart?assetclass=index&fromdate=2026-10-01&todate=2026-12-01",
}
for k, u in tests.items():
    s, b = get(u)
    print(f"== {k}: {s} · {len(b) if isinstance(b,str) else 0} حرفاً")
    print("   " + str(b)[:420].replace("\n", " | "))
    if k == "cboe_spx_history" and s == 200:
        lines = b.strip().split("\n"); print("   آخر 4 أسطر:", " | ".join(lines[-4:]))
