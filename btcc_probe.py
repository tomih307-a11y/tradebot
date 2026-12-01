"""Probe BTCC public pages / market-data endpoints from the GitHub runner (the dev sandbox has no access)."""
import re, urllib.request, json
def get(u, n=1500):
    try:
        r = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=25)
        b = r.read().decode("utf-8", "replace")
        return r.status, len(b), b
    except Exception as e:
        return type(e).__name__, str(e)[:150], ""
pages = ["https://btcc-api.netlify.app/en/", "https://btcc-api.netlify.app/", "https://www.btcc.com/en-US/hashtag/trading%20api"]
for u in pages:
    s, n, b = get(u)
    print("\n==", u, s, n)
    if b:
        txt = re.sub(r"<script.*?</script>|<style.*?</style>", " ", b, flags=re.S)
        txt = re.sub(r"<[^>]+>", " ", txt); txt = re.sub(r"\s+", " ", txt)
        print(txt[:3500])
        print("LINKS:", sorted(set(re.findall(r'href="([^"]+)"', b)))[:40])
        print("API-ish:", sorted(set(re.findall(r'https?://[A-Za-z0-9./_-]*(?:api|ws|btcc)[A-Za-z0-9./_?=&-]*', b)))[:40])
cands = ["https://api.btcc.com/", "https://spotapi2.btcccdn.com/btcc_api_trade/market/tickers", "https://api2.btcc.com/", "https://www.btcc.com/api/", "https://futures.btcc.com/",
         "https://api.btcc.com/api/v1/market/tickers", "https://api.btcc.com/futures/v1/market/tickers", "https://openapi.btcc.com/"]
print("\n== candidate endpoints")
for u in cands:
    s, n, b = get(u); print(u, s, n, b[:200].replace("\n", " "))
