import json, re, urllib.request
def get(u):
    try:
        return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=25).read().decode("utf-8", "replace")
    except Exception as e:
        return "ERR " + type(e).__name__ + " " + str(e)[:100]
b = get("https://btcc-api.netlify.app/en/")
txt = re.sub(r"<script.*?</script>|<style.*?</style>", " ", b, flags=re.S); txt = re.sub(r"<[^>]+>", " ", txt); txt = re.sub(r"&quot;", '"', txt); txt = re.sub(r"\s+", " ", txt)
for kw in ("wss://", "ws://", "GetActiveContractsResponse", "SIGNATURE", "kline", "Kline", "candle", "interval", "funding", "Funding", "Ticker", "Contract"):
    for m in list(re.finditer(re.escape(kw), txt))[:3]:
        print(f"\n[{kw}] ...{txt[max(0,m.start()-200):m.start()+700]}...")
print("\nALLWS:", set(re.findall(r"wss?://[^\s\"'<>]+", b)))
for u in ("https://github.com/zcong1993/btcc-api-docs", "https://raw.githubusercontent.com/zcong1993/btcc-api-docs/master/docs/en/README.md", "https://raw.githubusercontent.com/zcong1993/btcc-api-docs/master/examples/python3/main.py"):
    t = get(u); print("\n==", u, len(t), t[:300].replace("\n", " "))
