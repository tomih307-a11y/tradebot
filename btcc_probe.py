"""Find BTCC WS URL from the docs repo examples, list active contracts (public, no keys) and compare with our scanner universe (MEXC)."""
import json, re, urllib.request
def get(u):
    try:
        return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=25).read().decode("utf-8", "replace")
    except Exception as e:
        return "ERR " + type(e).__name__ + " " + str(e)[:100]
base = "https://raw.githubusercontent.com/zcong1993/btcc-api-docs/master/"
for p in ("examples/python3/", "examples/nodejs/", "examples/js/"):
    pass
tree = get("https://api.github.com/repos/zcong1993/btcc-api-docs/git/trees/master?recursive=1")
try:
    files = [x["path"] for x in json.loads(tree)["tree"]]
except Exception:
    files = []; print("tree:", tree[:200])
print("files:", [f for f in files if not f.startswith(".")][:60])
urls = set()
for f in files:
    if f.endswith((".py", ".js", ".md")):
        t = get(base + f)
        for u in re.findall(r"wss?://[A-Za-z0-9./_:?=&-]+", t): urls.add(u)
        if f.endswith("sign.md") or "Signature" in f or f == "docs/en/sign.md":
            print("\n--- ", f, "\n", t[:2500])
print("WS URLS:", sorted(urls))
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "websocket-client"], check=False)
import websocket
for u in sorted(urls):
    try:
        ws = websocket.create_connection(u, timeout=15)
        ws.send(json.dumps({"action": "GetActiveContracts"}))
        raw = ws.recv(); ws.close()
        print("\nOK", u, len(raw)); print(raw[:3000])
        d = json.loads(raw)
        cs = d.get("Contracts") or d.get("contracts") or d.get("data") or d
        open("btcc_contracts.json", "w").write(raw)
        break
    except Exception as e:
        print("FAIL", u, type(e).__name__, str(e)[:120])
