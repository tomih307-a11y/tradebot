"""Coverage diagnostic for the holdout test: of the candidate contracts, how many were listed long enough (>=500 hourly bars) and which ones produced trades?"""
import json, time, urllib.request
now = int(time.time())
det = {x["symbol"]: x for x in json.load(urllib.request.urlopen(urllib.request.Request("https://contract.mexc.com/api/v1/contract/detail", headers={"User-Agent": "Mozilla/5.0"}), timeout=60))["data"]}
cand = json.load(open("hunter/research/holdout_universe.json"))["candidates"]
age = [(now - det[s]["createTime"] / 1000) / 86400 for s in cand if s in det]
print("candidates", len(cand), "| age>=21d (could have >=500 bars):", sum(1 for a in age if a >= 21), "| age>=60d:", sum(1 for a in age if a >= 60), "| age>=180d:", sum(1 for a in age if a >= 180), "| age>=365d:", sum(1 for a in age if a >= 365))
import collections
print("listing year distribution:", dict(sorted(collections.Counter(time.strftime("%Y", time.gmtime(det[s]["createTime"] / 1000)) for s in cand if s in det).items())))
