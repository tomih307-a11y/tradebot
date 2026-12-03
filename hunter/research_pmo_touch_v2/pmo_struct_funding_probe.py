"""ONE read-only request to the MEXC funding-history endpoint for ONE contract (no retries, no further pages, no raw data stored or used). Prints/saves only a summary of the response boundaries."""
import json, time, urllib.request, sys
sys.argv = sys.argv[:1]; sys.path.insert(0, "."); import pmo_new as N
SYM = "BTC_USDT"; URL = f"https://contract.mexc.com/api/v1/contract/funding_rate/history?symbol={SYM}&page_num=1&page_size=100"; DATA_END = N.CUT2; t0 = time.time(); out = dict(contract=SYM, url_path=URL.split(".com")[1], read_at_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t0)), attempts=1)
try:
    resp = json.load(urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"}), timeout=60)); d = resp.get("data") or {}
    rows = d.get("resultList") or []; ts = [x["settleTime"] / 1000.0 for x in rows]
    out.update(ok=True, success_flag=resp.get("success"), rows=len(rows), totalPage=d.get("totalPage"), totalCount=d.get("totalCount"), pageSize=d.get("pageSize"), currentPage=d.get("currentPage"), resultSize=d.get("resultSize"),
               min_settleTime_utc=time.strftime("%Y-%m-%d %H:%M", time.gmtime(min(ts))) if ts else None, max_settleTime_utc=time.strftime("%Y-%m-%d %H:%M", time.gmtime(max(ts))) if ts else None,
               first_row_is_newest=bool(ts and ts[0] == max(ts)), first_row_is_oldest=bool(ts and ts[0] == min(ts)), rows_after_DATA_END=int(sum(t > DATA_END for t in ts)), DATA_END_utc=time.strftime("%Y-%m-%d %H:%M", time.gmtime(DATA_END)),
               page1_contains_data_newer_than_DATA_END=bool(ts and max(ts) > DATA_END), keys_in_row=sorted(rows[0].keys()) if rows else None)
except Exception as e: out.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
json.dump(out, open("struct_funding_probe_result.json", "w"), indent=1); print(json.dumps(out, indent=1))
