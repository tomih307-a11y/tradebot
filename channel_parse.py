"""Parse a Telegram Desktop export (result.json) of the channel into signals.json: coin, direction, post time, entry, stop, TPs, leverage, timeframe, market, plus the follow-up messages
(TP hits, partial closes, stop closes) linked by reply or coin name. Message dates in the export are the PC's local time (checked against the 'وقت التحقق ... الرياض' lines: Riyadh = UTC+3).
Usage: python3 channel_parse.py result.json [signals.json]"""
import json
import re
import sys

AR = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
NUM = r"([0-9]+(?:\.[0-9]+)?)"


def flat(m):
    t = m.get("text", "")
    if isinstance(t, list):
        t = "".join(x if isinstance(x, str) else x.get("text", "") for x in t)
    return t.translate(AR)


def nums(x):
    return [float(v) for v in re.findall(r"[0-9]+(?:\.[0-9]+)?", x.replace(",", ""))]


def _clean(x):
    x = re.sub(r"[0-9]+(?:\.[0-9]+)?\s*(?:دقيقة|دقائق|ساعة|ساعات|ساعه|يوم|%|[MmHhDd]\b)", " ", x)
    x = re.sub(r"\(.*?\)", " ", x)
    return x


def _section(t, key, stops):
    m = re.search(key, t)
    if not m:
        return None
    seg = t[m.end(): m.end() + 200]
    cut = len(seg)
    for st in stops:
        k = seg.find(st)
        if 0 <= k < cut:
            cut = k
    return seg[:cut]


def parse_signal(t):
    """All formats seen: coin from 'العملة: X / USDT' | 'XUSDT' | '🔥 X | LONG'; entry single or range; stop after 'وقف الخسارة|الوقف|SL' ('إغلاق أسفل X', 'كسر X', 'إغلاق 15 دقيقة تحت X'); TP1..TPn."""
    coin = re.search(r"العملة\s*:?\s*\$?([A-Z0-9]{2,15}?)(?:\s*/\s*USDT|USDT)?\b", t) or re.search(r"🔥\s*([A-Z0-9]+)\s*\|\s*(?:LONG|SHORT)", t)
    if not coin:
        return None
    es = _section(t, r"(?:منطقة الدخول|سعر الدخول|الدخول)", ["⛔", "🛑", "وقف", "ــ", "⸻", "🎯", "الأهداف", "⚙"])
    ss = _section(t, r"(?:وقف الخسارة|الوقف|\bSL\b)", ["ــ", "⸻", "🎯", "TP1", "الأهداف", "أهداف", "⏱", "📌", "—"])
    tps = [float(x) for x in re.findall(r"TP\d\s*[:—-]\s*" + NUM, t)]
    if es is None or ss is None or not tps:
        return None
    ev, sv = nums(_clean(es)), nums(_clean(ss))
    if not ev or not sv:
        return None
    entry = sum(ev[:2]) / 2 if len(ev) >= 2 and abs(ev[0] - ev[1]) / max(ev[0], 1e-12) < 0.1 else ev[0]
    head = re.split(r"الأهداف|أهداف|TP1", t)[0]
    short = bool(re.search(r"SHORT|شورت", head))
    lev = re.search(r"الرافعة:\s*(\d+)\s*[Xx]", t)
    tf = re.search(r"الفريم:\s*([0-9]+\s*[MmHh])", t)
    return {"coin": coin.group(1), "direction": "SHORT" if short else "LONG", "entry": entry, "entry_range": ev[:2], "stop": sv[0], "tps": tps, "leverage": int(lev.group(1)) if lev else None,
            "tf": tf.group(1).replace(" ", "") if tf else None,
            "market": "futures" if ("فيوتشرز" in t and "سبوت" not in t) else ("spot" if "سبوت" in t and "فيوتشرز" not in t else "both" if "سبوت" in t else None)}


def main(path, out="signals.json"):
    msgs = json.load(open(path, encoding="utf-8"))["messages"]
    sigs, by_id = [], {}
    for m in msgs:
        if m.get("type") != "message":
            continue
        t = flat(m)
        s = parse_signal(t)
        if s:
            s.update(id=m["id"], date=m["date"], ts=int(m.get("date_unixtime", 0)), text=t[:300], events=[])
            sigs.append(s); by_id[m["id"]] = s
    ev_re = [("tp", r"تحقق الهدف|تم الهدف|TP\d\s*—"), ("partial", r"إغلاق جزئي"), ("stop", r"إغلاق على وقف|ضرب وقف|🛑 إغلاق|🏁 إغلاق الصفقة"), ("done", r"ختام الأهداف")]
    for m in msgs:
        if m.get("type") != "message":
            continue
        t = flat(m)
        if parse_signal(t):
            continue
        kinds = [k for k, rx in ev_re if re.search(rx, t)]
        if not kinds:
            continue
        s = by_id.get(m.get("reply_to_message_id"))
        if s is None:
            c = re.search(r"\b([A-Z0-9]{2,10})\s*•\s*LONG|^[^\n]*?\b([A-Z0-9]{2,10})\s*[—-]\s*(?:\d|تم)", t, re.M)
            name = (c.group(1) or c.group(2)) if c else None
            cand = [x for x in sigs if x["coin"] == name and x["date"] <= m["date"]]
            s = cand[-1] if cand else None
        if s:
            s["events"].append({"date": m["date"], "kinds": kinds, "text": t[:200]})
    json.dump(sigs, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"رسائل {len(msgs)} · توصيات مستخرجة {len(sigs)} · أول {sigs[0]['date'] if sigs else '-'} · آخر {sigs[-1]['date'] if sigs else '-'}")
    for s in sigs[:8]:
        print(f"  {s['date']} {s['coin']} دخول {s['entry']} وقف {s['stop']} أهداف {len(s['tps'])} رافعة {s['leverage']} فريم {s['tf']} · أحداث {len(s['events'])}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "signals.json")
