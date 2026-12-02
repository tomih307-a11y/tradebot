"""Data-quality audit of the exported OHLCV (offline). Writes results/data_quality.md. No network."""
import csv, glob, gzip, json, os, sys
import numpy as np
DATA = os.environ.get("DATA_DIR", "/home/user/tradebot/export/pkg/data_export")


def load(path):
    with gzip.open(path, "rt") as f:
        rows = list(csv.reader(f))[1:]
    return np.array(rows, float)


def audit(folder, step):
    out = []
    for p in sorted(glob.glob(f"{DATA}/{folder}/*.csv.gz")):
        sym = os.path.basename(p)[:-7]; a = load(p); t = a[:, 0]
        dt = np.diff(t); gaps = dt[dt != step]
        missing = int(((gaps / step) - 1).sum()) if len(gaps) else 0
        bad = int(((a[:, 2] < a[:, 3]) | (a[:, 4] > a[:, 2] + 1e-12) | (a[:, 4] < a[:, 3] - 1e-12) | (a[:, 1] > a[:, 2] + 1e-12) | (a[:, 1] < a[:, 3] - 1e-12)).sum())
        ret = np.abs(a[1:, 4] / a[:-1, 4] - 1)
        out.append(dict(sym=sym, n=len(a), t0=int(t[0]), t1=int(t[-1]), dup=int((dt == 0).sum()), unsorted=int((dt < 0).sum()), gaps=int(len(gaps)), missing=missing,
                        zero_vol=int((a[:, 5] <= 0).sum()), nonpos=int((a[:, 1:5] <= 0).sum()), bad_ohlc=bad, big_move=int((ret > 0.5).sum()), maxret=float(ret.max())))
    return out


def ts(x): 
    import datetime; return datetime.datetime.fromtimestamp(x, datetime.timezone.utc).strftime("%Y-%m-%d")


lines = ["# جودة البيانات (فحص آلي، بلا إنترنت)\n"]
res = {}
for folder, step in (("15m", 900), ("1h", 3600)):
    r = audit(folder, step); res[folder] = r
    n = np.array([x["n"] for x in r]); full = n.max()
    lines.append(f"\n## {folder}: {len(r)} عملة · أطول سجل {full} شمعة · وسيط {int(np.median(n))} · أقصر {n.min()}\n")
    lines.append(f"- بداية موحدة: {ts(min(x['t0'] for x in r))} → {ts(max(x['t0'] for x in r))} (أبكر/أحدث بداية بين العملات) · النهاية: {ts(min(x['t1'] for x in r))} → {ts(max(x['t1'] for x in r))}")
    lines.append(f"- شموع مكررة داخل الملفات: {sum(x['dup'] for x in r)} · غير مرتبة: {sum(x['unsorted'] for x in r)} (التكرار أُزيل عند التصدير بالاحتفاظ بأول ظهور؛ لم يُسجَّل عددها الأصلي)")
    lines.append(f"- فجوات زمنية: {sum(x['gaps'] for x in r)} فجوة · شموع مفقودة إجمالاً {sum(x['missing'] for x in r)} ({sum(x['missing'] for x in r)/sum(n)*100:.3f}% من الشموع)")
    lines.append(f"- شموع حجمها صفر: {sum(x['zero_vol'] for x in r)} · أسعار غير موجبة: {sum(x['nonpos'] for x in r)} · OHLC غير متسق: {sum(x['bad_ohlc'] for x in r)} · حركات >50% في شمعة: {sum(x['big_move'] for x in r)}")
    short = [x for x in r if x["n"] < 0.9 * full]
    lines.append(f"- عملات بسجل أقصر من 90% من الأطول (إدراج حديث غالباً): {len(short)}: " + ", ".join(f"{x['sym'][:-5]}({x['n']})" for x in short))
    worst = sorted(r, key=lambda x: -x["missing"])[:5]
    lines.append("- أكثر العملات فقداً للشموع: " + ", ".join(f"{x['sym'][:-5]}({x['missing']})" for x in worst))
lines.append("\n## الاستبعاد\n- لا عملة استُبعدت من الملفات المرسلة. معايير الاستبعاد المسبقة في الاختبار: أقل من 2,000 شمعة 15د (≈21 يوماً)، أو >2% شموع مفقودة، أو OHLC غير متسق. العملات المستبعدة فعلاً مذكورة أدناه.")
open("results/data_quality.json", "w").write(json.dumps(res))
ex = [x for x in res["15m"] if x["n"] < 2000 or x["missing"] / max(1, x["n"]) > 0.02 or x["bad_ohlc"] > 0 or x["nonpos"] > 0]
lines.append("- المستبعد: " + (", ".join(f"{x['sym']} (n={x['n']}, مفقود={x['missing']}, OHLC سيئ={x['bad_ohlc']})" for x in ex) if ex else "لا شيء"))
lines.append("\n## تحيّز الناجين\nقائمة العملات = ما كان سائلاً (turnover 24س ≥ 300 ألف$) وقت التصدير (ديسمبر 2026). العملات التي أُوقفت أو انهارت قبلها غير موجودة، وهذا يحابي نتائج اللونغ. وتضم القائمة عملات أُدرجت خلال الفترة (سجلها أقصر) فتدخل الاختبار عند توفر 400 شمعة على الأقل.")
open("results/data_quality.md", "w").write("\n".join(lines))
print("\n".join(lines))
