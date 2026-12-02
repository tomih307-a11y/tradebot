# research2 — الجولة البحثية الثانية (Early Liquidity Entry)
بحث فقط: لا ماسح ولا تنفيذ. يعمل بلا إنترنت على بيانات الحزمة (`DATA_DIR`، الافتراضي export/pkg/data_export).
- `PLAN.md` الخطة المثبتة · `CHANGELOG.md` كل التعديلات · `config_frozen.json` الإعدادات المثبتة (sha256 للقواعد)
- `common.py` (التنفيذ والتكاليف والأحداث) · `model_d.py … model_h.py` · `model_baseline.py` (A,B,C) · `model_timing.py` (تحليل أبكر دخول)
- `run_all.py dev|select|final` · `stats.py` (Bootstrap عنقودي) · `report.py` · `test_lookahead.py` · `data_quality.py`
- `results/REPORT.md` التقرير النهائي · `comparison.csv` · `acceptance_final.csv` · `by_month/by_regime/by_coin.csv` · `trades_*.csv.gz` سجل الصفقات الكامل · `signals_*.csv.gz` سجل كل الإشارات مع أسباب الاستبعاد
التشغيل: `python3 test_lookahead.py && python3 run_all.py dev && python3 run_all.py select && python3 run_all.py final && python3 report.py`
