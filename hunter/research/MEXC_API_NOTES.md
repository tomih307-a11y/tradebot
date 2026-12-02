# واجهات MEXC المستخدمة وما تحققتُ منه فعلياً (فحص عام بلا مفاتيح، من GitHub runner)
المصدر: `mexc_probe.py` (مخرجاته الخام في results/mexc_probe_output.txt) و`mexc_specs.py` (results/specs150.csv). Base: https://contract.mexc.com
| الواجهة | الحالة المختبرة | ملاحظات |
|---|---|---|
| GET /api/v1/contract/ping | تعمل | تعيد زمن الخادم بالميلي ثانية (لمعايرة الساعة) |
| GET /api/v1/contract/detail | تعمل | 1,186 عقداً (1,104 USDT)، كلها state=0. حقول مفيدة: contractSize, priceUnit (tick), volUnit (step), minVol, maxVol, takerFeeRate/makerFeeRate, minLeverage/maxLeverage, createTime (تاريخ الإدراج), apiAllowed, indexOrigin |
| GET /api/v1/contract/ticker | تعمل (لحظية فقط) | lastPrice, amount24 (دوران USDT)، volume24, holdVol (**Open Interest لقطة**), fundingRate, fairPrice, indexPrice |
| GET /api/v1/contract/kline/{sym} | تعمل | Min1/Min5/Min15/Min60/Hour4/Day1؛ ≤1500 شمعة/طلب؛ الحقول time/open/high/low/close/vol/amount (+real*). عمق الـ15د/5د/1د المتاح للتصدير ≈ آخر 300 يوم فقط (طلب 400 يوم رجع 0)؛ 1س/4س/يومي يمتد أبعد (طلب -1000 يوم أعاد بيانات BTC) |
| GET /api/v1/contract/funding_rate/history | تعمل | صفحات (pageSize حتى 100)، BTC: 1,618 سجلاً، EVAA: 2,552 (collectCycle 4 ساعات لبعض العقود) |
| GET /api/v1/contract/funding_rate/{sym} | تعمل | الحالي + الحد الأقصى/الأدنى |
| GET /api/v1/contract/depth/{sym} | لقطة فقط | لا تاريخ → لا يصلح للـBacktest |
| GET /api/v1/contract/deals/{sym} | آخر الصفقات فقط | لا تاريخ |
| /contract/open_interest/{sym}, /openInterest?symbol= | 404 | **لا OI تاريخي** عبر الواجهة العامة |
| /contract/index_price, fair_price, risk_reverse(+history) | تعمل | سعر المؤشر والعادل وصندوق التأمين |
| حدود المعدل | 25 طلباً متتالياً خلال 3.5 ثانية كلها 200، بلا ترويسات حد | حد MEXC الرسمي لم أقِسه؛ يجب مراجعة التوثيق الرسمي قبل أي ماسح/محرك تنفيذ |
## رسوم (من API، للـ150 عقداً)
takerFeeRate: صفر لـ68 عقداً، 0.01% لـ2، **0.02% لـ69**، 0.04% لـ10، 0.1% لـ1؛ makerFeeRate = 0. (قد تختلف رسوم حسابك/مستواك؛ تحقق منها في حسابك.) الجولتان السابقتان افترضتا رسوماً أعلى بكثير (0.16% ذهاباً وإياباً)؛ أُعيد حساب نتائجهما في ANALYSIS.md.
## ما لم أتحقق منه (ويجب عليك التحقق منه قبل أي محرك تنفيذ)
- **واجهات التداول الخاصة** (إرسال/إلغاء الأوامر، وقف الخسارة، الرصيد، الهامش): لم أختبرها (لا مفاتيح، وممنوع أوامر حقيقية). apiAllowed=True على مستوى العقد **لا يثبت** أن حسابك/مفتاحك يستطيع إرسال أوامر العقود الآجلة عبر API؛ تحقق من إعدادات المفتاح والقيود الجغرافية والتنظيمية في حسابك ومن التوثيق الرسمي.
- لا أفترض وجود Sandbox رسمي لدى MEXC؛ الـPaper trading المخطط محاكاة محلية على بيانات السوق فقط.
- أنواع الأوامر المدعومة وطريقة وقف الخسارة (trigger/plan orders) ودقة السعر والكمية يجب اختبارها بمفتاح قراءة ثم محاكاة قبل أي تداول.
