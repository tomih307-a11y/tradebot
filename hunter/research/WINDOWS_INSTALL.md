# تثبيت وتشغيل كود البحث على Windows (لا يحتوي أي كود تداول حقيقي)
1. ثبّت Python 3.11+ من python.org (فعّل Add to PATH).
2. افتح PowerShell داخل مجلد `hunter\research` ثم:
   `py -m venv .venv` ثم `.venv\Scripts\activate` ثم `pip install -r requirements.txt`
3. ضع مجلد البيانات (data_export من حزمة البيانات) ثم اضبط المتغير: `$env:DATA_DIR="C:\path\data_export"` (وللاختبار القديم: `$env:OLD_DIR="C:\path\data_old"`).
4. الاختبارات: `py test_hunter.py` (يجب أن تنتهي بـ ALL TESTS PASSED).
5. إعادة إنتاج البحث بالترتيب: `py run_hunter.py dev` ثم `py run_hunter.py select` ثم `py run_hunter.py final` (مرة واحدة فقط) ثم `py run_old.py` ثم `py analysis.py` ثم `py report_hunter.py`.
6. لا تضع مفاتيح API في أي ملف داخل المشروع: استخدم متغيرات البيئة فقط (`setx MEXC_API_KEY ...`) عند بناء محرك التنفيذ لاحقاً.
