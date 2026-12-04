"""Builds MOMENTUM_PMO_ZERO_CROSS_RESPONSE_REPORT.md from the CSV outputs of pmo_zero_response.py (no new computation). Usage: pmo_zero_report.py RESULTS_DIR OUT_MD"""
import sys
import numpy as np, pandas as pd
D = sys.argv[1].rstrip("/") + "/"; OUT = sys.argv[2]
s = pd.read_csv(D + "pz_stats.csv"); e = pd.read_csv(D + "pz_exec.csv"); cf = pd.read_csv(D + "pz_confirm.csv"); co = pd.read_csv(D + "pz_concentration.csv"); cn = pd.read_csv(D + "pz_counts.csv"); ba = pd.read_csv(D + "pz_baseline_availability.csv")
def md(df):
    c = list(df.columns); L = ["| " + " | ".join(map(str, c)) + " |", "|" + "---|" * len(c)]
    for _, r in df.iterrows(): L.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(L)
SO = ["L4", "L12", "L35"]; o = []
o.append("# PMO Zero-Cross Price Response — تقرير Dev/Val (وصفي: لا استراتيجية ولا ربحية)\n")
o.append("المصدر: `PREREG_PMO_ZERO_CROSS_RESPONSE.md` (مجمّد قبل التشغيل)، السكربت `pmo_zero_response.py`، بيانات `mexc-15m-data` فقط (Dev وVal). النافذة المختومة لم تُقرأ. الاتجاه دائماً بإطار الإشارة (صعودية: الصعود لصالح؛ هبوطية: الهبوط لصالح). L4 = PMO 4/20/10، L12 = 12/20/10، L35 = 35/20/10، كلٌّ على 15m/1H/4H معاً.\n")
o.append("## 0. الجدول التنفيذي (عرض: كل العبورات)\n")
x = e[e.view == "all"].copy(); x["setting"] = pd.Categorical(x.setting, SO); x = x.sort_values(["label", "split", "setting"])
o.append("**1) الضجيج** — إشارات لكل عقد لكل يوم، حصة العبورات الملغاة بعبور معاكس خلال 16 شمعة، حصة المنفردة\n\n" + md(x[["label", "split", "setting", "n", "per_day_up", "per_day_down", "cancel16", "isolated16"]]) + "\n")
o.append("**2) الالتقاط المبكر / التأخر** — وسيط المسافة (ATR) من حد آخر 32 شمعة إلى سعر الإشارة، وسيط الشموع منذ ذلك الحد، وسيط حركة آخر 16 شمعة بإطار الاتجاه\n\n" + md(x[["label", "split", "setting", "med_dist32", "med_bars32", "med_pre16"]]) + "\n")
o.append("**3) نسبة الحركة في اتجاه الإشارة** — ret>0 عند 8/16/32، و«لصالح أولاً» عند 32 بين الحالات ذات الحركة (فواصل 95% بالأسابيع)\n\n" + md(x[["label", "split", "setting", "up8_stat", "up16_stat", "up32_stat", "up32_lo", "up32_hi", "ffm32_stat", "ffm32_lo", "ffm32_hi"]]) + "\n")
o.append("**3-ب) الفرق عن خط الأساس العشوائي** (على الإشارات التي توفّر لها أساس فقط؛ انظر التحفظات في §6)\n\n" + md(x[["label", "split", "setting", "up32_base_m", "up32_diff", "up32_diff_lo", "up32_diff_hi", "ffm32_base_m", "ffm32_diff", "ffm32_diff_lo", "ffm32_diff_hi"]]) + "\n")
o.append("**4) التغطية** — من الشموع التي تلاها أول لمس +1 ATR لصالح الاتجاه خلال 32 شمعة، نسبة التي سبقتها إشارة بالاتجاه نفسه خلال آخر 16 شمعة، مقابل نسبة أي شمعة عشوائية (مرجع الصدفة)\n\n" + md(x[["label", "split", "setting", "coverage", "coverage_chance"]]) + "\n")
a = s[s.view == "all"]
def g(m, h, col="stat"): return a[(a.metric == m) & (a.h == h)].set_index(["setting", "split", "label"])[col]
T = pd.DataFrame({"n": g("r", 32, "n"), "ret>0": g("up", 32), "ret<0": g("dn", 32), "لصالح فقط": g("cat1", 32), "ضد فقط": g("cat2", 32), "تذبذب (لصالح أولاً)": g("cat3", 32), "تذبذب (ضد أولاً)": g("cat4", 32), "ملتبس": g("cat5", 32), "بلا حركة": g("cat0", 32), "لصالح أولاً بين ذوات الحركة": g("ffm", 32), "متوسط ret (ATR)": g("r", 32), "MFE (ATR)": g("mfe", 32), "MAE (ATR)": g("mae", 32), "بعد الرسوم % (متوسط)": g("afm", 32)}).reset_index()
o.append("## 1. المجموعات الثماني عند 32 شمعة (كل العبورات)\n")
for sp in ("dev", "val"):
    for st in SO:
        t = T[(T.split == sp) & (T.setting == st)].drop(columns=["setting", "split"]); t["label"] = pd.Categorical(t.label, ["UA", "UB", "UC", "UD", "DA", "DB", "DC", "DD", "EARLY4", "ALL8"]); t = t.sort_values("label")
        o.append(f"**{st} — {sp}**\n\n" + md(t) + "\n")
o.append("«بعد الرسوم» = متوسط العائد % − 0.08% (0.04% لكل جانب، بلا انزلاق) — **ليس ربحية**. القياس الخام منفصل (ATR).\n")
o.append("## 2. الآفاق 1/2/4/8/16/32 (نسبة ret>0 ومتوسط ret بوحدة ATR)\n")
rows = []
for st in SO:
    for sp in ("dev", "val"):
        for lab in ("EARLY4", "ALL8"):
            r = dict(setting=st, split=sp, label=lab)
            for h in (1, 2, 4, 8, 16, 32):
                q = a[(a.setting == st) & (a.split == sp) & (a.label == lab) & (a.h == h)]; r[f"up{h}"] = q[q.metric == "up"].stat.values[0]; r[f"r{h}"] = q[q.metric == "r"].stat.values[0]
            rows.append(r)
o.append(md(pd.DataFrame(rows)) + "\n")
o.append("## 3. عرض التهدئة (16 شمعة لكل اتجاه) والإشارات المُسقَطة — ALL8، 32 شمعة\n")
v = s[(s.label == "ALL8") & (s.h == 32) & (s.metric.isin(["up", "r"]))].pivot_table(index=["setting", "split", "view"], columns="metric", values="stat").reset_index(); n_ = s[(s.label == "ALL8") & (s.h == 32) & (s.metric == "r")][["setting", "split", "view", "n"]]
v = v.merge(n_)[["setting", "split", "view", "n", "up", "r"]].rename(columns={"up": "ret>0", "r": "متوسط ret (ATR)"}); o.append(md(v) + "\n")
o.append("## 4. التأكيد الفني (انضمام 1H ثم 4H خلال 96 شمعة) — كل العبورات\n")
k = cf[(cf.view == "all") & cf.label.isin(["ALL8", "EARLY4", "UA", "UB", "DA", "DB"]) & cf.metric.isin(["pre_aligned_1h", "pre_aligned_4h", "join_1h_within96", "join_4h_within96", "conf_none", "conf_partial", "conf_h4_only", "conf_both", "median_join_1h", "median_join_4h"])]
kp = k.pivot_table(index=["setting", "split", "label"], columns="metric", values="stat").reset_index()[["setting", "split", "label", "pre_aligned_1h", "pre_aligned_4h", "join_1h_within96", "median_join_1h", "join_4h_within96", "median_join_4h", "conf_none", "conf_partial", "conf_h4_only", "conf_both"]]
o.append("انضمام = أول شمعة 15m بعد الإشارة تصير فيها حالة الفريم بجهة الإشارة، بين غير المتوافقين مسبقاً؛ الوسيط بعدد شموع 15m؛ جزئي (conf_partial) = انضم 1H ولم ينضم 4H؛ 4H فقط/كلاهما منفصلان. جداول سعر×تأكيد الكاملة في `pz_cross.csv`.\n\n" + md(kp) + "\n")
o.append("## 5. التركّز (كل العبورات)\n")
o.append(md(co[(co.view == "all") & co.label.isin(["ALL8", "EARLY4"])][["setting", "split", "label", "n", "symbols", "weeks", "top10_share", "mean_r32", "mean_r32_ex_top10", "up32", "up32_ex_top10", "weeks_ge10", "share_weeks_pos_r32"]]) + "\n")
o.append("## 6. الأعداد والتحفظات\n")
o.append(md(cn) + "\n\nتوفّر خط الأساس (إشارات وُجدت لها 5 شموع مطابقة بعد استبعاد ±32 شمعة حول أي إشارة):\n\n" + md(ba) + "\n")
o.append("""
- **Dev:** `no_state` (عبورات أُسقطت لعدم اكتمال حالة 1H/4H بعد إخفاء أول 100 شمعة) = حوالي 16% من عبورات Dev وصفر في Val. السبب لم يُفحص بعد (احتمال: عقود مدرجة متأخراً أو تسخين غير كافٍ لبعضها في البيانات المحفوظة).
- **خط الأساس حسّاس:** ret>0 للأساس يتباين بشدة بين المجموعات (L12 Dev: UA ≈ 0.32، UC ≈ 0.57) لأن المجموعة مرتبطة باتجاه العقد في ذلك الأسبوع، ولأن استبعاد ±32 شمعة حول الإشارات يُبقي شموعاً من فترات اتجاهية بلا عبور. فروق EARLY4 الموجبة وفروق UC/DC/DD السالبة هي في معظمها أثر هذا الاختيار وليست أثر الإشارة. على ALL8 (يتوازن فيه الأثر) الفرق ≈ −0.01 إلى −0.03.
- **توفر الأساس:** L4 ≈ 25–29%، L12 ≈ 73–79%، L35 ≈ 98% فقط؛ الإشارات الكثيفة تستبعد معظم الشموع.
- **انجراف الفترة:** ret>0 للصعودية ≈ 0.40–0.47 وret<0 ≈ 0.52–0.59 في كل الإعدادات، متسق مع انجراف هابط في العقود خلال الفترة.
- جداول كثيرة بلا فرضية مؤكِّدة ولا تصحيح تعدد؛ لا يُعلن إعداد أفضل.
""")
open(OUT, "w").write("\n".join(o))
