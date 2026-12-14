# -*- coding: utf-8 -*-
# تمرین جلسه دوم: مقایسه خطاهای استروپ در دو گروه مضطرب و غیرمضطرب
# تحلیل آماری با پایتون
# دو گروه از هم مستقل‌اند، پس آزمون t مستقل (دو نمونه‌ای) استفاده می‌شود

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

anxious = [7, 9, 4, 6, 7, 3, 8, 2, 7, 6]
non_anxious = [4, 2, 7, 5, 3, 1, 0, 3, 5, 8]

df = pd.DataFrame({"anxious": anxious, "non_anxious": non_anxious})

print("---- describe (pandas) ----")
print(df.describe())
print()

n1, n2 = len(anxious), len(non_anxious)
m1, m2 = np.mean(anxious), np.mean(non_anxious)
sd1 = np.std(anxious, ddof=1)
sd2 = np.std(non_anxious, ddof=1)
var1 = np.var(anxious, ddof=1)
var2 = np.var(non_anxious, ddof=1)

# اول برابری واریانس‌ها را با آزمون لون چک می‌کنم؛ اگر برقرار باشد
# از همان t مستقل معمولی با واریانس ادغام‌شده استفاده می‌شود
levene_stat, levene_p = stats.levene(anxious, non_anxious)
print("Levene test: W =", round(levene_stat, 2), ", p =", round(levene_p, 4))

# واریانس ادغام‌شده و خطای معیار تفاوت میانگین‌ها (دستی هم همین‌ها را حساب کرده بودم)
sp2 = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
se_diff = np.sqrt(sp2 * (1 / n1 + 1 / n2))

t_stat, p_two = stats.ttest_ind(anxious, non_anxious, equal_var=True)
df_t = n1 + n2 - 2
t_crit = stats.t.ppf(0.975, df_t)          # بحرانی دوطرفه، آلفا 0.05
p_one = p_two / 2                          # اگر فرض از اول جهت‌دار بود
cohen_d = (m1 - m2) / np.sqrt(sp2)
ci_low = (m1 - m2) - t_crit * se_diff      # فاصله اطمینان 95 درصد تفاوت میانگین‌ها
ci_high = (m1 - m2) + t_crit * se_diff

print("anxious:     mean =", round(m1, 2), ", median =", np.median(anxious),
      ", var =", round(var1, 2), ", sd =", round(sd1, 2))
print("non-anxious: mean =", round(m2, 2), ", median =", np.median(non_anxious),
      ", var =", round(var2, 2), ", sd =", round(sd2, 2))
print("pooled variance =", round(sp2, 2))
print("SE of difference =", round(se_diff, 2))
print("t(%d) = %.2f" % (df_t, t_stat))
print("critical t (two-tailed) =", round(t_crit, 2))
print("p-value (two-tailed) =", round(p_two, 4))
print("p-value (one-tailed) =", round(p_one, 4))
print("Cohen d =", round(cohen_d, 2))
print("95%% CI for mean difference = (%.2f, %.2f)" % (ci_low, ci_high))

# نمودار: سمت چپ باکس‌پلات دو گروه، سمت راست میانگین‌ها با انحراف معیار
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].boxplot([anxious, non_anxious], labels=["Anxious", "Non-anxious"],
                patch_artist=True,
                boxprops=dict(facecolor="#f5cba7"))
axes[0].set_title("Stroop errors - boxplot")
axes[0].set_ylabel("number of errors")

axes[1].bar(["Anxious", "Non-anxious"], [m1, m2], yerr=[sd1, sd2],
            capsize=6, color=["#ec7063", "#5dade2"], edgecolor="black")
axes[1].set_title("Mean Stroop errors (error bar = SD)")
axes[1].set_ylabel("number of errors")

plt.tight_layout()
out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "session2_stroop.png")
plt.savefig(out_png, dpi=200)
print("chart saved ->", os.path.basename(out_png))
