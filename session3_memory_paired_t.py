# -*- coding: utf-8 -*-
# تمرین جلسه سوم: حافظه کاری در دو وضعیت «با تصویر» و «بدون تصویر»
# تحلیل آماری با پایتون
# هر 10 نفر در هر دو وضعیت شرکت کرده‌اند، پس داده‌ها زوجی‌اند و t وابسته لازم است

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

with_picture = [9, 12, 8, 7, 5, 10, 13, 6, 11, 13]
without_picture = [7, 9, 5, 7, 7, 8, 11, 4, 9, 10]

df = pd.DataFrame({"with_picture": with_picture,
                   "without_picture": without_picture})
# ستون اصلی در طرح زوجی، تفاضل هر نفر است
df["difference"] = df["with_picture"] - df["without_picture"]

print("---- data (pandas) ----")
print(df)
print()
print(df.describe())
print()

n = len(df)
mean_diff = np.mean(df["difference"])
sd_diff = np.std(df["difference"], ddof=1)
se_diff = sd_diff / np.sqrt(n)

t_stat, p_two = stats.ttest_rel(with_picture, without_picture)
df_t = n - 1
t_crit_two = stats.t.ppf(0.975, df_t)      # بحرانی دوطرفه
t_crit_one = stats.t.ppf(0.95, df_t)       # بحرانی یک‌طرفه (سوال تکمیلی 1)
p_one = p_two / 2
cohen_dz = mean_diff / sd_diff
ci_low = mean_diff - t_crit_two * se_diff  # فاصله اطمینان 95 درصد میانگین تفاضل
ci_high = mean_diff + t_crit_two * se_diff

print("mean with picture    =", round(np.mean(with_picture), 2))
print("mean without picture =", round(np.mean(without_picture), 2))
print("differences =", list(df["difference"]))
print("mean difference =", round(mean_diff, 2))
print("sd of differences =", round(sd_diff, 2))
print("SE =", round(se_diff, 2))
print("t(%d) paired = %.2f" % (df_t, t_stat))
print("critical t (two-tailed) =", round(t_crit_two, 2))
print("critical t (one-tailed) =", round(t_crit_one, 2))
print("p-value (two-tailed) =", round(p_two, 4))
print("p-value (one-tailed) =", round(p_one, 4))
print("Cohen dz =", round(cohen_dz, 2))
print("95%% CI for mean difference = (%.2f, %.2f)" % (ci_low, ci_high))
print("better with picture:", int((df["difference"] > 0).sum()),
      "| no change:", int((df["difference"] == 0).sum()),
      "| worse:", int((df["difference"] < 0).sum()))

# سوال تکمیلی 2: اگر اشتباهی روی همین داده‌های زوجی t مستقل بزنیم چه می‌شود؟
t_wrong, p_wrong = stats.ttest_ind(with_picture, without_picture, equal_var=True)
print()
print("--- if independent t is used by mistake on the same data ---")
print("t(18) = %.2f , p = %.4f" % (t_wrong, p_wrong))

# نمودار: سمت چپ خط هر شرکت‌کننده بین دو وضعیت، سمت راست تفاضل هر نفر
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for i in range(n):
    axes[0].plot([1, 2], [without_picture[i], with_picture[i]],
                 marker="o", color="#808b96", linewidth=1)
axes[0].plot([1, 2], [np.mean(without_picture), np.mean(with_picture)],
             marker="o", color="red", linewidth=2.5, label="group mean")
axes[0].set_xticks([1, 2])
axes[0].set_xticklabels(["Without picture", "With picture"])
axes[0].set_title("Each participant in both conditions")
axes[0].set_ylabel("words remembered")
axes[0].legend()

colors = ["#58d68d" if d > 0 else "#ec7063" if d < 0 else "#aeb6bf"
          for d in df["difference"]]
axes[1].bar(range(1, n + 1), df["difference"], color=colors, edgecolor="black")
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].set_title("Difference per participant (with - without)")
axes[1].set_xlabel("participant")
axes[1].set_ylabel("difference")

plt.tight_layout()
out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "session3_memory.png")
plt.savefig(out_png, dpi=200)
print("chart saved ->", os.path.basename(out_png))
