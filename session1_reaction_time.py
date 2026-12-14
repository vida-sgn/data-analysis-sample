# -*- coding: utf-8 -*-
# تمرین جلسه اول - سوال 3: آمار توصیفی زمان واکنش
# تحلیل آماری با پایتون
# داده‌ها زمان واکنش 20 نفر به یک محرک بینایی ساده است (میلی‌ثانیه)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# داده‌ها را اول داخل یک دیتافریم می‌گذارم تا بشود راحت رویش کار کرد
reaction = [290, 315, 260, 340, 278, 302, 245, 325, 298, 355,
            285, 310, 272, 332, 294, 368, 280, 306, 265, 320]

df = pd.DataFrame({"reaction_time": reaction})

print("---- describe (pandas) ----")
print(df.describe())
print()

# شاخص‌های مرکزی و پراکندگی با نامپای
# دقت: ddof=1 یعنی واریانس نمونه حساب می‌شود، چون این 20 نفر نمونه‌اند نه کل جامعه
n = len(df)
total = np.sum(df["reaction_time"])
mean = np.mean(df["reaction_time"])
median = np.median(df["reaction_time"])
var_sample = np.var(df["reaction_time"], ddof=1)
sd_sample = np.std(df["reaction_time"], ddof=1)
ss = np.sum((df["reaction_time"] - mean) ** 2)   # مجموع مجذور انحراف‌ها

q1 = df["reaction_time"].quantile(0.25)
q3 = df["reaction_time"].quantile(0.75)
iqr = q3 - q1
data_range = df["reaction_time"].max() - df["reaction_time"].min()
skew = df["reaction_time"].skew()

print("n =", n)
print("sum =", total)
print("mean =", round(mean, 2))
print("median =", median)
print("sum of squared deviations =", ss)
print("variance (sample) =", round(var_sample, 2))
print("std (sample) =", round(sd_sample, 2))
print("min =", df["reaction_time"].min(), " max =", df["reaction_time"].max())
print("range =", data_range)
print("Q1 =", q1, " Q3 =", q3, " IQR =", round(iqr, 2))
print("skewness =", round(skew, 2))
print("sorted =", sorted(reaction))

# نمودارها: هیستوگرام برای شکل توزیع و باکس‌پلات برای دیدن پراکندگی و نقاط دور
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].hist(reaction, bins=6, color="#7fb3d5", edgecolor="black")
axes[0].axvline(mean, color="red", linestyle="--", label="mean = 302")
axes[0].axvline(median, color="green", linestyle=":", linewidth=2, label="median = 300")
axes[0].set_title("Histogram of reaction times")
axes[0].set_xlabel("reaction time (ms)")
axes[0].set_ylabel("frequency")
axes[0].legend()

axes[1].boxplot(reaction, patch_artist=True,
                boxprops=dict(facecolor="#a9dfbf"))
axes[1].set_title("Boxplot of reaction times")
axes[1].set_ylabel("reaction time (ms)")

plt.tight_layout()
out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "session1_reaction_time.png")
plt.savefig(out_png, dpi=200)
print("chart saved ->", os.path.basename(out_png))
