# -*- coding: utf-8 -*-
"""
Violin Plot Visualization
==============
**Author**: `zhibin Li`__
# python test_violinplot.py

"""
import numpy as np
import pandas as pd
import os
import random

import matplotlib
matplotlib.use("Agg")   # use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib as mpl

from sklearn.metrics import r2_score
import seaborn as sns


import pandas as pd
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt

# Read Excel file
readdf = pd.read_excel("prediction_results.xlsx")

df = pd.DataFrame({
    "True Values": readdf["Y_true"],
    "Predicted Values": readdf["Y_pred"]
})

# ===== Check for degenerate groups (variance=0 or only 1 sample) =====
group_var = df.groupby("True Values")["Predicted Values"].nunique()
degenerate_groups = group_var[group_var <= 1].index.tolist()

print("Degenerate groups (violinplot unavailable, will use boxplot/stripplot instead):", degenerate_groups)

# ===== Set canvas and style =====
plt.figure(figsize=(6, 5))
mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['axes.titlesize'] = 16
mpl.rcParams['axes.labelsize'] = 12
mpl.rcParams['xtick.labelsize'] = 12
mpl.rcParams['ytick.labelsize'] = 12
mpl.rcParams['axes.linewidth'] = 0.3
mpl.rcParams['xtick.major.width'] = 0.3
mpl.rcParams['ytick.major.width'] = 0.3

# Nature-style colors (first 5 for five groups)
nature_colors = ['#4E79A7', '#F28E2B', '#E15759', '#76B7B2', '#59A14F']

order = [0, 0.25, 0.5, 0.75, 1]

# ===== If no degenerate groups → use violinplot =====
if len(degenerate_groups) == 0:
    sns.violinplot(
        x="True Values", y="Predicted Values", data=df,
        order=order, palette=nature_colors,
        inner=None, linewidth=0.3, bw=0.2  # bw adjusts bandwidth to avoid errors
    )

    # Overlay boxplot
    sns.boxplot(
        x="True Values", y="Predicted Values", data=df,
        order=order, width=0.15, showcaps=True,
        boxprops={'facecolor': 'white', 'linewidth': 0.7},
        whiskerprops={'linewidth': 0.7},
        medianprops={'color': 'black', 'linewidth': 1}
    )

# ===== If degenerate groups exist → use boxplot + stripplot =====
else:
    sns.boxplot(
        x="True Values", y="Predicted Values", data=df,
        order=order, width=0.4, showcaps=True,
        boxprops={'facecolor': 'white', 'linewidth': 0.7},
        whiskerprops={'linewidth': 0.7},
        medianprops={'color': 'black', 'linewidth': 1}
    )
    sns.stripplot(
        x="True Values", y="Predicted Values", data=df,
        order=order, color="0.3", alpha=0.6
    )

# ===== Axis labels =====
plt.xlabel("True Fx (N)")
plt.ylabel("Predicted Fx (N)")

# ===== Save as high-resolution SVG =====
plt.savefig("Tz_V1.svg", format="svg", dpi=1200, bbox_inches="tight")
plt.show()
