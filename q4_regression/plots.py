import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / "results" / "results.json").read_text())
OUT = HERE / "results"
y = np.array(res["preds"]["y_test"])
names = ["RandomForest", "GradientBoosting", "MLP", "SVR_RBF", "KernelRidge_RBF", "Ridge(linear baseline)"]
labels = ["RF", "GBDT", "MLP", "SVR-RBF", "KRR-RBF", "Ridge"]
colors = ["#2a6f97", "#61a5c2", "#e07a5f", "#81b29a", "#3d8b6e", "#9e9e9e"]

fig, ax = plt.subplots(figsize=(6, 3.2))
means, ses = [], []
for n in names:
    e = ((np.array(res["preds"][n]) - y) / y) ** 2
    means.append(e.mean())
    ses.append(e.std(ddof=1) / np.sqrt(len(e)))
ax.bar(labels, means, yerr=ses, color=colors, capsize=4)
base = np.mean(((res["ablation"]["Mean predictor (train mean)"]["rel_sq_err_mean"],)))
ax.axhline(base, ls="--", c="k", lw=1, label="train-mean predictor")
ax.set_ylabel("mean relative squared error")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "bar_test_err.pdf")

fig, ax = plt.subplots(figsize=(6, 3.2))
for key, c, lab in [("RF", "#2a6f97", "Random forest"), ("GB", "#e07a5f", "Gradient boosting")]:
    a = np.array(res["tree_curves"][key])
    ax.plot(a[:, 0], a[:, 1], "o-", c=c, label=lab)
ax.axhline(1.0, ls="--", c="k", lw=1)
ax.set_xscale("log")
ax.set_xlabel("number of trees")
ax.set_ylabel("test RSE")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "tree_curves.pdf")

fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
for ax, n, lab in zip(axes, ["RandomForest", "MLP", "KernelRidge_RBF"], ["RF", "MLP", "KRR-RBF"]):
    p = np.array(res["preds"][n])
    ax.scatter(y, p, s=10, alpha=0.6)
    lo, hi = 25, 125
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_title(lab)
    ax.set_xlabel("true score")
axes[0].set_ylabel("predicted score")
fig.tight_layout()
fig.savefig(OUT / "pred_vs_true.pdf")
print("ok")
