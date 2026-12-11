import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import umap
from sklearn.preprocessing import StandardScaler

from run import OUT, load

DRUG_EN = {"奥氮平": "olanzapine", "利培酮": "risperidone", "齐拉西酮": "ziprasidone", "阿立哌唑": "aripiprazole",
           "喹硫平": "quetiapine", "氟哌啶醇": "haloperidol", "奋乃静": "perphenazine"}

Xn_tr, d_tr, y_tr = load(0)
Xn_te, d_te, y_te = load(1)
X = np.vstack([Xn_tr, Xn_te])
y = np.concatenate([y_tr, y_te])
drug = np.array([DRUG_EN[v] for v in np.concatenate([d_tr[:, 0], d_te[:, 0]])])
is_test = np.r_[np.zeros(len(y_tr), bool), np.ones(len(y_te), bool)]

# unsupervised visualisation only: scaler from the training set, embedding uses features (no labels)
Z = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(StandardScaler().fit(Xn_tr).transform(X))
np.save(OUT / "umap_embedding.npy", Z)

fig, axes = plt.subplots(2, 2, figsize=(10, 8.6))
kw = dict(s=9, alpha=0.75, linewidths=0)

ax = axes[0, 0]
ax.scatter(*Z[~is_test].T, c="#2a6f97", label=f"train (n={(~is_test).sum()})", **kw)
ax.scatter(*Z[is_test].T, c="#e07a5f", label=f"test (n={is_test.sum()})", **kw)
ax.legend(frameon=False, markerscale=2)
ax.set_title("(a) train vs test")

ax = axes[0, 1]
sc = ax.scatter(*Z.T, c=y, cmap="viridis", vmin=np.percentile(y, 2), vmax=np.percentile(y, 98), **kw)
fig.colorbar(sc, ax=ax, label="post-treatment score y")
ax.set_title("(b) target y")

ax = axes[1, 0]
sc = ax.scatter(*Z.T, c=X.sum(1), cmap="magma", **kw)
fig.colorbar(sc, ax=ax, label="sum of 30 baseline items")
ax.set_title("(c) baseline total score")

ax = axes[1, 1]
cmap = plt.get_cmap("tab10")
for i, name in enumerate(sorted(set(drug))):
    m = drug == name
    ax.scatter(*Z[m].T, color=cmap(i), label=name, **kw)
ax.legend(frameon=False, markerscale=2, fontsize=8)
ax.set_title("(d) drug")

for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
fig.tight_layout()
fig.savefig(OUT / "umap.pdf")
fig.savefig(OUT / "umap.png", dpi=150)

c1 = [np.corrcoef(Z[:, j], X.sum(1))[0, 1] for j in range(2)]
cy = [np.corrcoef(Z[:, j], y)[0, 1] for j in range(2)]
print("corr(UMAP axis, total score)", np.round(c1, 3))
print("corr(UMAP axis, y)", np.round(cy, 3))
print("centroid train", Z[~is_test].mean(0).round(2), "test", Z[is_test].mean(0).round(2))
