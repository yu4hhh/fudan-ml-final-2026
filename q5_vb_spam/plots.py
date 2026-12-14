"""Generate figures for Q5 Variational Bayes Enron-Spam report."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
res = json.loads((OUT / "results.json").read_text())

# ---------------------------------------------------------------------------
# Figure 1: ELBO monotonic convergence + Calibration reliability diagram
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6))

elbo = res["main"]["VB-LR (Full, Probit)"]["elbo_history"]
alpha = res["main"]["VB-LR (Full, Probit)"]["alpha_history"]
iters = np.arange(1, len(elbo) + 1)

ax1.plot(iters, np.array(elbo) / 1e3, "o-", color="#2a6f97", lw=1.8, ms=4, label="ELBO ($\\times 10^3$)")
ax1.set_xlabel("CAVI iteration")
ax1.set_ylabel("ELBO ($\\times 10^3$)", color="#2a6f97")
ax1.tick_params(axis="y", labelcolor="#2a6f97")
ax1.set_title("VB-LR Monotonic ELBO & Inferred $\\mathbb{E}[\\alpha]$")

ax1b = ax1.twinx()
ax1b.plot(iters, alpha, "s--", color="#e07a5f", lw=1.4, ms=3.5, label="$\\mathbb{E}[\\alpha]$")
ax1b.set_ylabel("Inferred precision $\\mathbb{E}[\\alpha]$", color="#e07a5f")
ax1b.tick_params(axis="y", labelcolor="#e07a5f")

# Calibration diagram
ax2.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
styles = [
    ("VB-LR (Full, Probit)", "#2a6f97", "o-"),
    ("VB-LR (Full, Plug-in)", "#61a5c2", "s--"),
    ("L2-LogReg (5-fold CV)", "#e07a5f", "^-."),
    ("Bayesian MNB (Exact)", "#81b29a", "d:"),
]
for name, col, st in styles:
    bins = res["main"][name]["cal_bins"]
    xs = [b["mean_pred"] for b in bins if b["count"] > 0]
    ys = [b["emp_pos"] for b in bins if b["count"] > 0]
    ece = res["main"][name]["ece"]
    ax2.plot(xs, ys, st, color=col, lw=1.5, ms=4, label=f"{name} (ECE={ece:.3f})")
ax2.set_xlabel("Mean predicted spam probability")
ax2.set_ylabel("Empirical spam fraction")
ax2.set_title("Reliability Diagram (Test Set, $n=6744$)")
ax2.legend(frameon=False, fontsize=7.5, loc="upper left")

fig.tight_layout()
fig.savefig(OUT / "vb_elbo_calibration.pdf")
fig.savefig(OUT / "vb_elbo_calibration.png", dpi=180)

# ---------------------------------------------------------------------------
# Figure 2: Cross-Mailbox LOMO F1 + Selective Prediction Error vs Coverage
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6))

mbs = [f"enron{i}" for i in range(1, 7)]
x = np.arange(len(mbs))
w = 0.26
vb_f1 = [res["lomo"][m]["VB-LR"]["f1"] for m in mbs]
lr_f1 = [res["lomo"][m]["L2-LogReg"]["f1"] for m in mbs]
nb_f1 = [res["lomo"][m]["Bayesian-MNB"]["f1"] for m in mbs]

ax1.bar(x - w, vb_f1, w, color="#2a6f97", label="VB-LR (Full, Probit)")
ax1.bar(x, lr_f1, w, color="#e07a5f", label="L2-LogReg (CV)")
ax1.bar(x + w, nb_f1, w, color="#81b29a", label="Bayesian MNB (Exact)")
ax1.set_xticks(x)
ax1.set_xticklabels([f"E{i}" for i in range(1, 7)])
ax1.set_ylim(0.85, 1.0)
ax1.set_ylabel("F1 score")
ax1.set_title("Leave-One-Mailbox-Out (LOMO) F1")
ax1.legend(frameon=False, fontsize=8, loc="lower right")

curve = res["uncertainty"]["selective_curve"]
covs = [c["coverage"] * 100 for c in curve]
err_ent = [c["err_by_entropy"] * 100 for c in curve]
err_sd = [c["err_by_sd"] * 100 for c in curve]
ax2.plot(covs, err_ent, "o-", color="#2a6f97", lw=1.8, ms=4, label="Ranked by predictive entropy")
ax2.plot(covs, err_sd, "s--", color="#e07a5f", lw=1.6, ms=4, label="Ranked by posterior std $\\sigma_*$")
ax2.set_xlabel("Coverage (% emails auto-classified)")
ax2.set_ylabel("Classification error rate (%)")
ax2.set_title("Selective Prediction Using VB Uncertainty")
ax2.legend(frameon=False, fontsize=8, loc="upper left")

fig.tight_layout()
fig.savefig(OUT / "vb_lomo_uncertainty.pdf")
fig.savefig(OUT / "vb_lomo_uncertainty.png", dpi=180)

print("saved vb_elbo_calibration.pdf and vb_lomo_uncertainty.pdf")
