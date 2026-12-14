"""Controlled ablation for MLP on the exact same 37 raw features and 5-fold CV as run.py.

Isolates two training fixes without changing features or loss:
  1. Target standardization (StandardScaler on y) + L-BFGS (removes 15% early-stopping split)
  2. Bagging (10 random initialisations) on top of (1) to reduce initialisation variance
"""

import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from run import CV, OUT, SEED, design, load, metrics, preprocessor


def run_gs(est, grid, X_tr, y_tr, X_te, y_te):
    t0 = time.time()
    pipe = Pipeline([("pre", preprocessor(use_drug=True, scale=True)), ("m", est)])
    gs = GridSearchCV(pipe, grid, cv=CV, scoring="neg_mean_squared_error", n_jobs=-1)
    gs.fit(X_tr, y_tr)
    yhat = gs.predict(X_te)
    m = metrics(y_te, yhat)
    m.update(
        cv_mse=float(-gs.best_score_),
        best_params={k: str(v) for k, v in gs.best_params_.items()},
        seconds=round(time.time() - t0, 1),
    )
    return m, yhat, gs.best_params_


def main():
    Xn_tr, d_tr, y_tr = load(0)
    Xn_te, d_te, y_te = load(1)
    X_tr, X_te = design(Xn_tr, d_tr), design(Xn_te, d_te)

    res = {}

    # 1. Standardised y + L-BFGS (no early-stopping split), same 37 features
    mlp_lbfgs = TransformedTargetRegressor(
        regressor=MLPRegressor(max_iter=2000, solver="lbfgs", random_state=SEED),
        transformer=StandardScaler(),
    )
    grid1 = {
        "m__regressor__hidden_layer_sizes": [(8,), (16,), (32,), (64,), (32, 16)],
        "m__regressor__alpha": [0.1, 1.0, 5.0, 10.0, 30.0, 100.0, 300.0],
    }
    m1, yhat1, bp1 = run_gs(mlp_lbfgs, grid1, X_tr, y_tr, X_te, y_te)
    res["MLP_37D_scaledY_LBFGS"] = m1
    print(
        f"MLP (37D, scaled-y, L-BFGS)        cvMSE={m1['cv_mse']:6.1f} "
        f"mean={m1['rel_sq_err_mean']:.4f} var={m1['rel_sq_err_var']:.4f} "
        f"RelSS={m1['rel_sum_sq']:.4f} RSE={m1['RSE']:.4f} {bp1}",
        flush=True,
    )

    # Seed stability of (1) across 10 random seeds with the CV-selected hyperparams
    hls = bp1["m__regressor__hidden_layer_sizes"]
    alpha = bp1["m__regressor__alpha"]
    seed_e, seed_rse = [], []
    for s in range(10):
        p = Pipeline([
            ("pre", preprocessor(use_drug=True, scale=True)),
            ("m", TransformedTargetRegressor(
                regressor=MLPRegressor(hidden_layer_sizes=hls, alpha=alpha, max_iter=2000,
                                       solver="lbfgs", random_state=s),
                transformer=StandardScaler(),
            )),
        ]).fit(X_tr, y_tr)
        ms = metrics(y_te, p.predict(X_te))
        seed_e.append(ms["rel_sq_err_mean"])
        seed_rse.append(ms["RSE"])
    res["MLP_37D_scaledY_LBFGS_10seeds"] = {
        "rel_sq_err_mean_list": seed_e,
        "rel_sq_err_mean_avg": float(np.mean(seed_e)),
        "rel_sq_err_mean_std": float(np.std(seed_e, ddof=1)),
        "RSE_avg": float(np.mean(seed_rse)),
        "RSE_std": float(np.std(seed_rse, ddof=1)),
    }
    print(
        f"   10-seed stability: mean_e={np.mean(seed_e):.4f} +/- {np.std(seed_e, ddof=1):.4f}, "
        f"RSE={np.mean(seed_rse):.4f} +/- {np.std(seed_rse, ddof=1):.4f}",
        flush=True,
    )

    # 2. Standardised y + L-BFGS + Bagging(10), same 37 features
    mlp_bag = TransformedTargetRegressor(
        regressor=BaggingRegressor(
            MLPRegressor(max_iter=2000, solver="lbfgs", random_state=SEED),
            n_estimators=10, random_state=SEED, n_jobs=1,
        ),
        transformer=StandardScaler(),
    )
    grid2 = {
        "m__regressor__estimator__hidden_layer_sizes": [(8,), (16,), (32,), (64,)],
        "m__regressor__estimator__alpha": [1.0, 10.0, 30.0, 100.0, 300.0],
    }
    m2, yhat2, bp2 = run_gs(mlp_bag, grid2, X_tr, y_tr, X_te, y_te)
    res["MLP_37D_scaledY_LBFGS_Bag10"] = m2
    print(
        f"MLP (37D, scaled-y, L-BFGS, Bag10) cvMSE={m2['cv_mse']:6.1f} "
        f"mean={m2['rel_sq_err_mean']:.4f} var={m2['rel_sq_err_var']:.4f} "
        f"RelSS={m2['rel_sum_sq']:.4f} RSE={m2['RSE']:.4f} {bp2}",
        flush=True,
    )

    out_path = OUT / "results_mlp_ablation.json"
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("saved", out_path)


if __name__ == "__main__":
    sys.exit(main())
