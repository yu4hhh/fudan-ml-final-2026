import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
from pathlib import Path

import numpy as np
import openpyxl
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SEED = 0
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
N_NUM = 30


def load(sheet):
    ws = openpyxl.load_workbook(HERE / "data.xlsx", read_only=True, data_only=True).worksheets[sheet]
    rows = [r for r in ws.iter_rows(values_only=True) if r[0] is not None]
    X_num = np.array([[float(v) for v in r[:N_NUM]] for r in rows])
    drug = np.array([[r[N_NUM]] for r in rows], dtype=object)
    y = np.array([float(r[N_NUM + 1]) for r in rows])
    return X_num, drug, y


def design(X_num, drug):
    return np.hstack([X_num, drug]).astype(object)


def preprocessor(use_drug=True, scale=True):
    num = StandardScaler() if scale else "passthrough"
    parts = [("num", num, list(range(N_NUM)))]
    if use_drug:
        parts.append(("drug", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [N_NUM]))
    return ColumnTransformer(parts, remainder="drop")


def per_sample_rel_sq_err(y, yhat):
    return ((yhat - y) / y) ** 2


def metrics(y, yhat):
    e = per_sample_rel_sq_err(y, yhat)
    return {
        "rel_sq_err_mean": float(e.mean()),
        "rel_sq_err_var": float(e.var(ddof=1)),
        "rel_sq_err_median": float(np.median(e)),
        "RSE": float(((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        "rel_sum_sq": float(((y - yhat) ** 2).sum() / (y ** 2).sum()),
        "RMSE": float(np.sqrt(((y - yhat) ** 2).mean())),
        "MAE": float(np.abs(y - yhat).mean()),
        "R2": float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
    }


def models():
    return {
        "RandomForest": (
            RandomForestRegressor(random_state=SEED, n_jobs=-1),
            {"m__n_estimators": [500], "m__max_features": [0.2, 0.33, 0.5, 1.0],
             "m__min_samples_leaf": [1, 3, 5, 10]},
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=SEED),
            {"m__n_estimators": [200, 500, 1000], "m__learning_rate": [0.01, 0.05],
             "m__max_depth": [2, 3, 4], "m__subsample": [0.7, 1.0]},
        ),
        "MLP": (
            MLPRegressor(max_iter=3000, early_stopping=True, validation_fraction=0.15,
                         n_iter_no_change=50, random_state=SEED),
            {"m__hidden_layer_sizes": [(16,), (32,), (64,), (32, 16), (64, 32)],
             "m__alpha": [1e-3, 1e-2, 1e-1, 1.0, 10.0], "m__learning_rate_init": [1e-3, 1e-2]},
        ),
        "SVR_RBF": (
            SVR(kernel="rbf"),
            {"m__C": [10, 30, 100, 300, 1000], "m__gamma": [0.001, 0.003, 0.01, 0.03],
             "m__epsilon": [1.0, 3.0, 5.0]},
        ),
        "KernelRidge_RBF": (
            KernelRidge(kernel="rbf"),
            {"m__alpha": [0.01, 0.03, 0.1, 0.3, 1.0], "m__gamma": [0.0003, 0.001, 0.003, 0.01, 0.03]},
        ),
        "Ridge(linear baseline)": (RidgeCV(alphas=np.logspace(-3, 3, 25)), {}),
    }


def fit_cv(est, grid, X, y, use_drug=True, scale=True):
    pipe = Pipeline([("pre", preprocessor(use_drug, scale)), ("m", est)])
    if grid:
        gs = GridSearchCV(pipe, grid, cv=CV, scoring="neg_mean_squared_error", n_jobs=-1)
        gs.fit(X, y)
        return gs.best_estimator_, gs.best_params_, -gs.best_score_
    pipe.fit(X, y)
    mse = -np.mean(((cross_val_predict(pipe, X, y, cv=CV) - y) ** 2))
    return pipe, {}, -mse


def main():
    OUT.mkdir(exist_ok=True)
    Xn_tr, d_tr, y_tr = load(0)
    Xn_te, d_te, y_te = load(1)
    X_tr, X_te = design(Xn_tr, d_tr), design(Xn_te, d_te)
    print(f"train {X_tr.shape}, test {X_te.shape}")

    res = {"main": {}, "preds": {"y_test": y_te.tolist()}}
    best = {}
    for name, (est, grid) in models().items():
        t = time.time()
        model, params, cv_mse = fit_cv(est, grid, X_tr, y_tr)
        yhat = model.predict(X_te)
        m = metrics(y_te, yhat)
        m.update(cv_mse=float(cv_mse), best_params={k: str(v) for k, v in params.items()},
                 seconds=round(time.time() - t, 1))
        res["main"][name] = m
        res["preds"][name] = yhat.tolist()
        best[name] = params
        print(f"{name:24s} cvMSE={cv_mse:8.2f} test mean={m['rel_sq_err_mean']:.4f} "
              f"var={m['rel_sq_err_var']:.5f} RSE={m['RSE']:.3f} {params}", flush=True)

    # NN seed variability: retrain best MLP with different initialisations
    mlp_params = {k[3:]: v for k, v in best["MLP"].items()}
    seeds = []
    for s in range(10):
        p = Pipeline([("pre", preprocessor()), ("m", MLPRegressor(max_iter=3000, early_stopping=True,
                      validation_fraction=0.15, n_iter_no_change=50, random_state=s, **mlp_params))])
        p.fit(X_tr, y_tr)
        seeds.append(metrics(y_te, p.predict(X_te))["rel_sq_err_mean"])
    res["mlp_seeds"] = seeds
    print("MLP over 10 seeds:", np.mean(seeds), np.std(seeds, ddof=1))

    # Ablations (each tuned by CV again on training set only)
    abl = {}
    defs = models()

    def run(tag, name, est, grid, **kw):
        model, params, cv_mse = fit_cv(est, grid, X_tr, y_tr, **kw)
        m = metrics(y_te, model.predict(X_te))
        abl[tag] = {"model": name, "cv_mse": float(cv_mse), **m,
                    "best_params": {k: str(v) for k, v in params.items()}}
        print(f"[abl] {tag:40s} cvMSE={cv_mse:8.2f} mean={m['rel_sq_err_mean']:.4f} RSE={m['RSE']:.3f}", flush=True)

    for name in ["GradientBoosting", "MLP", "SVR_RBF"]:
        est, grid = defs[name]
        run(f"{name} | no drug feature", name, est, grid, use_drug=False)
    est, grid = defs["SVR_RBF"]
    run("SVR_RBF | no standardisation", "SVR_RBF", est,
        {"m__C": [10, 100, 1000], "m__gamma": [1e-4, 3e-4, 1e-3, 3e-3], "m__epsilon": [1.0, 3.0]}, scale=False)
    run("SVR | linear kernel", "SVR", SVR(kernel="linear"),
        {"m__C": [0.01, 0.1, 1, 10], "m__epsilon": [1.0, 3.0, 5.0]})
    run("SVR | poly kernel (deg 2)", "SVR", SVR(kernel="poly", degree=2, coef0=1),
        {"m__C": [0.1, 1, 10, 100], "m__gamma": [0.003, 0.01, 0.03], "m__epsilon": [1.0, 3.0]})
    run("MLP | no L2 (alpha=1e-6)", "MLP",
        MLPRegressor(max_iter=3000, early_stopping=True, validation_fraction=0.15, n_iter_no_change=50,
                     random_state=SEED, alpha=1e-6),
        {"m__hidden_layer_sizes": [(32,), (64,), (64, 32)], "m__learning_rate_init": [1e-3, 1e-2]})
    run("GB | single tree depth 4 (no ensemble)", "DecisionTree",
        GradientBoostingRegressor(n_estimators=1, learning_rate=1.0, max_depth=4, random_state=SEED), {})
    for name in ["RandomForest", "SVR_RBF", "KernelRidge_RBF"]:
        est, grid = defs[name]
        grid_t = {k.replace("m__", "m__regressor__"): v for k, v in grid.items()}
        run(f"{name} | log(y) target", name,
            TransformedTargetRegressor(regressor=est, func=np.log, inverse_func=np.exp), grid_t)
    mean_pred = np.full_like(y_te, y_tr.mean())
    abl["Mean predictor (train mean)"] = {"model": "Dummy", **metrics(y_te, mean_pred)}
    tot_tr, tot_te = Xn_tr.sum(1, keepdims=True), Xn_te.sum(1, keepdims=True)
    lin = Pipeline([("s", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-3, 3, 25)))]).fit(tot_tr, y_tr)
    abl["Ridge on total score only"] = {"model": "Ridge", **metrics(y_te, lin.predict(tot_te))}
    gb_p = {k[3:]: v for k, v in best["GradientBoosting"].items()}
    rf_p = {k[3:]: v for k, v in best["RandomForest"].items()}

    # number-of-trees curves (fixed best params, varying size)
    curves = {"GB": [], "RF": []}
    for n in [1, 5, 10, 25, 50, 100, 200, 500, 1000]:
        g = Pipeline([("pre", preprocessor()), ("m", GradientBoostingRegressor(
            random_state=SEED, **{**gb_p, "n_estimators": n}))]).fit(X_tr, y_tr)
        r = Pipeline([("pre", preprocessor()), ("m", RandomForestRegressor(
            random_state=SEED, n_jobs=-1, **{**rf_p, "n_estimators": n}))]).fit(X_tr, y_tr)
        curves["GB"].append([n, metrics(y_te, g.predict(X_te))["RSE"]])
        curves["RF"].append([n, metrics(y_te, r.predict(X_te))["RSE"]])
    res["tree_curves"] = curves

    # feature importances from best RF (impurity based, numeric + one-hot drug)
    rf_best = Pipeline([("pre", preprocessor()), ("m", RandomForestRegressor(
        random_state=SEED, n_jobs=-1, **rf_p))]).fit(X_tr, y_tr)
    names = [f"x{i+1}" for i in range(N_NUM)] + [
        f"drug={c}" for c in rf_best.named_steps["pre"].named_transformers_["drug"].categories_[0]]
    imp = rf_best.named_steps["m"].feature_importances_
    res["rf_importance"] = sorted(zip(names, imp.tolist()), key=lambda t: -t[1])

    res["ablation"] = abl
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("saved", OUT / "results.json")


if __name__ == "__main__":
    sys.exit(main())
