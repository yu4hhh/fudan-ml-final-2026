import ast
import json
import sys
import time

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.gaussian_process.kernels import ConstantKernel as Ck
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline

from run import CV, N_NUM, OUT, SEED, design, fit_cv, load, metrics, models, preprocessor

N_FEAT = N_NUM + 7


def pipe(est, **kw):
    return Pipeline([("pre", preprocessor(**kw)), ("m", est)])


def oof_mse(model, X, y):
    return float(np.mean((cross_val_predict(clone(model), X, y, cv=CV) - y) ** 2))


def gp(ard):
    ls = np.ones(N_FEAT) if ard else 1.0
    k = Ck(1.0, (1e-3, 1e3)) * RBF(ls, (1e-2, 1e3)) + WhiteKernel(1.0, (1e-3, 1e1))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=SEED)


def main():
    Xn_tr, d_tr, y_tr = load(0)
    Xn_te, d_te, y_te = load(1)
    X_tr, X_te = design(Xn_tr, d_tr), design(Xn_te, d_te)
    prev = json.loads((OUT / "results.json").read_text())
    res, fitted = {}, {}

    def report(name, model, cv_mse, **extra):
        m = metrics(y_te, model.predict(X_te))
        m.update(cv_mse=float(cv_mse), **extra)
        res[name] = m
        fitted[name] = model
        print(f"{name:28s} cvMSE={cv_mse:8.2f} mean={m['rel_sq_err_mean']:.4f} "
              f"var={m['rel_sq_err_var']:.5f} RSE={m['RSE']:.3f} {extra.get('best_params', '')}", flush=True)

    # 1. Robust boosting (Week 7: LAD_Boost, Huber)
    base = {"m__n_estimators": [200, 500, 1000], "m__learning_rate": [0.01, 0.05],
            "m__max_depth": [2, 3, 4], "m__subsample": [0.7]}
    for name, est, extra_grid in [
        ("LAD-Boost", GradientBoostingRegressor(loss="absolute_error", random_state=SEED), {}),
        ("Huber-Boost", GradientBoostingRegressor(loss="huber", random_state=SEED), {"m__alpha": [0.8, 0.9]}),
    ]:
        t = time.time()
        model, params, cv = fit_cv(est, {**base, **extra_grid}, X_tr, y_tr)
        report(name, model, cv, best_params={k: str(v) for k, v in params.items()}, seconds=round(time.time() - t, 1))

    # 2. Gaussian process regression (Lecture 5); hyperparameters by marginal likelihood on training folds
    names = [f"x{i+1}" for i in range(N_NUM)]
    for name, ard in [("GP-RBF", False), ("GP-ARD", True)]:
        t = time.time()
        model = pipe(gp(ard)).fit(X_tr, y_tr)
        cv = oof_mse(model, X_tr, y_tr)
        mu, sd = model.predict(X_te, return_std=True)
        cover = float(np.mean(np.abs(y_te - mu) <= 1.96 * sd))
        kern = model.named_steps["m"].kernel_
        extra = {"kernel": str(kern), "coverage95": cover, "mean_pred_sd": float(sd.mean()),
                 "log_marginal_likelihood": float(model.named_steps["m"].log_marginal_likelihood_value_),
                 "seconds": round(time.time() - t, 1)}
        if ard:
            drug_names = [f"drug={c}" for c in model.named_steps["pre"].named_transformers_["drug"].categories_[0]]
            ls = kern.k1.k2.length_scale
            extra["ard_relevance"] = sorted(zip(names + drug_names, ls.tolist()), key=lambda t: t[1])
        report(name, model, cv, **extra)
        print(f"   coverage95={cover:.3f} mean sd={sd.mean():.2f}  {kern}", flush=True)

    # 3. Lasso and filter feature selection (Lecture 3, lecture 4)
    model = pipe(LassoCV(cv=CV, n_alphas=100, max_iter=50000)).fit(X_tr, y_tr)
    drug_names = [f"drug={c}" for c in model.named_steps["pre"].named_transformers_["drug"].categories_[0]]
    coef = model.named_steps["m"].coef_
    sel = [(n, round(float(c), 3)) for n, c in zip(names + drug_names, coef) if abs(c) > 1e-8]
    report("Lasso", model, oof_mse(model, X_tr, y_tr), alpha=float(model.named_steps["m"].alpha_),
           n_selected=len(sel), selected=sorted(sel, key=lambda t: -abs(t[1])))
    print("   lasso selected", len(sel), sorted(sel, key=lambda t: -abs(t[1]))[:12], flush=True)

    kb = Pipeline([("pre", preprocessor()), ("sel", SelectKBest(f_regression)),
                   ("m", RidgeCV(alphas=np.logspace(-3, 3, 25)))])
    gs = GridSearchCV(kb, {"sel__k": [1, 2, 3, 5, 8, 10, 15, 20, 30, N_FEAT]}, cv=CV,
                      scoring="neg_mean_squared_error").fit(X_tr, y_tr)
    curve = [[int(k), float(-s)] for k, s in zip(gs.cv_results_["param_sel__k"], gs.cv_results_["mean_test_score"])]
    report("Filter(F-test)+Ridge", gs.best_estimator_, -gs.best_score_,
           best_params={"k": int(gs.best_params_["sel__k"])}, cv_curve=curve)
    print("   k curve", curve, flush=True)

    # 4. Ensemble selection (Week 7, Caruana et al. 2004) on out-of-fold predictions
    defs = models()
    for name in ["RandomForest", "GradientBoosting", "MLP", "SVR_RBF", "KernelRidge_RBF", "Ridge(linear baseline)"]:
        est, _ = defs[name]
        params = {k: ast.literal_eval(v) for k, v in prev["main"][name]["best_params"].items()}
        fitted[name] = pipe(est).set_params(**params).fit(X_tr, y_tr)
    pool = ["RandomForest", "GradientBoosting", "MLP", "SVR_RBF", "KernelRidge_RBF", "Ridge(linear baseline)",
            "LAD-Boost", "Huber-Boost", "GP-ARD", "Lasso"]
    t = time.time()
    P = np.column_stack([cross_val_predict(clone(fitted[n]), X_tr, y_tr, cv=CV) for n in pool])
    T = np.column_stack([fitted[n].predict(X_te) for n in pool])
    oof = {n: float(np.mean((P[:, j] - y_tr) ** 2)) for j, n in enumerate(pool)}
    print("   oof mse", {k: round(v, 1) for k, v in oof.items()}, flush=True)

    counts, cur, path = np.zeros(len(pool)), np.zeros(len(y_tr)), []
    for step in range(30):
        cand = [np.mean(((cur * step + P[:, j]) / (step + 1) - y_tr) ** 2) for j in range(len(pool))]
        j = int(np.argmin(cand))
        counts[j] += 1
        cur = (cur * step + P[:, j]) / (step + 1)
        path.append([pool[j], float(cand[j])])
    w = counts / counts.sum()

    class Fixed:
        def __init__(self, yhat):
            self.yhat = yhat

        def predict(self, X):
            return self.yhat

    weights = {n: float(v) for n, v in zip(pool, w) if v > 0}
    report("EnsembleSelection", Fixed(T @ w), float(np.mean((P @ w - y_tr) ** 2)),
           weights=weights, path=path, seconds=round(time.time() - t, 1))
    print("   weights", weights, flush=True)
    avg = np.ones(len(pool)) / len(pool)
    report("SimpleAverage(all 10)", Fixed(T @ avg), float(np.mean((P @ avg - y_tr) ** 2)))

    res["oof_mse"] = oof
    (OUT / "results_round2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("saved", OUT / "results_round2.json")


if __name__ == "__main__":
    sys.exit(main())
