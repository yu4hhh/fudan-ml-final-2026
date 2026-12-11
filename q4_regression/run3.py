import json
import sys

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from run import CV, N_NUM, OUT, design, load, metrics

KS = [1, 2, 3, 4, 5, 8, 10, 15, 20, 30]


def num_only():
    return ColumnTransformer([("num", StandardScaler(), list(range(N_NUM)))], remainder="drop")


def main():
    Xn_tr, d_tr, y_tr = load(0)
    Xn_te, d_te, y_te = load(1)
    X_tr, X_te = design(Xn_tr, d_tr), design(Xn_te, d_te)
    res = {}

    # PCA on the 30 standardised items only (drug carries ~no signal); fitted inside each CV fold
    for name, est, grid in [
        ("PCR(Ridge)", RidgeCV(alphas=np.logspace(-3, 3, 25)), {}),
        ("PCA+SVR_RBF", SVR(kernel="rbf"),
         {"m__C": [10, 100, 1000], "m__gamma": [0.01, 0.03, 0.1, 0.3], "m__epsilon": [1.0, 3.0]}),
    ]:
        p = Pipeline([("pre", num_only()), ("pca", PCA(random_state=0)), ("m", est)])
        gs = GridSearchCV(p, {"pca__n_components": KS, **grid}, cv=CV,
                          scoring="neg_mean_squared_error", n_jobs=-1).fit(X_tr, y_tr)
        m = metrics(y_te, gs.predict(X_te))
        cvr = gs.cv_results_
        curve = {}
        for k, s in zip(cvr["param_pca__n_components"], cvr["mean_test_score"]):
            curve[int(k)] = max(curve.get(int(k), -1e9), float(s))
        m.update(cv_mse=-float(gs.best_score_), best_params={k: str(v) for k, v in gs.best_params_.items()},
                 cv_curve=[[k, -v] for k, v in sorted(curve.items())])
        res[name] = m
        print(f"{name:14s} cvMSE={m['cv_mse']:.1f} mean={m['rel_sq_err_mean']:.4f} "
              f"var={m['rel_sq_err_var']:.5f} RSE={m['RSE']:.3f} {gs.best_params_}", flush=True)
        print("   curve", [[k, round(v, 1)] for k, v in m["cv_curve"]], flush=True)

    # fixed-k PCR test results (for discussion only, not used for selection)
    fixed = {}
    for k in KS:
        p = Pipeline([("pre", num_only()), ("pca", PCA(k, random_state=0)),
                      ("m", RidgeCV(alphas=np.logspace(-3, 3, 25)))]).fit(X_tr, y_tr)
        fixed[k] = metrics(y_te, p.predict(X_te))["RSE"]
    res["PCR_test_RSE_by_k"] = fixed
    print("   test RSE by k", {k: round(v, 3) for k, v in fixed.items()})

    sc = StandardScaler().fit(Xn_tr)
    pca = PCA(random_state=0).fit(sc.transform(Xn_tr))
    v1 = pca.components_[0] * np.sign(pca.components_[0].sum())
    pc1_tr = sc.transform(Xn_tr) @ v1
    pc1_te = sc.transform(Xn_te) @ v1
    res["pca"] = {
        "explained_ratio": pca.explained_variance_ratio_.tolist(),
        "pc1_loadings": v1.tolist(),
        "pc1_loading_min_max": [float(v1.min()), float(v1.max())],
        "cos_pc1_equal_weights": float(v1.sum() / np.sqrt(len(v1))),
        "corr_pc1_total_train": float(np.corrcoef(pc1_tr, Xn_tr.sum(1))[0, 1]),
        "corr_pc1_y_train": float(np.corrcoef(pc1_tr, y_tr)[0, 1]),
        "corr_pc1_y_test": float(np.corrcoef(pc1_te, y_te)[0, 1]),
        "corr_pcj_y_train": [float(np.corrcoef(sc.transform(Xn_tr) @ c, y_tr)[0, 1]) for c in pca.components_[:10]],
    }
    print(json.dumps({k: v for k, v in res["pca"].items() if k != "pc1_loadings"}, indent=1)[:1500])
    (OUT / "results_pca.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
