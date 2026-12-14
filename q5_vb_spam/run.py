"""Q5: Variational Bayes for Enron-Spam classification.

Runs:
  1. Main in-domain experiment (stratified 80/20 split of all 33,716 Enron1-Enron6 emails)
  2. Cross-mailbox Leave-One-Mailbox-Out (LOMO) generalization across Enron1-Enron6
  3. Predictive uncertainty & selective prediction analysis using VB variance sigma_*
  4. Ablations: vocabulary size D, Gamma prior (a0, b0), feature representation, probit vs plug-in
"""

import json
import os
import sys
import tarfile
import time
import urllib.request
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB

from vb_models import BayesianMultinomialNB, VariationalLogisticRegression

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
DATA_DIR = HERE.parent.parent / "data" / "enron-spam"
AUEB_BASE = "https://www2.aueb.gr/users/ion/data/enron-spam/preprocessed"
SEED = 0


def ensure_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(1, 7):
        p = DATA_DIR / f"enron{i}.tar.gz"
        if not p.exists():
            url = f"{AUEB_BASE}/enron{i}.tar.gz"
            print(f"Downloading {url} -> {p}", flush=True)
            urllib.request.urlretrieve(url, p)


def load_enron():
    ensure_data()
    texts, labels, mailboxes = [], [], []
    summary = {}
    for i in range(1, 7):
        p = DATA_DIR / f"enron{i}.tar.gz"
        n_ham, n_spam = 0, 0
        with tarfile.open(p, "r:gz") as tf:
            members = sorted(
                [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".txt")],
                key=lambda m: m.name,
            )
            for m in members:
                if "/ham/" in m.name:
                    y = 0
                    n_ham += 1
                elif "/spam/" in m.name:
                    y = 1
                    n_spam += 1
                else:
                    continue
                raw = tf.extractfile(m).read()
                texts.append(raw.decode("latin-1", errors="ignore"))
                labels.append(y)
                mailboxes.append(f"enron{i}")
        summary[f"enron{i}"] = {"ham": n_ham, "spam": n_spam, "total": n_ham + n_spam}
    return texts, np.array(labels, dtype=int), np.array(mailboxes), summary


def expected_calibration_error(y_true, p1, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    bin_stats = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p1 >= lo) & (p1 <= hi if hi == 1.0 else p1 < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(p1[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
            bin_stats.append({"lo": float(lo), "hi": float(hi), "count": cnt, "emp_pos": acc, "mean_pred": conf})
        else:
            bin_stats.append({"lo": float(lo), "hi": float(hi), "count": 0, "emp_pos": None, "mean_pred": None})
    return float(ece), bin_stats


def eval_probs(y_true, p1):
    p1 = np.clip(np.asarray(p1, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    yhat = (p1 >= 0.5).astype(int)
    ece, bins = expected_calibration_error(y_true, p1, n_bins=10)
    return {
        "accuracy": float(accuracy_score(y_true, yhat)),
        "precision": float(precision_score(y_true, yhat)),
        "recall": float(recall_score(y_true, yhat)),
        "f1": float(f1_score(y_true, yhat)),
        "roc_auc": float(roc_auc_score(y_true, p1)),
        "log_loss": float(log_loss(y_true, p1)),
        "brier": float(brier_score_loss(y_true, p1)),
        "ece": ece,
        "cal_bins": bins,
    }


def make_tfidf(max_features=1000):
    return TfidfVectorizer(
        max_features=max_features,
        sublinear_tf=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        min_df=5,
    )


def make_counts(max_features=1000, binary=False):
    return CountVectorizer(
        max_features=max_features,
        binary=binary,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        min_df=5,
    )


def main():
    OUT.mkdir(exist_ok=True)
    t_start = time.time()
    texts, y, mailboxes, corpus_summary = load_enron()
    print(f"Loaded {len(texts)} emails (ham={(y == 0).sum()}, spam={(y == 1).sum()}) in {time.time() - t_start:.1f}s", flush=True)

    res = {"corpus_summary": corpus_summary, "main": {}, "lomo": {}, "uncertainty": {}, "ablation": {}}

    # =========================================================================
    # 1. Main In-Domain Experiment (Stratified 80/20 split, D=1000)
    # =========================================================================
    idx = np.arange(len(texts))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    tr_texts = [texts[i] for i in tr_idx]
    te_texts = [texts[i] for i in te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    vec_tfidf = make_tfidf(max_features=1000)
    X_tr = vec_tfidf.fit_transform(tr_texts)
    X_te = vec_tfidf.transform(te_texts)

    vec_cnt = make_counts(max_features=1000, binary=False)
    C_tr = vec_cnt.fit_transform(tr_texts)
    C_te = vec_cnt.transform(te_texts)

    print("\n=== 1. Main In-Domain Split (80/20, D=1000) ===", flush=True)

    # 1a. VB-LR (Full Covariance, Probit predictive)
    t0 = time.time()
    vb_full = VariationalLogisticRegression(a0=1e-2, b0=1e-2, max_iter=25, tol=1e-3, cov_type="full").fit(X_tr, y_tr)
    p_vb_probit = vb_full.predict_proba(X_te, mode="probit")[:, 1]
    p_vb_plugin = vb_full.predict_proba(X_te, mode="plugin")[:, 1]
    m_full = eval_probs(y_te, p_vb_probit)
    m_full.update(
        seconds=round(time.time() - t0, 2),
        n_iter=vb_full.n_iter_,
        E_alpha=float(vb_full.E_alpha_),
        elbo_history=vb_full.elbo_history_,
        alpha_history=vb_full.alpha_history_,
    )
    res["main"]["VB-LR (Full, Probit)"] = m_full
    print(
        f"VB-LR (Full, Probit)  Acc={m_full['accuracy']:.4f} F1={m_full['f1']:.4f} "
        f"AUC={m_full['roc_auc']:.5f} LL={m_full['log_loss']:.4f} Brier={m_full['brier']:.4f} "
        f"ECE={m_full['ece']:.4f} E[a]={m_full['E_alpha']:.4f} ({m_full['n_iter']} it, {m_full['seconds']}s)",
        flush=True,
    )

    m_plugin = eval_probs(y_te, p_vb_plugin)
    m_plugin.update(seconds=m_full["seconds"], E_alpha=m_full["E_alpha"])
    res["main"]["VB-LR (Full, Plug-in)"] = m_plugin
    print(
        f"VB-LR (Full, Plug-in) Acc={m_plugin['accuracy']:.4f} F1={m_plugin['f1']:.4f} "
        f"AUC={m_plugin['roc_auc']:.5f} LL={m_plugin['log_loss']:.4f} Brier={m_plugin['brier']:.4f} "
        f"ECE={m_plugin['ece']:.4f}",
        flush=True,
    )

    # 1b. VB-LR (Diagonal Covariance, Probit predictive)
    t0 = time.time()
    vb_diag = VariationalLogisticRegression(a0=1e-2, b0=1e-2, max_iter=25, tol=1e-3, cov_type="diag").fit(X_tr, y_tr)
    p_vb_diag = vb_diag.predict_proba(X_te, mode="probit")[:, 1]
    m_diag = eval_probs(y_te, p_vb_diag)
    m_diag.update(seconds=round(time.time() - t0, 2), n_iter=vb_diag.n_iter_, E_alpha=float(vb_diag.E_alpha_))
    res["main"]["VB-LR (Diag, Probit)"] = m_diag
    print(
        f"VB-LR (Diag, Probit)  Acc={m_diag['accuracy']:.4f} F1={m_diag['f1']:.4f} "
        f"AUC={m_diag['roc_auc']:.5f} LL={m_diag['log_loss']:.4f} Brier={m_diag['brier']:.4f} "
        f"ECE={m_diag['ece']:.4f} E[a]={m_diag['E_alpha']:.4f} ({m_diag['n_iter']} it, {m_diag['seconds']}s)",
        flush=True,
    )

    # 1c. Bayesian Multinomial NB (Exact Dirichlet-Multinomial predictive)
    t0 = time.time()
    bnb = BayesianMultinomialNB(alpha=1.0, beta=1.0).fit(C_tr, y_tr)
    p_bnb = bnb.predict_proba(C_te, mode="exact")[:, 1]
    m_bnb = eval_probs(y_te, p_bnb)
    m_bnb.update(seconds=round(time.time() - t0, 2))
    res["main"]["Bayesian MNB (Exact)"] = m_bnb
    print(
        f"Bayesian MNB (Exact)  Acc={m_bnb['accuracy']:.4f} F1={m_bnb['f1']:.4f} "
        f"AUC={m_bnb['roc_auc']:.5f} LL={m_bnb['log_loss']:.4f} Brier={m_bnb['brier']:.4f} "
        f"ECE={m_bnb['ece']:.4f} ({m_bnb['seconds']}s)",
        flush=True,
    )

    # 1d. Frequentist MultinomialNB (Laplace)
    t0 = time.time()
    mnb = MultinomialNB(alpha=1.0).fit(C_tr, y_tr)
    p_mnb = mnb.predict_proba(C_te)[:, 1]
    m_mnb = eval_probs(y_te, p_mnb)
    m_mnb.update(seconds=round(time.time() - t0, 2))
    res["main"]["MultinomialNB (MAP)"] = m_mnb
    print(
        f"MultinomialNB (MAP)   Acc={m_mnb['accuracy']:.4f} F1={m_mnb['f1']:.4f} "
        f"AUC={m_mnb['roc_auc']:.5f} LL={m_mnb['log_loss']:.4f} Brier={m_mnb['brier']:.4f} "
        f"ECE={m_mnb['ece']:.4f} ({m_mnb['seconds']}s)",
        flush=True,
    )

    # 1e. Frequentist L2 Logistic Regression (5-fold CV for C on training set only)
    t0 = time.time()
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    gs_lr = GridSearchCV(
        LogisticRegression(max_iter=1000, solver="lbfgs"),
        {"C": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]},
        cv=cv5,
        scoring="neg_log_loss",
        n_jobs=-1,
    ).fit(X_tr, y_tr)
    p_lr = gs_lr.predict_proba(X_te)[:, 1]
    m_lr = eval_probs(y_te, p_lr)
    m_lr.update(seconds=round(time.time() - t0, 2), best_C=float(gs_lr.best_params_["C"]))
    res["main"]["L2-LogReg (5-fold CV)"] = m_lr
    print(
        f"L2-LogReg (CV C={m_lr['best_C']:4.1f}) Acc={m_lr['accuracy']:.4f} F1={m_lr['f1']:.4f} "
        f"AUC={m_lr['roc_auc']:.5f} LL={m_lr['log_loss']:.4f} Brier={m_lr['brier']:.4f} "
        f"ECE={m_lr['ece']:.4f} ({m_lr['seconds']}s)",
        flush=True,
    )

    # Top discriminative words with posterior mean & std
    vocab = vec_tfidf.get_feature_names_out()
    w_mean = vb_full.m_N_[1:]
    w_std = np.sqrt(np.diag(vb_full.S_N_)[1:])
    top_spam_idx = np.argsort(-w_mean)[:10]
    top_ham_idx = np.argsort(w_mean)[:10]
    res["top_tokens"] = {
        "spam": [[str(vocab[j]), round(float(w_mean[j]), 3), round(float(w_std[j]), 3)] for j in top_spam_idx],
        "ham": [[str(vocab[j]), round(float(w_mean[j]), 3), round(float(w_std[j]), 3)] for j in top_ham_idx],
    }

    # =========================================================================
    # 2. Uncertainty & Selective Prediction Analysis (on Test Set)
    # =========================================================================
    mu_te, var_te = vb_full.predict_moments(X_te)
    sd_te = np.sqrt(var_te)
    err_te = ((p_vb_probit >= 0.5).astype(int) != y_te).astype(float)
    # Quartiles of predictive standard deviation sd_te
    qs = np.quantile(sd_te, [0.0, 0.25, 0.5, 0.75, 1.0])
    q_stats = []
    for k in range(4):
        mask = (sd_te >= qs[k]) & (sd_te <= qs[k + 1] if k == 3 else sd_te < qs[k + 1])
        q_stats.append({
            "quartile": f"Q{k+1}",
            "sd_range": [round(float(qs[k]), 3), round(float(qs[k + 1]), 3)],
            "count": int(mask.sum()),
            "error_rate": float(err_te[mask].mean()),
            "mean_log_loss": float(log_loss(y_te[mask], np.clip(p_vb_probit[mask], 1e-12, 1 - 1e-12))),
        })
    # Selective prediction curve: sort by predictive entropy (and by sd_te)
    p_clip = np.clip(p_vb_probit, 1e-12, 1.0 - 1e-12)
    ent_te = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
    order_ent = np.argsort(ent_te)
    order_sd = np.argsort(sd_te)
    coverages = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0]
    sel_curve = []
    for cov in coverages:
        k = max(1, int(round(cov * len(y_te))))
        sel_curve.append({
            "coverage": cov,
            "err_by_entropy": float(err_te[order_ent[:k]].mean()),
            "err_by_sd": float(err_te[order_sd[:k]].mean()),
        })
    res["uncertainty"] = {"sd_quartiles": q_stats, "selective_curve": sel_curve}
    print("\n=== 2. Predictive Uncertainty (VB-LR Full) ===", flush=True)
    for row in q_stats:
        print(f"  {row['quartile']} sd={row['sd_range']} err={row['error_rate']:.4f} LL={row['mean_log_loss']:.4f}")

    # =========================================================================
    # 3. Cross-Mailbox Leave-One-Mailbox-Out (LOMO) Generalization
    # =========================================================================
    print("\n=== 3. Cross-Mailbox LOMO Generalization (Enron1..Enron6) ===", flush=True)
    for i in range(1, 7):
        mb = f"enron{i}"
        te_m = mailboxes == mb
        tr_m = ~te_m
        tr_t = [texts[k] for k in np.where(tr_m)[0]]
        te_t = [texts[k] for k in np.where(te_m)[0]]
        yt_tr, yt_te = y[tr_m], y[te_m]

        v_tf = make_tfidf(max_features=1000)
        Xt_tr, Xt_te = v_tf.fit_transform(tr_t), v_tf.transform(te_t)
        v_ct = make_counts(max_features=1000, binary=False)
        Ct_tr, Ct_te = v_ct.fit_transform(tr_t), v_ct.transform(te_t)

        vb_m = VariationalLogisticRegression(a0=1e-2, b0=1e-2, max_iter=25, tol=1e-3, cov_type="full").fit(Xt_tr, yt_tr)
        m_vb = eval_probs(yt_te, vb_m.predict_proba(Xt_te, mode="probit")[:, 1])
        m_vb.pop("cal_bins")
        m_vb["E_alpha"] = float(vb_m.E_alpha_)

        bnb_m = BayesianMultinomialNB(alpha=1.0, beta=1.0).fit(Ct_tr, yt_tr)
        m_b = eval_probs(yt_te, bnb_m.predict_proba(Ct_te, mode="exact")[:, 1])
        m_b.pop("cal_bins")

        lr_m = LogisticRegression(C=m_lr["best_C"], max_iter=1000, solver="lbfgs").fit(Xt_tr, yt_tr)
        m_l = eval_probs(yt_te, lr_m.predict_proba(Xt_te)[:, 1])
        m_l.pop("cal_bins")

        res["lomo"][mb] = {"VB-LR": m_vb, "Bayesian-MNB": m_b, "L2-LogReg": m_l}
        print(
            f"  Hold-out {mb}: VB-LR F1={m_vb['f1']:.4f} LL={m_vb['log_loss']:.4f} ECE={m_vb['ece']:.4f} | "
            f"L2-LR F1={m_l['f1']:.4f} LL={m_l['log_loss']:.4f} ECE={m_l['ece']:.4f} | "
            f"B-MNB F1={m_b['f1']:.4f} LL={m_b['log_loss']:.4f}",
            flush=True,
        )

    # =========================================================================
    # 4. Ablation Studies (on same 80/20 split)
    # =========================================================================
    print("\n=== 4. Ablations ===", flush=True)
    # 4a. Vocabulary size D
    abl_vocab = []
    for D in [200, 500, 1000, 1500]:
        t0 = time.time()
        v = make_tfidf(max_features=D)
        Xa, Xb = v.fit_transform(tr_texts), v.transform(te_texts)
        mdl = VariationalLogisticRegression(a0=1e-2, b0=1e-2, max_iter=25, tol=1e-3, cov_type="full").fit(Xa, y_tr)
        mm = eval_probs(y_te, mdl.predict_proba(Xb, mode="probit")[:, 1])
        mm.pop("cal_bins")
        mm.update(D=D, E_alpha=float(mdl.E_alpha_), seconds=round(time.time() - t0, 2))
        abl_vocab.append(mm)
        print(f"  [vocab D={D:4d}] Acc={mm['accuracy']:.4f} F1={mm['f1']:.4f} LL={mm['log_loss']:.4f} E[a]={mm['E_alpha']:.4f} ({mm['seconds']}s)", flush=True)
    res["ablation"]["vocab_size"] = abl_vocab

    # 4b. Prior sensitivity (a0, b0)
    abl_prior = []
    for a0, b0 in [(1e-4, 1e-4), (1e-2, 1e-2), (1.0, 1.0), (10.0, 10.0)]:
        mdl = VariationalLogisticRegression(a0=a0, b0=b0, max_iter=25, tol=1e-3, cov_type="full").fit(X_tr, y_tr)
        mm = eval_probs(y_te, mdl.predict_proba(X_te, mode="probit")[:, 1])
        mm.pop("cal_bins")
        mm.update(a0=a0, b0=b0, E_alpha=float(mdl.E_alpha_))
        abl_prior.append(mm)
        print(f"  [prior ({a0}, {b0})] Acc={mm['accuracy']:.4f} F1={mm['f1']:.4f} LL={mm['log_loss']:.4f} E[a]={mm['E_alpha']:.4f}", flush=True)
    res["ablation"]["prior_sensitivity"] = abl_prior

    # 4c. Feature representation (Binary BoW vs TF vs TF-IDF, D=1000)
    abl_feat = []
    for tag, vec in [
        ("Binary BoW", make_counts(max_features=1000, binary=True)),
        ("Raw TF", make_counts(max_features=1000, binary=False)),
        ("Sublinear TF-IDF", make_tfidf(max_features=1000)),
    ]:
        Xa, Xb = vec.fit_transform(tr_texts), vec.transform(te_texts)
        mdl = VariationalLogisticRegression(a0=1e-2, b0=1e-2, max_iter=25, tol=1e-3, cov_type="full").fit(Xa, y_tr)
        mm = eval_probs(y_te, mdl.predict_proba(Xb, mode="probit")[:, 1])
        mm.pop("cal_bins")
        mm.update(feature=tag, E_alpha=float(mdl.E_alpha_))
        abl_feat.append(mm)
        print(f"  [feat {tag:16s}] Acc={mm['accuracy']:.4f} F1={mm['f1']:.4f} LL={mm['log_loss']:.4f} ECE={mm['ece']:.4f} E[a]={mm['E_alpha']:.4f}", flush=True)
    res["ablation"]["features"] = abl_feat

    out_path = OUT / "results.json"
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"\nSaved {out_path} (total {time.time() - t_start:.1f}s)")


if __name__ == "__main__":
    sys.exit(main())
