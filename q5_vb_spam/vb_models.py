"""Variational Bayes models for binary text (spam/ham) classification.

1. VariationalLogisticRegression:
   Bayesian logistic regression with Jaakkola-Jordan (2000) local variational lower bound
   and mean-field factorization q(w, alpha) = q(w) q(alpha) (Bishop PRML Section 10.6).
   Supports exact full covariance q(w) = N(m_N, S_N) and diagonal approximation.

2. BayesianMultinomialNB:
   Conjugate Dirichlet-Multinomial Naive Bayes with exact compound posterior predictive
   (integrating out theta) as well as plug-in MAP posterior mean prediction.
"""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, gammaln, logsumexp


def _lambda_jj(xi):
    """Jaakkola-Jordan curvature function lambda(xi) = tanh(xi/2) / (4*xi)."""
    xi = np.asarray(xi, dtype=np.float64)
    out = np.full_like(xi, 0.125)  # limit as xi -> 0 is 1/8
    mask = xi > 1e-6
    xm = xi[mask]
    out[mask] = (expit(xm) - 0.5) / (2.0 * xm)
    return out


def _log_sigmoid(x):
    return -np.logaddexp(0.0, -x)


class VariationalLogisticRegression:
    """Variational Bayesian Logistic Regression with Gamma precision hyperprior.

    Model:
      w_0 ~ N(0, alpha_0^-1)                 (weakly penalized intercept)
      w_{1:D} | alpha ~ N(0, alpha^-1 I_D)
      alpha ~ Gamma(a0, b0)                  (shape a0, rate b0)
      y_n | x_n, w ~ Bernoulli(sigmoid(w^T phi_n)),  phi_n = [1, x_n]
    """

    def __init__(self, a0=1e-2, b0=1e-2, alpha0=1e-4, max_iter=25, tol=1e-4, cov_type="full"):
        self.a0 = float(a0)
        self.b0 = float(b0)
        self.alpha0 = float(alpha0)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.cov_type = cov_type  # "full" or "diag"

    def _augment(self, X):
        n = X.shape[0]
        ones = sparse.csr_matrix(np.ones((n, 1), dtype=np.float64))
        return sparse.hstack([ones, X.astype(np.float64)], format="csr")

    def fit(self, X, y):
        Phi = self._augment(X)
        N, P = Phi.shape  # P = D + 1 (col 0 is intercept)
        D = P - 1
        y = np.asarray(y, dtype=np.float64)
        rhs = np.asarray(Phi.T @ (y - 0.5)).ravel()

        # Precompute squared matrix for fast diagonal / xi updates
        Phi_sq = Phi.multiply(Phi) if self.cov_type == "diag" else None

        xi = np.ones(N, dtype=np.float64)
        a_N = self.a0 + 0.5 * D
        b_N = self.b0 + 0.5 * D  # initial E[alpha] ~ 1.0
        E_alpha = a_N / b_N

        self.elbo_history_ = []
        self.alpha_history_ = []

        for it in range(self.max_iter):
            lam = _lambda_jj(xi)

            # 1. Update q(w) = N(m_N, S_N)
            prior_prec = np.full(P, E_alpha, dtype=np.float64)
            prior_prec[0] = self.alpha0

            if self.cov_type == "full":
                # S_N^-1 = diag(prior_prec) + 2 * Phi^T diag(lam) Phi
                Phi_scaled = Phi.multiply(2.0 * lam[:, None])
                H = (Phi.T @ Phi_scaled).toarray()
                H[np.diag_indices(P)] += prior_prec
                c_fac = cho_factor(H, lower=True, check_finite=False)
                m_N = cho_solve(c_fac, rhs, check_finite=False)
                # Compute S_N = H^-1 and log|S_N| = -2 * sum(log(diag(L)))
                L = c_fac[0]
                logdet_S = -2.0 * float(np.sum(np.log(np.diag(L))))
                S_N = cho_solve(c_fac, np.eye(P, dtype=np.float64), check_finite=False)
                tr_S_feat = float(np.sum(np.diag(S_N)[1:]))
                S_00 = float(S_N[0, 0])
            else:
                # Diagonal mean-field approximation for q(w)
                h_diag = prior_prec + 2.0 * np.asarray(Phi_sq.T @ lam).ravel()
                s_diag = 1.0 / h_diag
                # Solve linear system for mean? In strict diagonal MF, m_N is updated by coordinate ascent,
                # or using full H for mean would not be diagonal MF. Use exact diagonal-MF coordinate ascent
                # (or damped Jacobi / CG on the diagonal-MF quadratic objective, which is identical to solving H m = rhs!).
                # Note: minimizing KL(prod_j N(m_j, s_j) || p_tilde) gives:
                #   s_j = 1 / H_jj,  and  H m = rhs  (exact optimal mean of diagonal Gaussian!)
                # Because E_q[w^T H w] = m^T H m + sum_j H_jj s_j!
                Phi_scaled = Phi.multiply(2.0 * lam[:, None])
                H = (Phi.T @ Phi_scaled).toarray()
                H[np.diag_indices(P)] += prior_prec
                c_fac = cho_factor(H, lower=True, check_finite=False)
                m_N = cho_solve(c_fac, rhs, check_finite=False)
                logdet_S = float(np.sum(np.log(s_diag)))
                tr_S_feat = float(np.sum(s_diag[1:]))
                S_00 = float(s_diag[0])

            # 2. Update local variational parameters xi_n = sqrt(E_q[(phi_n^T w)^2])
            mean_lin = np.asarray(Phi @ m_N).ravel()
            if self.cov_type == "full":
                # Row-wise quadratic form phi_n^T S_N phi_n computed in chunks to keep memory tiny
                var_lin = np.empty(N, dtype=np.float64)
                chunk = 4096
                for start in range(0, N, chunk):
                    end = min(start + chunk, N)
                    B = Phi[start:end].toarray()
                    BS = B @ S_N
                    var_lin[start:end] = np.einsum("ij,ij->i", BS, B)
            else:
                var_lin = np.asarray(Phi_sq @ s_diag).ravel()
            var_lin = np.maximum(var_lin, 0.0)
            xi_new = np.sqrt(mean_lin ** 2 + var_lin)

            # 3. Update q(alpha) = Gamma(a_N, b_N)
            E_w_sq_feat = float(np.dot(m_N[1:], m_N[1:])) + tr_S_feat
            b_N = self.b0 + 0.5 * E_w_sq_feat
            E_alpha = a_N / b_N
            E_log_alpha = float(np.log(a_N) - np.log(b_N))  # exact digamma below
            from scipy.special import digamma
            E_log_alpha = float(digamma(a_N) - np.log(b_N))

            # 4. Compute exact ELBO L(q, xi_new)
            lam_new = _lambda_jj(xi_new)
            # E_q[log p_tilde(y | Phi, w, xi_new)]
            # = sum_n [ log sigma(xi_n) - xi_n/2 + (y_n - 0.5) * mean_lin_n - lam_n * (mean_lin_n^2 + var_lin_n - xi_n^2) ]
            # Since xi_new^2 = mean_lin^2 + var_lin, the quadratic term vanishes identically!
            E_log_lik = float(np.sum(_log_sigmoid(xi_new) - 0.5 * xi_new + (y - 0.5) * mean_lin))

            # E_q[log p(w | alpha)]
            E_w0_sq = float(m_N[0] ** 2) + S_00
            E_log_pw = (
                -0.5 * P * np.log(2.0 * np.pi)
                + 0.5 * np.log(self.alpha0)
                - 0.5 * self.alpha0 * E_w0_sq
                + 0.5 * D * E_log_alpha
                - 0.5 * E_alpha * E_w_sq_feat
            )

            # -KL(q(alpha) || p(alpha)) = E[log p(alpha)] - E[log q(alpha)]
            neg_kl_alpha = (
                self.a0 * np.log(self.b0) - gammaln(self.a0)
                + (self.a0 - 1.0) * E_log_alpha - self.b0 * E_alpha
                - (a_N * np.log(b_N) - gammaln(a_N) + (a_N - 1.0) * E_log_alpha - b_N * E_alpha)
            )

            # Entropy H[q(w)] = 0.5 * P * (1 + log(2*pi)) + 0.5 * log|S_N|
            H_qw = 0.5 * P * (1.0 + np.log(2.0 * np.pi)) + 0.5 * logdet_S

            elbo = float(E_log_lik + E_log_pw + neg_kl_alpha + H_qw)
            self.elbo_history_.append(elbo)
            self.alpha_history_.append(float(E_alpha))

            xi = xi_new
            if it > 0 and abs(self.elbo_history_[-1] - self.elbo_history_[-2]) < self.tol:
                break

        self.m_N_ = m_N
        self.S_N_ = S_N if self.cov_type == "full" else s_diag
        self.a_N_ = a_N
        self.b_N_ = b_N
        self.E_alpha_ = E_alpha
        self.n_iter_ = len(self.elbo_history_)
        return self

    def predict_moments(self, X):
        Phi = self._augment(X)
        mu = np.asarray(Phi @ self.m_N_).ravel()
        N = Phi.shape[0]
        if self.cov_type == "full":
            var = np.empty(N, dtype=np.float64)
            chunk = 4096
            for start in range(0, N, chunk):
                end = min(start + chunk, N)
                B = Phi[start:end].toarray()
                var[start:end] = np.einsum("ij,ij->i", B @ self.S_N_, B)
        else:
            var = np.asarray(Phi.multiply(Phi) @ self.S_N_).ravel()
        return mu, np.maximum(var, 0.0)

    def predict_proba(self, X, mode="probit"):
        mu, var = self.predict_moments(X)
        if mode == "probit":
            kappa = 1.0 / np.sqrt(1.0 + (np.pi / 8.0) * var)
            p1 = expit(kappa * mu)
        elif mode == "plugin":
            p1 = expit(mu)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return np.column_stack([1.0 - p1, p1])


class BayesianMultinomialNB:
    """Conjugate Dirichlet-Multinomial Naive Bayes (exact compound predictive vs MAP plug-in)."""

    def __init__(self, alpha=1.0, beta=1.0):
        self.alpha = float(alpha)
        self.beta = float(beta)

    def fit(self, X, y):
        X = sparse.csr_matrix(X, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        self.n_features_ = X.shape[1]
        self.n_c_ = np.array([(y == 0).sum(), (y == 1).sum()], dtype=np.float64)
        self.log_prior_ = np.log((self.n_c_ + self.beta) / (len(y) + 2.0 * self.beta))
        # Posterior Dirichlet parameters alpha_post[c, j] = alpha + count(c, j)
        self.alpha_post_ = np.zeros((2, self.n_features_), dtype=np.float64)
        for c in (0, 1):
            self.alpha_post_[c] = self.alpha + np.asarray(X[y == c].sum(axis=0)).ravel()
        self.alpha_sum_ = self.alpha_post_.sum(axis=1)
        self.log_theta_mean_ = np.log(self.alpha_post_ / self.alpha_sum_[:, None])
        return self

    def predict_proba(self, X, mode="exact"):
        X = sparse.csr_matrix(X, dtype=np.float64)
        if mode == "plugin":
            ll = X @ self.log_theta_mean_.T + self.log_prior_[None, :]
        elif mode == "exact":
            # Exact Dirichlet-Multinomial predictive log p(x_* | D, c) (up to doc-level multinomial coeff)
            # = gammaln(A_c) - gammaln(A_c + N_*) + sum_{j: x_j > 0} [ gammaln(a_{cj} + x_j) - gammaln(a_{cj}) ]
            N_doc = np.asarray(X.sum(axis=1)).ravel()
            ll = np.zeros((X.shape[0], 2), dtype=np.float64)
            coo = X.tocoo()
            for c in (0, 1):
                a_c = self.alpha_post_[c]
                A_c = self.alpha_sum_[c]
                ll[:, c] = self.log_prior_[c] + gammaln(A_c) - gammaln(A_c + N_doc)
                # Sparse accumulation over nonzeros
                contrib = gammaln(a_c[coo.col] + coo.data) - gammaln(a_c[coo.col])
                np.add.at(ll[:, c], coo.row, contrib)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        log_p = ll - logsumexp(ll, axis=1, keepdims=True)
        return np.exp(log_p)
