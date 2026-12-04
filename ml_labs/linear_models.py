import numpy as np
from scipy import sparse
from scipy.optimize import minimize


class SoftmaxRegression:
    def __init__(self, C=1.0, max_iter=2_000, tol=1e-7):
        if not np.isfinite(C) or C <= 0:
            raise ValueError("C must be positive and finite")
        self.C = C
        self.max_iter = max_iter
        self.tol = tol

    @staticmethod
    def _loss_gradient(parameters, X, encoded, l2):
        n_samples, n_features = X.shape
        weights = parameters.reshape(n_features + 1, -1)
        coefficients, intercept = weights[:-1], weights[-1]
        logits = X @ coefficients + intercept
        logits -= logits.max(axis=1, keepdims=True)

        exponentials = np.exp(logits)
        denominator = exponentials.sum(axis=1, keepdims=True)
        rows = np.arange(n_samples)
        loss = (np.log(denominator.ravel()) - logits[rows, encoded]).mean()
        loss += (l2 / 2) * np.square(coefficients).sum()

        residual = exponentials / denominator
        residual[rows, encoded] -= 1
        residual /= n_samples
        gradient = np.empty_like(weights)
        gradient[:-1] = X.T @ residual + l2 * coefficients
        gradient[-1] = residual.sum(axis=0)
        return float(loss), gradient.ravel()

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y must contain the same nonzero number of samples")

        classes, encoded = np.unique(y, return_inverse=True)
        if classes.size < 2:
            raise ValueError("At least two classes are required")
        regularization = 1.0 / (self.C * len(y))
        start = np.zeros((X.shape[1] + 1) * classes.size)
        result = minimize(
            self._loss_gradient,
            start,
            args=(X, encoded, regularization),
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": self.max_iter,
                "gtol": self.tol,
                "ftol": 64 * np.finfo(float).eps,
            },
        )

        params = result.x.reshape(X.shape[1] + 1, classes.size)
        self.classes_ = classes
        self.coef_ = params[:-1].T
        self.intercept_ = params[-1]
        self.n_iter_ = result.nit
        self.converged_ = result.success
        return self

    def _logits(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("fit must be called before prediction")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.coef_.shape[1]:
            raise ValueError("X must have the same number of features as the training set")
        return X @ self.coef_.T + self.intercept_

    def predict_proba(self, X):
        logits = self._logits(X)
        values = np.exp(logits - logits.max(axis=1, keepdims=True))
        return values / values.sum(axis=1, keepdims=True)

    def predict(self, X):
        logits = self._logits(X)
        return self.classes_[logits.argmax(axis=1)]


class LinearLeastSquares:
    def __init__(self, alpha=0.0):
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be nonnegative and finite")
        self.alpha = alpha

    def fit(self, X, y):
        X = X.astype(np.float64) if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.size or y.size == 0:
            raise ValueError("X and y must contain the same nonzero number of samples")

        X_mean = np.asarray(X.mean(axis=0)).ravel()
        y_mean = y.mean()
        centered_y = y - y_mean
        if sparse.issparse(X):
            gram = (X.T @ X).toarray() - y.size * np.outer(X_mean, X_mean)
            rhs = np.asarray(X.T @ centered_y).ravel()
        else:
            centered_X = X - X_mean
            if self.alpha == 0:
                self.coef_ = np.linalg.lstsq(centered_X, centered_y, rcond=None)[0]
                self.intercept_ = float(y_mean - X_mean @ self.coef_)
                return self
            gram = centered_X.T @ centered_X
            rhs = centered_X.T @ centered_y

        if self.alpha > 0:
            gram.flat[:: gram.shape[0] + 1] += self.alpha
            self.coef_ = np.linalg.solve(gram, rhs)
        else:
            self.coef_ = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        self.intercept_ = float(y_mean - X_mean @ self.coef_)
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("fit must be called before prediction")
        X = X if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.coef_.size:
            raise ValueError("X must have the same number of features as the training set")
        return np.asarray(X @ self.coef_).ravel() + self.intercept_
