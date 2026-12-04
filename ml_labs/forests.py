from numbers import Integral, Real

import numpy as np

from ml_labs.trees import CART


class RandomForest:
    def __init__(self, task, n_estimators, *, max_features="sqrt", max_depth=None,
                 min_samples_leaf=1, max_samples=1.0, random_state=None):
        if not isinstance(n_estimators, Integral) or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if not isinstance(max_samples, Real) or not 0 < max_samples <= 1:
            raise ValueError("max_samples must be a fraction in (0, 1]")
        self.task = task
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        X = CART._matrix(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or len(X) == 0 or X.shape[1] == 0:
            raise ValueError("X and y must have matching nonempty samples and at least one feature")

        rng = np.random.default_rng(self.random_state)
        sample_size = max(1, round(self.max_samples * len(y)))
        trees = []
        for _ in range(self.n_estimators):
            indices = rng.integers(len(y), size=sample_size)
            tree = CART(
                self.task,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(rng.integers(2**32)),
            )
            trees.append(tree.fit(X[indices], y[indices]))

        if self.task == "classification":
            self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self.trees_ = trees
        return self

    def _prediction_matrix(self, X):
        if not hasattr(self, "trees_"):
            raise ValueError("fit must be called before prediction")
        X = CART._matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of features as the training set")
        return X

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("Probabilities are only available for classification")
        X = self._prediction_matrix(X)
        probabilities = np.zeros((len(X), self.classes_.size))
        for tree in self.trees_:
            columns = np.searchsorted(self.classes_, tree.classes_)
            probabilities[:, columns] += tree.predict_proba(X)
        return probabilities / len(self.trees_)

    def predict(self, X):
        if self.task == "classification":
            probabilities = self.predict_proba(X)
            return self.classes_[probabilities.argmax(axis=1)]

        X = self._prediction_matrix(X)
        predictions = np.zeros(len(X))
        for tree in self.trees_:
            predictions += tree.predict(X)
        return predictions / len(self.trees_)
