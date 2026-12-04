from numbers import Integral, Real

import numpy as np

from ml_labs.trees import CART


class GradientBoosting:
    def __init__(self, task, n_estimators, *, learning_rate=0.1, max_depth=3,
                 min_samples_leaf=1, max_features=None, subsample=1.0, random_state=None):
        if task not in {"classification", "regression"}:
            raise ValueError("task must be classification or regression")
        if not isinstance(n_estimators, Integral) or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if not isinstance(learning_rate, Real) or not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not isinstance(subsample, Real) or not 0 < subsample <= 1:
            raise ValueError("subsample must be a fraction in (0, 1]")
        self.task = task
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.subsample = subsample
        self.random_state = random_state

    @staticmethod
    def _softmax(scores):
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def _fit_tree(self, X, residual, rng):
        tree = CART(
            "regression", max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features, random_state=int(rng.integers(2**32)),
        )
        return tree.fit(X, residual)

    def fit(self, X, y):
        X = CART._matrix(X)
        y = np.asarray(y)
        n = len(X)
        if y.ndim != 1 or len(y) != n or n == 0 or X.shape[1] == 0:
            raise ValueError("X and y must have matching nonempty samples and at least one feature")

        rng = np.random.default_rng(self.random_state)
        sample_size = max(1, int(self.subsample * n))
        all_rows = np.arange(n)
        stages = []
        if self.task == "classification":
            classes, encoded = np.unique(y, return_inverse=True)
            n_classes = classes.size
            if n_classes < 2:
                raise ValueError("At least two classes are required")
            logits = np.log(np.bincount(encoded) / n)
            initial = logits - logits.mean()
            scores = np.tile(initial, (n, 1))
            targets = np.eye(n_classes)[encoded]
        else:
            targets = y.astype(np.float64)
            if not np.isfinite(targets).all():
                raise ValueError("Regression targets must be finite")
            initial = float(targets.mean())
            scores = np.full(n, initial)

        for _ in range(self.n_estimators):
            rows = (all_rows if sample_size == n
                    else rng.choice(n, size=sample_size, replace=False))
            in_bag = X if sample_size == n else X[rows]
            if self.task == "regression":
                residual = targets - scores
                tree = self._fit_tree(in_bag, residual[rows], rng)
                scores += self.learning_rate * tree.predict(X)
                stages.append(tree)
                continue

            probabilities = self._softmax(scores)
            residuals = targets - probabilities
            stage = []
            for column in range(n_classes):
                residual = residuals[rows, column]
                probability = probabilities[rows, column]
                tree = self._fit_tree(in_bag, residual, rng)
                leaves = tree.apply(X)
                leaf_sample = leaves[rows]
                gradient = np.bincount(leaf_sample, weights=residual, minlength=tree.n_leaves_)
                hessian = np.bincount(
                    leaf_sample, weights=probability * (1 - probability), minlength=tree.n_leaves_,
                )
                values = np.divide(gradient, hessian, out=np.zeros_like(gradient),
                                   where=hessian > 1e-12)
                values *= (n_classes - 1) / n_classes
                scores[:, column] += self.learning_rate * values[leaves]
                stage.append((tree, values))
            stages.append(stage)

        if self.task == "classification":
            self.classes_ = classes
        self.initial_ = initial
        self.stages_ = stages
        self.n_features_in_ = X.shape[1]
        return self

    def _raw_predictions(self, X):
        if not hasattr(self, "stages_"):
            raise ValueError("fit must be called before prediction")
        X = CART._matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of features as the training set")

        if self.task == "regression":
            scores = np.full(len(X), self.initial_)
            for tree in self.stages_:
                scores += self.learning_rate * tree.predict(X)
            return scores

        scores = np.tile(self.initial_, (len(X), 1))
        for stage in self.stages_:
            for column, (tree, values) in enumerate(stage):
                scores[:, column] += self.learning_rate * values[tree.apply(X)]
        return scores

    def predict(self, X):
        predictions = self._raw_predictions(X)
        return self.classes_[predictions.argmax(axis=1)] if self.task == "classification" else predictions

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("Probabilities are only available for classification")
        return self._softmax(self._raw_predictions(X))
