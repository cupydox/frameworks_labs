from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy import sparse


@dataclass(slots=True)
class _Node:
    prediction: int | float
    feature: int | None = None
    threshold: float = 0.0
    left: _Node | None = None
    right: _Node | None = None
    probabilities: np.ndarray | None = None
    leaf_id: int = -1


class CART:
    def __init__(self, task, max_depth=None, min_samples_leaf=1,
                 max_features=None, random_state=None):
        if task not in {"classification", "regression"}:
            raise ValueError("task must be classification or regression")
        if max_depth is not None and (
            not isinstance(max_depth, (int, np.integer)) or max_depth < 1
        ):
            raise ValueError("max_depth must be None or a positive integer")
        if not isinstance(min_samples_leaf, (int, np.integer)) or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        self.task = task
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    @staticmethod
    def _matrix(X):
        if sparse.issparse(X):
            X = X.astype(np.float32, copy=False).toarray()
        else:
            X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError("X must be a two-dimensional matrix of finite values")
        return X

    def _feature_limit(self, n_features):
        limit = self.max_features
        if limit is None:
            return n_features
        if isinstance(limit, str) and limit == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if isinstance(limit, Integral):
            if 1 <= limit <= n_features:
                return int(limit)
        elif isinstance(limit, Real) and 0 < limit <= 1:
            return max(1, int(limit * n_features))
        raise ValueError("max_features must be None, 'sqrt', a valid count, or a fraction in (0, 1]")

    def _best_split(self, X, targets, rng):
        n = len(X)
        leaf = self.min_samples_leaf
        best = None
        best_score = -np.inf
        varying = np.flatnonzero(X.min(axis=0) < X.max(axis=0))
        if rng is not None:
            varying = rng.permutation(varying)
        for considered, feature in enumerate(varying):
            if rng is not None and considered >= self.max_features_ and best is not None:
                break
            order = np.argsort(X[:, feature], kind="stable")
            values = X[order, feature]
            cuts = np.flatnonzero(values[:-1] < values[1:]) + 1
            cuts = cuts[(cuts >= leaf) & (cuts <= n - leaf)]
            if cuts.size == 0:
                continue

            prefix = np.cumsum(targets[order], axis=0)
            left = prefix[cuts - 1]
            right = prefix[-1] - left
            if self.task == "classification":
                left = np.square(left).sum(axis=1)
                right = np.square(right).sum(axis=1)
            else:
                left = np.square(left)
                right = np.square(right)
            scores = left / cuts + right / (n - cuts)
            winner = int(scores.argmax())
            score = scores[winner]
            if score > best_score:
                cut = cuts[winner]
                threshold = (float(values[cut - 1]) + float(values[cut])) / 2
                best = int(feature), threshold
                best_score = score
        return best

    def fit(self, X, y):
        X = self._matrix(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or len(X) == 0 or X.shape[1] == 0:
            raise ValueError("X and y must have matching nonempty samples and at least one feature")

        self.max_features_ = self._feature_limit(X.shape[1])
        rng = None if self.max_features is None else np.random.default_rng(self.random_state)
        if self.task == "classification":
            self.classes_, targets = np.unique(y, return_inverse=True)
            one_hot = np.eye(self.classes_.size, dtype=np.int8)[targets]
        else:
            targets = y.astype(np.float64)
            if not np.isfinite(targets).all():
                raise ValueError("Regression targets must be finite")

        self.n_features_in_ = X.shape[1]
        self.root_ = _Node(0)
        self.depth_ = 0
        self.n_leaves_ = 0
        pending = [(self.root_, np.arange(len(X)), 0)]
        while pending:
            node, indices, depth = pending.pop()
            labels = targets[indices]
            pure = np.all(labels == labels[0])
            if self.task == "classification":
                counts = np.bincount(labels, minlength=self.classes_.size)
                node.prediction = int(counts.argmax())
                node.probabilities = counts / len(labels)
                split_targets = one_hot[indices]
            else:
                node.prediction = float(labels.mean())
                split_targets = labels - node.prediction

            self.depth_ = max(self.depth_, depth)
            if (pure or len(indices) < 2 * self.min_samples_leaf
                    or (self.max_depth is not None and depth >= self.max_depth)):
                node.leaf_id = self.n_leaves_
                self.n_leaves_ += 1
                continue

            split = self._best_split(X[indices], split_targets, rng)
            if split is None:
                node.leaf_id = self.n_leaves_
                self.n_leaves_ += 1
                continue

            node.feature, node.threshold = split
            goes_left = X[indices, node.feature].astype(np.float64) <= node.threshold
            node.left, node.right = _Node(0), _Node(0)
            pending.append((node.right, indices[~goes_left], depth + 1))
            pending.append((node.left, indices[goes_left], depth + 1))
        return self

    def _leaves(self, X):
        if not hasattr(self, "root_"):
            raise ValueError("fit must be called before prediction")
        X = self._matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of features as the training set")

        for row in X:
            node = self.root_
            while node.feature is not None:
                node = node.left if float(row[node.feature]) <= node.threshold else node.right
            yield node

    def apply(self, X):
        return np.fromiter((node.leaf_id for node in self._leaves(X)), dtype=np.intp)

    def predict(self, X):
        dtype = np.intp if self.task == "classification" else np.float64
        predictions = np.fromiter((node.prediction for node in self._leaves(X)), dtype=dtype)
        return self.classes_[predictions] if self.task == "classification" else predictions

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("Probabilities are only available for classification")
        probabilities = [node.probabilities for node in self._leaves(X)]
        return np.asarray(probabilities, dtype=np.float64).reshape(-1, self.classes_.size)
