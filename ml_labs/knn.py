import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist


class KNearestNeighbors:
    def __init__(self, task, n_neighbors=5, weights="uniform", batch_size=128):
        if task not in {"classification", "regression"}:
            raise ValueError("task must be classification or regression")
        if weights not in {"uniform", "distance"}:
            raise ValueError("weights must be uniform or distance")
        if not isinstance(n_neighbors, (int, np.integer)) or n_neighbors < 1:
            raise ValueError("n_neighbors must be a positive integer")
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        self.task = task
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.batch_size = batch_size

    @staticmethod
    def _matrix(X):
        if sparse.issparse(X):
            return sparse.csr_matrix(X, dtype=np.float64)
        return np.asarray(X, dtype=np.float64)

    def fit(self, X, y):
        X = self._matrix(X)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.size:
            raise ValueError("X and y must contain the same number of samples")
        if self.n_neighbors > y.size:
            raise ValueError("n_neighbors cannot exceed the number of training samples")

        self.X_train_ = X
        if sparse.issparse(X):
            self.train_squared_norms_ = np.asarray(X.multiply(X).sum(axis=1)).ravel()
        if self.task == "classification":
            self.classes_, self.y_train_ = np.unique(y, return_inverse=True)
        else:
            self.y_train_ = y.astype(np.float64)
        return self

    def _squared_distances(self, batch):
        if sparse.issparse(self.X_train_):
            squared_norms = np.asarray(batch.multiply(batch).sum(axis=1)).ravel()
            dot_products = (batch @ self.X_train_.T).toarray()
            squared_distances = squared_norms[:, None] + self.train_squared_norms_
            squared_distances -= 2 * dot_products
            return np.maximum(squared_distances, 0, out=squared_distances)
        return cdist(batch, self.X_train_, metric="sqeuclidean")

    def _closest(self, distances):
        k = self.n_neighbors
        chosen = np.argpartition(distances, kth=k - 1, axis=1)[:, :k].copy()
        selected = np.take_along_axis(distances, chosen, axis=1)
        cutoff = selected.max(axis=1)
        boundary_count = (distances == cutoff[:, None]).sum(axis=1)
        included_count = (selected == cutoff[:, None]).sum(axis=1)

        for row in np.flatnonzero(boundary_count > included_count):
            nearer = np.flatnonzero(distances[row] < cutoff[row])
            tied = np.flatnonzero(distances[row] == cutoff[row])
            chosen[row] = np.concatenate([nearer, tied[: k - nearer.size]])

        squared = np.take_along_axis(distances, chosen, axis=1)
        order = np.lexsort((chosen, squared), axis=1)
        return (
            np.take_along_axis(chosen, order, axis=1),
            np.sqrt(np.take_along_axis(squared, order, axis=1)),
        )

    def _weights(self, distances):
        if self.weights == "uniform":
            return np.ones_like(distances)

        zero = distances == 0
        weights = np.divide(1, distances, out=np.zeros_like(distances), where=~zero)
        exact = zero.any(axis=1)
        weights[exact] = zero[exact]
        return weights

    def predict(self, X):
        if not hasattr(self, "X_train_"):
            raise ValueError("fit must be called before predict")
        X = self._matrix(X)
        if X.ndim != 2 or X.shape[1] != self.X_train_.shape[1]:
            raise ValueError("X must have the same number of features as the training set")
        if sparse.issparse(self.X_train_):
            X = sparse.csr_matrix(X)
        elif sparse.issparse(X):
            X = X.toarray()

        dtype = self.classes_.dtype if self.task == "classification" else np.float64
        predictions = np.empty(X.shape[0], dtype=dtype)
        for start in range(0, X.shape[0], self.batch_size):
            end = start + self.batch_size
            indices, distances = self._closest(self._squared_distances(X[start:end]))
            targets = self.y_train_[indices]
            weights = self._weights(distances)

            if self.task == "classification":
                votes = np.zeros((indices.shape[0], self.classes_.size))
                rows = np.arange(indices.shape[0])[:, None]
                np.add.at(votes, (rows, targets), weights)
                predictions[start:end] = self.classes_[votes.argmax(axis=1)]
            else:
                predictions[start:end] = np.average(targets, weights=weights, axis=1)

        return predictions
