"""Fold-local persistent homology of distinct profile neighbourhoods."""
import numpy as np
from ripser import ripser
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted


class LocalTopology(TransformerMixin, BaseEstimator):
    def __init__(self, neighbors=20):
        self.neighbors = neighbors

    def fit(self, X, y=None):
        X = check_array(X)
        if not isinstance(self.neighbors, int) or self.neighbors < 3:
            raise ValueError("neighbors must be an integer of at least 3")
        self.reference_ = np.unique(X, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    @staticmethod
    def summarize(diagram):
        lifetimes = diagram[:, 1] - diagram[:, 0]
        finite = lifetimes[np.isfinite(lifetimes) & (lifetimes > 0)]
        if not len(finite):
            return [0., 0., 0., 0.]
        return [float(len(finite)), float(finite.mean()), float(finite.max()), float(finite.std())]

    def transform(self, X):
        check_is_fitted(self, "reference_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Input feature dimension changed.")
        cache, results = {}, []
        k = min(self.neighbors, len(self.reference_))
        for query in X:
            distance = np.sum((self.reference_ - query) ** 2, axis=1)
            key = tuple(sorted(np.argsort(distance, kind="stable")[:k]))
            if key not in cache:
                diagrams = ripser(self.reference_[list(key)], maxdim=1)["dgms"] if k >= 3 else [np.empty((0, 2))] * 2
                cache[key] = [v for diagram in diagrams for v in self.summarize(diagram)]
            results.append(cache[key])
        return np.asarray(results, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"H{dim}_{stat}" for dim in (0, 1)
                           for stat in ("count", "mean_lifetime", "max_lifetime", "std_lifetime")])
