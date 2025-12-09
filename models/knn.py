import numpy as np
from collections import Counter

class KNN:
    def __init__(self, k=3, task="classification", distance_metric="euclidean", weights=None):
        """
        k: number of neighbors
        task: "classification" or "regression"
        distance_metric: "euclidean" or "manhattan"
        weights: None (uniform) or "distance" (weight by 1/d)
        """
        assert task in ("classification", "regression")
        assert distance_metric in ("euclidean", "manhattan")
        assert weights in (None, "distance")
        self.k = k
        self.task = task
        self.distance_metric = distance_metric
        self.weights = weights

    def fit(self, X, y):
        """
        Stores training data.
        X: array-like shape (n_samples, n_features) or (n_samples,) for single feature
        y: array-like shape (n_samples,)
        """
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.X_train = X
        self.y_train = np.array(y)

    def _compute_distances(self, X):
        """
        Compute pairwise distances between each row in X and each row in self.X_train.
        Returns: distances shape (n_test, n_train)
        """
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if self.distance_metric == "euclidean":
            # use broadcasting: (n_test, 1, f) - (1, n_train, f) -> square -> sum over f -> sqrt
            dists = np.sqrt(np.sum((X[:, None, :] - self.X_train[None, :, :]) ** 2, axis=2))
        else:  # manhattan
            dists = np.sum(np.abs(X[:, None, :] - self.X_train[None, :, :]), axis=2)

        return dists

    def predict(self, X):
        """
        Predict labels (classification) or values (regression) for X.
        """
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        dists = self._compute_distances(X)  # shape (n_test, n_train)
        n_test = dists.shape[0]
        preds = []

        for i in range(n_test):
            dist_row = dists[i]
            idx = np.argsort(dist_row)[:self.k]   # indices of k nearest

            neigh_labels = self.y_train[idx]
            neigh_dists = dist_row[idx]

            if self.task == "regression":
                if self.weights == "distance":
                    # avoid division by zero
                    weights = 1 / (neigh_dists + 1e-8)
                    pred = np.sum(weights * neigh_labels) / np.sum(weights)
                else:
                    pred = np.mean(neigh_labels)
                preds.append(pred)
            else:
                # classification
                if self.weights == "distance":
                    weights = 1 / (neigh_dists + 1e-8)
                    vote_counts = {}
                    for label, w in zip(neigh_labels, weights):
                        vote_counts[label] = vote_counts.get(label, 0.0) + w
                    # choose label with highest weighted vote; tie-breaker: smallest label
                    sorted_votes = sorted(vote_counts.items(), key=lambda x: (-x[1], x[0]))
                    preds.append(sorted_votes[0][0])
                else:
                    # uniform majority vote; tie-break: smallest label
                    most_common = Counter(neigh_labels).most_common()
                    # resolve ties: find max count, select smallest label among tied
                    max_count = most_common[0][1]
                    tied = [lab for lab, cnt in most_common if cnt == max_count]
                    pred = min(tied)
                    preds.append(pred)

        return np.array(preds)
