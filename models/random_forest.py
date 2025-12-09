import numpy as np
from collections import Counter
from models.decision_tree import DecisionTree


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=5, min_samples_split=2, max_features=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []

    # ------------------------
    # Bootstrapping
    # ------------------------

    def _bootstrap_sample(self, X, y):
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, n_samples, replace=True)
        return X[indices], y[indices]

    # ------------------------
    # Training
    # ------------------------

    def fit(self, X, y):
        self.trees = []
        X = np.array(X)
        y = np.array(y)

        n_features = X.shape[1]

        if self.max_features is None:
            self.max_features = int(np.sqrt(n_features))  # standard RF heuristic

        for _ in range(self.n_estimators):
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split
            )

            X_sample, y_sample = self._bootstrap_sample(X, y)

            # Feature Subsampling
            feature_indices = np.random.choice(n_features, self.max_features, replace=False)
            X_sample_sub = X_sample[:, feature_indices]

            tree.fit(X_sample_sub, y_sample)
            self.trees.append((tree, feature_indices))

    # ------------------------
    # Prediction (Voting)
    # ------------------------

    def predict(self, X):
        X = np.array(X)
        tree_preds = []

        for tree, feat_idx in self.trees:
            preds = tree.predict(X[:, feat_idx])
            tree_preds.append(preds)

        tree_preds = np.array(tree_preds).T

        final_preds = []
        for sample_preds in tree_preds:
            vote = Counter(sample_preds).most_common(1)[0][0]
            final_preds.append(vote)

        return np.array(final_preds)
