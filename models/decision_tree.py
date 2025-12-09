import numpy as np
from collections import Counter


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature        # feature index
        self.threshold = threshold    # split value
        self.left = left              # left child
        self.right = right            # right child
        self.value = value            # class label (for leaf)


class DecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    # --------------------------
    # Utility Functions
    # --------------------------

    def _gini(self, y):
        counts = Counter(y)
        impurity = 1.0
        total = len(y)
        for label in counts:
            p = counts[label] / total
            impurity -= p ** 2
        return impurity

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        best_gain = -1
        best_feature, best_threshold = None, None

        parent_gini = self._gini(y)

        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])
            for t in thresholds:
                left_idx = X[:, feature] <= t
                right_idx = X[:, feature] > t

                if sum(left_idx) == 0 or sum(right_idx) == 0:
                    continue

                y_left = y[left_idx]
                y_right = y[right_idx]

                gini_left = self._gini(y_left)
                gini_right = self._gini(y_right)

                w_left = len(y_left) / len(y)
                w_right = len(y_right) / len(y)

                gain = parent_gini - (w_left * gini_left + w_right * gini_right)

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = t

        return best_feature, best_threshold

    def _most_common_label(self, y):
        return Counter(y).most_common(1)[0][0]

    # --------------------------
    # Tree Building (Recursive)
    # --------------------------

    def _build_tree(self, X, y, depth):
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))

        if (depth >= self.max_depth or
            n_labels == 1 or
            n_samples < self.min_samples_split):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        feature, threshold = self._best_split(X, y)

        if feature is None:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        left_idx = X[:, feature] <= threshold
        right_idx = X[:, feature] > threshold

        left_child = self._build_tree(X[left_idx], y[left_idx], depth + 1)
        right_child = self._build_tree(X[right_idx], y[right_idx], depth + 1)

        return Node(feature, threshold, left_child, right_child)

    # --------------------------
    # Public API
    # --------------------------

    def fit(self, X, y):
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        y = np.array(y)
        self.root = self._build_tree(X, y, 0)

    def _traverse(self, x, node):
        if node.value is not None:
            return node.value

        if x[node.feature] <= node.threshold:
            return self._traverse(x, node.left)
        return self._traverse(x, node.right)

    def predict(self, X):
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return np.array([self._traverse(x, self.root) for x in X])
