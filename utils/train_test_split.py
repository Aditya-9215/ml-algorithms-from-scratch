import numpy as np

def train_test_split(X, y, test_ratio=0.2):
    n = len(X)
    test_size = int(n * test_ratio)

    indices = np.random.permutation(n)

    test_idx = indices[:test_size]
    train_idx = indices[test_size:]

    X_train = X[train_idx]
    X_test = X[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    return X_train, X_test, y_train, y_test
