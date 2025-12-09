import numpy as np

class LogisticRegressionScratch:
    def __init__(self, lr=0.1, epochs=1000, verbose=False):
        self.lr = lr
        self.epochs = epochs
        self.verbose = verbose

    def _sigmoid(self, z):
        # stable sigmoid
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        """
        X: numpy array, shape (n_samples, n_features) or (n_samples,) for single feature
        y: numpy array, shape (n_samples,)
        """
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for epoch in range(self.epochs):
            z = X.dot(self.w) + self.b            # (n_samples,)
            y_pred = self._sigmoid(z)             # (n_samples,)

            # gradients
            error = y_pred - y                    # (n_samples,)
            dw = (1 / n_samples) * (X.T.dot(error))  # (n_features,)
            db = (1 / n_samples) * np.sum(error)     # scalar

            # update
            self.w -= self.lr * dw
            self.b -= self.lr * db

            if self.verbose and (epoch % (self.epochs // 10 or 1) == 0):
                loss = self._bce_loss(y, y_pred)
                print(f"Epoch {epoch}/{self.epochs} - loss: {loss:.4f}")

    def _bce_loss(self, y_true, y_pred):
        # clip for numerical stability
        eps = 1e-12
        y_pred = np.clip(y_pred, eps, 1 - eps)
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss

    def predict_proba(self, X):
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        z = X.dot(self.w) + self.b
        return self._sigmoid(z)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
