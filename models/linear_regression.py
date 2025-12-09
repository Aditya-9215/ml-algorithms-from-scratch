import numpy as np

class LinearRegressionScratch:

    def __init__(self, learning_rate=0.0000001, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs

    def fit(self, X, y):
        self.w = 0
        self.b = 0
        n = len(X)

        for _ in range(self.epochs):
            y_pred = self.w * X + self.b

            dw = (-2 / n) * np.sum(X * (y - y_pred))
            db = (-2 / n) * np.sum(y - y_pred)

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        return self.w * X + self.b
