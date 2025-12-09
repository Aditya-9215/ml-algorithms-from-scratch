import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from models.knn import KNN
from utils.train_test_split import train_test_split
from utils.metrics import accuracy, mean_absolute_error

# ---------------------------------
# ✅ CLASSIFICATION (1D) - From CSV
# ---------------------------------

data = pd.read_csv("data/logistic_data.csv")
X = data["Hours"].values
y = data["Passed"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_ratio=0.25)

model = KNN(k=3, task="classification", distance_metric="euclidean")
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Classification (1D) Accuracy:", accuracy(y_test, y_pred))

# Visualization
plt.scatter(X_train, y_train, label="train", marker="o")
plt.scatter(X_test, y_test, label="test", marker="x")
plt.scatter(X_test, y_pred, label="predictions", marker="s", edgecolors="r", facecolors="none")
plt.xlabel("Hours")
plt.ylabel("Label")
plt.title("KNN Classification (1D)")
plt.legend()
plt.show()


# ---------------------------------
# ✅ REGRESSION (2D) - FROM SCRATCH
# ---------------------------------

np.random.seed(42)

X_reg = np.random.rand(200, 2) * 10
y_reg = 5 * X_reg[:, 0] + 3 * X_reg[:, 1] + np.random.randn(200) * 2

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_ratio=0.25)

model_r = KNN(k=5, task="regression", distance_metric="euclidean", weights="distance")
model_r.fit(X_train_r, y_train_r)
y_pred_r = model_r.predict(X_test_r)

print("Regression (2D) MAE:", mean_absolute_error(y_test_r, y_pred_r))
