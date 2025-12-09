import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from models.logistic_regression import LogisticRegressionScratch
from utils.train_test_split import train_test_split
from utils.metrics import accuracy, precision_recall_f1

# load data
data = pd.read_csv("data/logistic_data.csv")
X = data["Hours"].values
y = data["Passed"].values

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_ratio=0.25)

# train
model = LogisticRegressionScratch(lr=0.1, epochs=2000, verbose=True)
model.fit(X_train, y_train)

# predict
y_prob = model.predict_proba(X_test)
y_pred = model.predict(X_test)

# metrics
acc = accuracy(y_test, y_pred)
prec, rec, f1 = precision_recall_f1(y_test, y_pred)
print(f"Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")

# Plot data + sigmoid curve (1D case)
X_all = np.linspace(min(X) - 1, max(X) + 1, 300)
y_all_prob = model.predict_proba(X_all)

plt.scatter(X, y, label="data")
plt.plot(X_all, y_all_prob, label="sigmoid(prob)", linewidth=2)
# decision boundary vertical line where prob ~ 0.5
# solve w*x + b = 0 -> x = -b/w (works for single feature)
if model.w.size == 1 and model.w[0] != 0:
    db_x = -model.b / model.w[0]
    plt.axvline(db_x, linestyle='--', label=f"decision boundary (x={db_x:.2f})")

plt.xlabel("Hours")
plt.ylabel("Probability / Label")
plt.legend()
plt.show()
