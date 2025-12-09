import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from models.linear_regression import LinearRegressionScratch
from utils.train_test_split import train_test_split
from utils.metrics import mean_squared_error

# Load data
data = pd.read_csv("data/linear_data.csv")

X = data["Area"].values
y = data["Price"].values

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y)

# Train model
model = LinearRegressionScratch()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, predictions)
print("Mean Squared Error:", mse)

# Visualization
plt.scatter(X, y)
plt.plot(X, model.predict(X), label="Regression Line")
plt.legend()
plt.show()
