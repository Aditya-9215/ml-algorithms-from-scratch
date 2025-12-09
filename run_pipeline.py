import pandas as pd
from utils.pipeline import Pipeline
from utils.scaler import StandardScaler
from models.knn import KNN
from utils.train_test_split import train_test_split
from utils.metrics import accuracy

# Load data
data = pd.read_csv("data/logistic_data.csv")

X = data[["Hours"]].values
y = data["Passed"].values

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y)

# Build pipeline
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNN(k=3, task="classification"))
])

# Train
pipe.fit(X_train, y_train)

# Predict
preds = pipe.predict(X_test)

# Accuracy
print("Pipeline Accuracy:", accuracy(y_test, preds))
