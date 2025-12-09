import pandas as pd
from models.random_forest import RandomForest
from utils.train_test_split import train_test_split
from utils.metrics import accuracy

# Load data
data = pd.read_csv("data/tree_data.csv")

X = data[["Hours", "Attendance"]].values
y = data["Pass"].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_ratio=0.25)

# Train Random Forest
model = RandomForest(
    n_estimators=10,
    max_depth=4,
    min_samples_split=2,
    max_features=1
)

model.fit(X_train, y_train)

# Predict
preds = model.predict(X_test)

# Accuracy
acc = accuracy(y_test, preds)
print("Random Forest Accuracy:", acc)

# Test on new student
new_student = [[6, 80]]
result = model.predict(new_student)
print("New Student Prediction (1=Pass,0=Fail):", result[0])
