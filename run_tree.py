import pandas as pd
from models.decision_tree import DecisionTree
from utils.train_test_split import train_test_split
from utils.metrics import accuracy

# Load data
data = pd.read_csv("data/tree_data.csv")

X = data[["Hours", "Attendance"]].values
y = data["Pass"].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_ratio=0.25)

# Train tree
model = DecisionTree(max_depth=3)
model.fit(X_train, y_train)

# Predict
preds = model.predict(X_test)

# Accuracy
acc = accuracy(y_test, preds)
print("Decision Tree Accuracy:", acc)

# Test on new student
new_student = [[6, 80]]  # hours, attendance
result = model.predict(new_student)
print("New Student Prediction (1=Pass,0=Fail):", result[0])
