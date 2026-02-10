from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd
import pickle
from sklearn.datasets import load_iris
from sklearn.naive_bayes import GaussianNB

X, y = load_iris(return_X_y=True)

model = GaussianNB()
model.fit(X, y)

with open("iris_naive_bayes.pkl", "wb") as f:
    pickle.dump(model, f)

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Create DataFrame (optional, for inspection)
df = pd.DataFrame(X, columns=iris.feature_names)
df["species"] = y
print(df.head())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=200, random_state=42))
])

# Train model
pipeline.fit(X_train, y_train)

# Predictions
y_pred = pipeline.predict(X_test)

# Evaluation
print(f"\nAccuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model + metadata together
model_data = {
    "model": pipeline,
    "feature_names": iris.feature_names,
    "target_names": iris.target_names
}

with open("iris_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

print("\nModel saved successfully.")

# Load and test
with open("iris_model.pkl", "rb") as f:
    loaded_data = pickle.load(f)

loaded_model = loaded_data["model"]

sample = [[5.1, 3.5, 1.4, 0.2]]
prediction = loaded_model.predict(sample)

print(f"\nSample Prediction: {loaded_data['target_names'][prediction[0]]}")

