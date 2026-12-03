# Algorithm: Logistic Regression

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import os


# STEP 1: Loading the Iris dataset

iris = load_iris()

# X contains the features (flower measurements)
# y contains the target labels (flower species)
X = iris.data
y = iris.target

print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names:", iris.feature_names)
print("Target names:", iris.target_names)

print("\nFirst flower measurements:", X[0])
print("First flower species:", iris.target_names[y[0]])

# STEP 2: Splitting the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# STEP 3: Training the model

model = LogisticRegression(max_iter=200)

model.fit(X_train, y_train)

print("Model trained successfully!")
# STEP 4: Making predictions

y_pred = model.predict(X_test)

print("\nActual vs Predicted:")

for i in range(10):
    actual = iris.target_names[y_test[i]]
    predicted = iris.target_names[y_pred[i]]

    print(f"Sample {i+1}: Actual = {actual}, Predicted = {predicted}")

# STEP 5: Evaluating the model

accuracy = accuracy_score(y_test, y_pred)

print(f"Test Accuracy: {accuracy:.2%}")

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

correct = sum(y_test == y_pred)
incorrect = len(y_test) - correct

print("\nCorrect predictions:", correct)
print("Incorrect predictions:", incorrect)

print("\nClass order:", iris.target_names)

print("\nSTEP 6: Saving the model")

# Save the trained model
joblib.dump(model, "model.joblib")

if os.path.exists("model.joblib"):
    print("Model successfully saved as model.joblib")
else:
    print("Error: Model file was not created!")

print("\nSTEP 7: Loading the saved model")

loaded_model = joblib.load("model.joblib")

loaded_predictions = loaded_model.predict(X_test)

loaded_accuracy = accuracy_score(
    y_test,
    loaded_predictions
)

print(f"Original Model Accuracy: {accuracy:.2%}")
print(f"Loaded Model Accuracy: {loaded_accuracy:.2%}")

if (y_pred == loaded_predictions).all():
    print("SUCCESS: Both models produce identical predictions!")
else:
    print("WARNING: Predictions are different!")

print("\nAll tasks completed successfully!")


# Check for overfitting and underfitting

train_accuracy = accuracy_score(
    y_train,
    model.predict(X_train)
)

test_accuracy = accuracy_score(
    y_test,
    model.predict(X_test)
)

print(f"\nTraining Accuracy: {train_accuracy:.2%}")
print(f"Testing Accuracy: {test_accuracy:.2%}")

print(f"Accuracy Gap: {train_accuracy - test_accuracy:.2%}")



import joblib

# Load the trained model
model = joblib.load("model.joblib")

print("\nMODEL:")
print(model)

print("\nPARAMETERS:")
print(model.get_params())

print("\nCLASSES:")
print(model.classes_)

print("\nCOEFFICIENTS:")
print(model.coef_)

print("\nINTERCEPT:")
print(model.intercept_)