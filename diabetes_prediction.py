import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("diabetes.csv")

# -----------------------------------
# FEATURE ENGINEERING (NEW FEATURES)
# -----------------------------------

# BMI Category
def bmi_category(bmi):
    if bmi < 18.5:
        return 0
    elif bmi < 25:
        return 1
    elif bmi < 30:
        return 2
    else:
        return 3

data["BMI_Category"] = data["BMI"].apply(bmi_category)

# Glucose Risk Level
def glucose_risk(glucose):
    if glucose < 100:
        return 0      # Normal
    elif glucose < 126:
        return 1      # Pre-diabetic
    else:
        return 2      # Diabetic

data["Glucose_Risk"] = data["Glucose"].apply(glucose_risk)

# Age Group
def age_group(age):
    if age < 30:
        return 0
    elif age < 45:
        return 1
    elif age < 60:
        return 2
    else:
        return 3

data["Age_Group"] = data["Age"].apply(age_group)

# Insulin Presence
data["Insulin_Present"] = data["Insulin"].apply(lambda x: 0 if x == 0 else 1)

# Blood Pressure Risk
data["BP_Risk"] = data["BloodPressure"].apply(lambda x: 1 if x > 80 else 0)

# Combined Risk Score
data["Risk_Score"] = (
    data["Glucose"] * 0.4 +
    data["BMI"] * 0.3 +
    data["Age"] * 0.2 +
    data["BloodPressure"] * 0.1
)

# -----------------------------------
# Feature Selection
# -----------------------------------
features = [
    "Glucose", "BMI", "Age", "BloodPressure", "Insulin",
    "BMI_Category", "Glucose_Risk", "Age_Group",
    "Insulin_Present", "BP_Risk", "Risk_Score"
]

X = data[features]
y = data["Outcome"]

# -----------------------------------
# Train-Test Split
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------
# Feature Scaling
# -----------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------------
# Models
# -----------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# -----------------------------------
# Evaluation Function
# -----------------------------------
def evaluate_model(name, y_test, y_pred):
    print(f"\n{name}")
    print("-" * 30)
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall   :", recall_score(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# -----------------------------------
# Train & Evaluate Models
# -----------------------------------
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    evaluate_model(name, y_test, predictions)
