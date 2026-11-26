import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# STEP 1: LOAD THE DATA
# ==========================================
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

print("--- STEP 1: DATA HEALTH CHECK (Missing Values Before Cleaning) ---")
print(train[["Age", "Fare", "Embarked"]].isnull().sum())

# ==========================================
# STEP 2: CLEAN MISSING DATA (Like Quality Control in EMS!)
# ==========================================
# Find the middle (median) age and fill empty Age cells
median_age = train["Age"].median()
train["Age"] = train["Age"].fillna(median_age)
test["Age"] = test["Age"].fillna(test["Age"].median())

# Fill 1 missing Fare in test data and 2 missing Embarked ports in train data
test["Fare"] = test["Fare"].fillna(test["Fare"].median())
train["Embarked"] = train["Embarked"].fillna("S")

print("\n--- Missing Values After Cleaning (Should all be 0) ---")
print(train[["Age", "Fare", "Embarked"]].isnull().sum())

# ==========================================
# STEP 3: CREATE NEW FEATURES (Basic Python Logic!)
# ==========================================
# Feature 1: Total Family Size (Siblings/Spouse + Parents/Children + Yourself)
train["FamilySize"] = train["SibSp"] + train["Parch"] + 1
test["FamilySize"] = test["SibSp"] + test["Parch"] + 1


# Feature 2: Simple Python function to label Age Groups
def get_age_group(age):
    if age < 13:
        return "Child"
    elif age < 20:
        return "Teenager"
    elif age < 60:
        return "Adult"
    else:
        return "Senior"


# Apply our simple function to every row in the Age column
train["AgeGroup"] = train["Age"].apply(get_age_group)
test["AgeGroup"] = test["Age"].apply(get_age_group)

# ==========================================
# STEP 4: BUSINESS INSIGHTS TABLE (Saved for Managers!)
# ==========================================
# Group data by Class and Gender to see exact survival percentages
report = train.groupby(["Pclass", "Sex"])["Survived"].mean() * 100
report = report.round(1).reset_index()
report.columns = ["Ticket_Class", "Gender", "Survival_Rate_Percent"]

print("\n--- STEP 4: BUSINESS SUMMARY REPORT ---")
print(report)

# Save this summary table as a separate CSV report
report.to_csv("business_summary_report.csv", index=False)

# ==========================================
# STEP 5: SAVE 2 CLEAN CHARTS AS IMAGES
# ==========================================
sns.set_theme(style="whitegrid")

# Chart 1: Survival by Ticket Class & Gender
plt.figure(figsize=(7, 4))
sns.barplot(x="Pclass", y="Survived", hue="Sex", data=train, palette="Set2")
plt.title("Survival Rate by Ticket Class and Gender")
plt.ylabel("Survival Rate (0 to 1)")
plt.xlabel("Ticket Class (1 = First, 2 = Second, 3 = Third)")
plt.savefig("chart1_class_gender.png", bbox_inches="tight")
plt.close()

# Chart 2: Survival by Your Custom AgeGroup Feature
plt.figure(figsize=(7, 4))
sns.barplot(
    x="AgeGroup",
    y="Survived",
    data=train,
    order=["Child", "Teenager", "Adult", "Senior"],
    palette="Blues_d",
)
plt.title("Survival Rate by Age Group")
plt.ylabel("Survival Rate (0 to 1)")
plt.savefig("chart2_age_groups.png", bbox_inches="tight")
plt.close()

# ==========================================
# STEP 6: PREDICT SURVIVAL (Machine Learning)
# ==========================================
# Convert text ('male'/'female') to numbers (0/1)
train["Sex"] = train["Sex"].map({"male": 0, "female": 1})
test["Sex"] = test["Sex"].map({"male": 0, "female": 1})

# Pick the columns the computer will learn from (including your new FamilySize!)
features = ["Pclass", "Sex", "Age", "Fare", "FamilySize"]

X_train = train[features]
y_train = train["Survived"]
X_test = test[features]

# Train the model and predict
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Save final Kaggle predictions
submission = pd.DataFrame(
    {"PassengerId": test["PassengerId"], "Survived": predictions}
)
submission.to_csv("final_predictions.csv", index=False)

print(
    "\nDONE! Check your folder for: 'business_summary_report.csv', 'final_predictions.csv', and 2 PNG charts."
)
