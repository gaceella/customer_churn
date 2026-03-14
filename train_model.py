# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# 1️ Load dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 2️ Convert TotalCharges to numeric and drop invalid rows
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

# 3️ Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"].map({"Yes":1, "No":0})  # 0/1 encoding

# 4️ Define column types
cat_cols = [
    'gender','Partner','Dependents','PhoneService','MultipleLines',
    'InternetService','OnlineSecurity','OnlineBackup','DeviceProtection',
    'TechSupport','StreamingTV','StreamingMovies','Contract',
    'PaperlessBilling','PaymentMethod'
]
num_cols = ['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']

print("Categorical columns:", cat_cols)
print("Numeric columns:", num_cols)

# 5️ Preprocessing pipeline
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", StandardScaler(), num_cols)
])

# 6️ Train-test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 7️ Logistic Regression Pipeline
log_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
])
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)
y_prob_log = log_model.predict_proba(X_test)[:,1]

print("\n🔹 Logistic Regression Metrics:")
print(classification_report(y_test, y_pred_log))
roc_log = roc_auc_score(y_test, y_prob_log)
print("ROC AUC:", roc_log)

# 8️ Random Forest Pipeline
rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300, random_state=42, class_weight="balanced"
    ))
])
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:,1]

print("\n🔹 Random Forest Metrics:")
print(classification_report(y_test, y_pred_rf))
roc_rf = roc_auc_score(y_test, y_prob_rf)
print("ROC AUC:", roc_rf)

# 9️ Select the best model based on ROC AUC
if roc_rf >= roc_log:
    best_model = rf_model
    print("\n✅ Random Forest selected as the best model!")
else:
    best_model = log_model
    print("\n✅ Logistic Regression selected as the best model!")

# 10️ Save the best model
joblib.dump(best_model, "best_churn_model.pkl")
print("✅ Best model saved as 'best_churn_model.pkl'")