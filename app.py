from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load the best model
model = joblib.load("best_churn_model.pkl")

# Categorical and numeric columns
cat_cols = [
    'gender','Partner','Dependents','PhoneService','MultipleLines',
    'InternetService','OnlineSecurity','OnlineBackup','DeviceProtection',
    'TechSupport','StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod'
]
num_cols = ['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    probability = None

    if request.method == "POST":
        # Gather input values from form
        data = {}
        for col in cat_cols + num_cols:
            val = request.form.get(col)
            data[col] = val

        # Convert numeric columns to float/int
        for col in num_cols:
            if col in data:
                if col in ['SeniorCitizen','Tenure']:
                    data[col] = int(data[col])
                else:
                    data[col] = float(data[col])

        # Convert to DataFrame
        input_df = pd.DataFrame([data])

        # Predict
        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]  # Probability of churn

        probability = f"{prob*100:.2f}%"
        if pred == 1:
            result = "⚠️ Customer is likely to churn"
        else:
            result = "✅ Customer is NOT likely to churn"

    return render_template("index.html", result=result, probability=probability)

if __name__ == "__main__":
    app.run(debug=True)