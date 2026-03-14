# Customer Churn Prediction Using Machine Learning

Predicting customer churn is crucial for businesses to retain customers and reduce revenue loss. This project demonstrates how supervised machine learning can be applied to predict customer churn in the telecom industry.

---

## 📌 Project Overview

The goal of this project is to build a machine learning system that predicts whether a customer will churn based on their service usage data. The workflow includes:

1. Loading and exploring the dataset.
2. Cleaning and preprocessing data.
3. Identifying categorical and numerical features.
4. Building machine learning pipelines.
5. Training multiple supervised learning models.
6. Evaluating model performance.
7. Selecting the best-performing model.
8. Saving the trained model.
9. Deploying a Flask web application for user-friendly predictions.

---

## 🛠️ Tools and Technologies

- **Programming Language:** Python  
- **Libraries:** Pandas, NumPy, Seaborn, Matplotlib, Scikit-learn, Joblib  
- **Frameworks:** Flask  
- **Frontend:** HTML, CSS  

---

## 🔹 Steps in the Project

### 1️⃣ Data Exploration
- Load the dataset from Kaggle.
- Check for null values, duplicates, and data types.
- Visualize correlations and distributions.

### 2️⃣ Data Preprocessing
- Convert `TotalCharges` to numeric.
- Encode categorical variables using OneHotEncoder.
- Standardize numeric features.

### 3️⃣ Model Training (`train_model.py`)
- Train **Logistic Regression** and **Random Forest** models.
- Evaluate performance using classification metrics and ROC AUC.
- Select and save the best model.

### 4️⃣ Deployment (`app.py`)
- Create a Flask web app for predictions.
- Input customer data through a user-friendly HTML form.
- Display churn prediction and probability.

### 5️⃣ Web Interface (`index.html`)
- Responsive and interactive UI.
- Users can enter customer information to receive predictions.

---


## 💡 Key Learnings
- Supervised learning can effectively predict customer churn using historical data.
- Data preprocessing and feature engineering are critical to model performance.
- Deploying a machine learning model with Flask provides an interactive and practical tool for end-users.

---
