import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

st.set_page_config(page_title="Employee Attrition Predictor", layout="wide")
st.title("Employee Attrition Predictive Modeling")
st.markdown("Predict employee turnover using **Decision Trees** and **Random Forests** trained on 14,999 HR records.")

# 1. Load & preprocess data
@st.cache_data
def load_data():
    path = "data/employee_data.csv" if os.path.exists("data/employee_data.csv") else "employee_data.csv"
    df = pd.read_csv(path).dropna()
    df["department"] = df["department"].astype(str)
    df["salary"] = df["salary"].astype(str)
    return df

@st.cache_resource
def train_models(df):
    df_encoded = pd.get_dummies(df, columns=["department", "salary"], drop_first=False)
    X = df_encoded.drop("quit", axis=1)
    y = df_encoded["quit"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    dt = DecisionTreeClassifier(max_depth=6, random_state=42)
    dt.fit(X_train, y_train)

    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)

    metrics = {
        "Decision Tree": {
            "model": dt,
            "train_acc": accuracy_score(y_train, dt.predict(X_train)),
            "val_acc": accuracy_score(y_val, dt.predict(X_val)),
            "roc_auc": roc_auc_score(y_val, dt.predict_proba(X_val)[:, 1]),
        },
        "Random Forest": {
            "model": rf,
            "train_acc": accuracy_score(y_train, rf.predict(X_train)),
            "val_acc": accuracy_score(y_val, rf.predict(X_val)),
            "roc_auc": roc_auc_score(y_val, rf.predict_proba(X_val)[:, 1]),
        },
    }
    return metrics, X.columns.tolist()

df = load_data()
metrics, feature_cols = train_models(df)

# 2. Sidebar: Employee Profile & Model Selector
st.sidebar.header("Model & Employee Inputs")
model_choice = st.sidebar.selectbox("Choose Model", ["Random Forest", "Decision Tree"])

satisfaction = st.sidebar.slider("Satisfaction Level", 0.0, 1.0, 0.50, 0.01)
evaluation = st.sidebar.slider("Last Evaluation Score", 0.36, 1.0, 0.72, 0.01)
projects = st.sidebar.slider("Number of Projects", 2, 7, 4)
monthly_hours = st.sidebar.slider("Average Monthly Hours", 96, 310, 200)
tenure = st.sidebar.slider("Years at Company", 2, 10, 3)
work_accident = st.sidebar.selectbox("Work Accident", [0, 1], format_func=lambda x: "Yes" if x else "No")
promotion = st.sidebar.selectbox("Promotion in Last 5 Years", [0, 1], format_func=lambda x: "Yes" if x else "No")
department = st.sidebar.selectbox("Department", sorted(df["department"].dropna().astype(str).unique()))
salary = st.sidebar.selectbox("Salary Tier", ["low", "medium", "high"])

# Build input row matching encoded columns
input_dict = {
    "satisfaction_level": satisfaction,
    "last_evaluation": evaluation,
    "number_project": projects,
    "average_montly_hours": monthly_hours,
    "time_spend_company": tenure,
    "Work_accident": work_accident,
    "promotion_last_5years": promotion,
}
input_df = pd.DataFrame([input_dict])
for col in feature_cols:
    if col not in input_df.columns:
        input_df[col] = 0
if f"department_{department}" in input_df.columns:
    input_df[f"department_{department}"] = 1
if f"salary_{salary}" in input_df.columns:
    input_df[f"salary_{salary}"] = 1
input_df = input_df[feature_cols]

# 3. Live Prediction
selected = metrics[model_choice]
model = selected["model"]
prob_quit = model.predict_proba(input_df)[0][1]
pred = model.predict(input_df)[0]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Prediction", "Likely to Quit" if pred == 1 else "Likely to Stay")
col2.metric("Attrition Probability", f"{prob_quit * 100:.1f}%")
col3.metric("Validation Accuracy", f"{selected['val_acc'] * 100:.2f}%")
col4.metric("ROC-AUC Score", f"{selected['roc_auc']:.3f}")

st.divider()

# 4. Feature Importance & Dataset Overview
left, right = st.columns(2)

with left:
    st.subheader(f"Top 10 Feature Importances ({model_choice})")
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(10)
    fig, ax = plt.subplots(figsize=(6, 4))
    importances.plot(kind="barh", ax=ax, color="#2E86AB")
    ax.set_xlabel("Importance")
    st.pyplot(fig)

with right:
    st.subheader("Class Distribution & Model Comparison")
    comp_df = pd.DataFrame({
        "Model": ["Decision Tree", "Random Forest"],
        "Train Accuracy": [f"{metrics['Decision Tree']['train_acc']*100:.2f}%", f"{metrics['Random Forest']['train_acc']*100:.2f}%"],
        "Validation Accuracy": [f"{metrics['Decision Tree']['val_acc']*100:.2f}%", f"{metrics['Random Forest']['val_acc']*100:.2f}%"],
        "ROC-AUC": [f"{metrics['Decision Tree']['roc_auc']:.3f}", f"{metrics['Random Forest']['roc_auc']:.3f}"],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.caption("Class Balance in Dataset (0 = Stayed, 1 = Quit)")
    st.bar_chart(df["quit"].value_counts())
