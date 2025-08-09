import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import os

# ------------------- PAGE CONFIG & STYLE -------------------
st.set_page_config(page_title="Diabetes Prediction App", layout="wide")

st.markdown("""
    <style>
    .navbar {
        position: fixed;
        top: 0;
        width: 100%;
        background-color: white;
        z-index: 999;
        padding: 10px 10px 5px 10px;
        border-bottom: 1px solid #dcdcdc;
    }
    .main {
        margin-top: 80px;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------- LOAD DATA & MODEL -------------------
@st.cache_data
def load_data():
    dir_path = os.path.dirname(os.path.realpath(__file__))
    file_path = os.path.join(dir_path, "diabetes.csv")
    return pd.read_csv(file_path)

@st.cache_resource
def load_model():
    dir_path = os.path.dirname(os.path.realpath(__file__))
    file_path = os.path.join(dir_path, "model.pkl")
    try:
        with open(file_path, "rb") as file:
            return pickle.load(file)
    except FileNotFoundError:
        st.error("Model file not found. Please check 'model.pkl' path.")
        st.stop()

data = load_data()
model = load_model()

# ------------------- TOP NAVIGATION -------------------
st.markdown('<div class="navbar">', unsafe_allow_html=True)
menu = st.radio("Navigation", ["Data Exploration", "Visualization", "Model Prediction", "Model Performance"], horizontal=True)
st.markdown('</div>', unsafe_allow_html=True)
st.markdown('<div class="main">', unsafe_allow_html=True)

# ------------------- TITLE -------------------
st.title("Diabetes Prediction using Machine Learning")
st.write("An interactive web app to predict diabetes using the Pima Indians Diabetes dataset.")

# ------------------- DATA EXPLORATION -------------------
if menu == "Data Exploration":
    st.subheader("Dataset Preview")
    st.dataframe(data)  # Show full dataset 

    # Sorting Option
    st.subheader("Sort Data by Column")
    sort_columns = ["Age", "BMI", "Pregnancies"] + [col for col in data.columns if col not in ["Age", "BMI", "Pregnancies"]]
    column_to_sort = st.selectbox("Select column to sort", sort_columns)
    order = st.radio("Order", ["Ascending", "Descending"], horizontal=True)

    sorted_data = data.sort_values(by=column_to_sort, ascending=(order == "Ascending"))
    st.dataframe(sorted_data)

    # Outcome Distribution
    st.subheader(f"Outcome Distribution by {column_to_sort}")
    fig = px.histogram(sorted_data, x=column_to_sort, color="Outcome", barmode="group",
                       title=f"Outcome Distribution by {column_to_sort}")
    st.plotly_chart(fig)

# ------------------- VISUALIZATION -------------------
elif menu == "Visualization":
    st.subheader("Average BMI by Groups of Selected Feature")

    features = [
        "Age",
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "DiabetesPedigreeFunction"
    ]

    selected_feature = st.selectbox("Select feature to compare with BMI:", features)

    # Create bins for the selected feature to group data
    # Adjust bin sizes depending on the feature scale
    if selected_feature == "Age":
        bins = [20, 30, 40, 50, 60, 70, 80]
        labels = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79"]
    elif selected_feature == "Glucose":
        bins = [50, 80, 110, 140, 170, 200]
        labels = ["50-79", "80-109", "110-139", "140-169", "170-199"]
    else:
        # For other features, create 5 equal-width bins
        bins = 5
        labels = None

    # Bin the data
    data['group'] = pd.cut(data[selected_feature], bins=bins, labels=labels, include_lowest=True) if labels else pd.cut(data[selected_feature], bins=bins)

    # Calculate average BMI for each group
    avg_bmi = data.groupby('group')['BMI'].mean().reset_index()

    # Plot bar chart
    fig = px.bar(
        avg_bmi,
        x='group',
        y='BMI',
        title=f'Average BMI by {selected_feature} groups',
        labels={'group': f'{selected_feature} groups', 'BMI': 'Average BMI'},
        height=500
    )

    st.plotly_chart(fig)

# ------------------- MODEL PREDICTION -------------------
elif menu == "Model Prediction":
    st.subheader("Predict Diabetes")
    st.write("Enter the patient details below:")

    pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose", 0, 200, 120)
    blood_pressure = st.number_input("Blood Pressure", 0, 150, 70)
    skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)
    insulin = st.number_input("Insulin", 0, 900, 85)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 0, 120, 30)

    if st.button("Predict"):
        input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[0][1] if hasattr(model, "predict_proba") else None

        if prediction[0] == 1:
            st.error(f"The model predicts Diabetes with probability {probability:.2f}" if probability else "The model predicts Diabetes.")
        else:
            st.success(f"The model predicts No Diabetes with probability {1 - probability:.2f}" if probability else "The model predicts No Diabetes.")

# ------------------- MODEL PERFORMANCE -------------------
elif menu == "Model Performance":
    st.subheader("Model Performance Metrics")

    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]
    y_pred = model.predict(X)

    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred)
    recall = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    cm = confusion_matrix(y, y_pred)

    # Key metrics as big numbers
    st.markdown("### Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{accuracy:.2%}")
    col2.metric("Precision", f"{precision:.2%}")
    col3.metric("Recall", f"{recall:.2%}")
    col4.metric("F1 Score", f"{f1:.2%}")

    st.markdown("---")

    # Detailed metrics table
    st.write("### Detailed Metrics Table")
    metrics = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
        "Value": [accuracy, precision, recall, f1]
    })
    st.dataframe(metrics.style.format({"Value": "{:.2%}"}))

    st.markdown("---")

    # Confusion Matrix with color coding
    st.write("### Confusion Matrix")

    fig, ax = plt.subplots()
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="RdYlGn",
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"],
        ax=ax,
        cbar=False,
        linewidths=1,
        linecolor='black'
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    st.pyplot(fig)

    # Explanation text
    st.markdown("""
    **Confusion Matrix Explained:**  
    - **True Positive (TP):** Correctly predicted Diabetes cases.  
    - **True Negative (TN):** Correctly predicted No Diabetes cases.  
    - **False Positive (FP):** Incorrectly predicted Diabetes (False Alarm).  
    - **False Negative (FN):** Missed Diabetes cases (Dangerous).  
    """)

st.markdown('</div>', unsafe_allow_html=True)
