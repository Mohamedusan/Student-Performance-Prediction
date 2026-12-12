import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="centered")

@st.cache_resource
def load_artifacts():
    return joblib.load("student_model.pkl")

artifacts = load_artifacts()
model = artifacts["model"]
metrics = artifacts["metrics"]

st.title("🎓 Student Performance Prediction")
st.write("Enter a student's details to estimate their final exam score using a machine learning model.")
st.info("This is an educational demonstration built with a synthetic sample dataset. Predictions are estimates, not actual academic decisions.")

with st.form("prediction_form"):
    st.subheader("Student details")
    study_hours = st.slider("Daily study hours", 0.5, 8.0, 3.0, 0.5)
    attendance = st.slider("Attendance (%)", 45.0, 100.0, 80.0, 1.0)
    previous_score = st.slider("Previous exam score", 25.0, 100.0, 65.0, 1.0)
    assignments_completed = st.slider("Assignments completed (out of 10)", 0, 10, 7)
    sleep_hours = st.slider("Average sleep hours per day", 4.0, 10.0, 7.0, 0.5)
    internet_access = st.selectbox("Internet access at home", ["Yes", "No"])
    submitted = st.form_submit_button("Predict performance", use_container_width=True)

if submitted:
    row = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "assignments_completed": assignments_completed,
        "sleep_hours": sleep_hours,
        "internet_access": 1 if internet_access == "Yes" else 0
    }])
    score = float(model.predict(row)[0])
    score = max(0.0, min(100.0, score))
    if score >= 75:
        category = "High"
        message = "The estimated performance is high."
    elif score >= 50:
        category = "Moderate"
        message = "The estimated performance is moderate."
    else:
        category = "Needs support"
        message = "The student may benefit from additional academic support."

    st.subheader("Prediction result")
    st.metric("Estimated final score", f"{score:.1f} / 100")
    st.write(f"**Performance level:** {category}")
    st.success(message)

with st.expander("Model evaluation"):
    st.write("Evaluation on a held-out test set from the sample dataset:")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{metrics['mae']:.2f}")
    c2.metric("MSE", f"{metrics['mse']:.2f}")
    c3.metric("R²", f"{metrics['r2']:.2f}")
    st.caption("Metrics describe performance on synthetic test data and do not guarantee real-world accuracy.")

with st.expander("About this project"):
    st.write("A Random Forest regression model is trained on a generated sample dataset. The app loads the saved model with joblib and displays an estimated final score.")
    st.write("Dataset: student_data.csv | Model: student_model.pkl")
