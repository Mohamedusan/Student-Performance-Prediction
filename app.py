
import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Student Performance Prediction")

model = joblib.load("model/student_score_model.joblib")

st.title("Student Performance Prediction")
st.write("Predict your expected exam score")

study_hours = st.slider("Study Hours per Day", 0, 12, 4)
attendance = st.slider("Attendance (%)", 0, 100, 80)
previous_score = st.slider("Previous Score", 0, 100, 60)
sleep_hours = st.slider("Sleep Hours", 0, 12, 7)
assignments = st.slider("Assignments Completed", 0, 20, 10)

if st.button("Predict Score"):
    data = np.array([[
        study_hours,
        attendance,
        previous_score,
        sleep_hours,
        assignments
    ]])

    prediction = model.predict(data)[0]
    prediction = max(0, min(100, prediction))

    st.success(f"Predicted Exam Score: {prediction:.2f}%")
