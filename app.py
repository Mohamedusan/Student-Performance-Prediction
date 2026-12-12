import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="centered")

@st.cache_resource
def train_and_load_model():
    data = pd.read_csv("student_data.csv")
    features = [
        "study_hours", "attendance", "previous_score",
        "assignments_completed", "sleep_hours", "internet_access"
    ]
    X = data[features]
    y = data["final_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=250, max_depth=12, min_samples_leaf=2, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, predictions),
        "mse": mean_squared_error(y_test, predictions),
        "r2": r2_score(y_test, predictions),
    }
    return model, features, metrics

st.title("🎓 Student Performance Prediction")
st.write("Enter a student's details to estimate their final exam score using a machine learning model.")
st.info(
    "Educational demonstration using a synthetic sample dataset. "
    "Predictions are estimates and should not be used for important academic decisions."
)

try:
    with st.spinner("Training the machine learning model from the sample dataset..."):
        model, features, metrics = train_and_load_model()
except Exception as error:
    st.error("The app could not load the dataset or train the model.")
    st.write("Check that student_data.csv is uploaded in the same GitHub folder as app.py.")
    st.exception(error)
    st.stop()

st.success("Machine learning model is ready!")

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
    st.write("Evaluation on a held-out test set from the synthetic sample dataset:")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{metrics['mae']:.2f}")
    c2.metric("MSE", f"{metrics['mse']:.2f}")
    c3.metric("R²", f"{metrics['r2']:.2f}")
    st.caption("These metrics are based on generated sample data, not real student records.")

with st.expander("About this project"):
    st.write("This app trains a Random Forest regression model from student_data.csv when it starts. It does not load a saved .pkl model.")
    st.write("Dataset: student_data.csv")
