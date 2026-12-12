"""Train the student performance regression model."""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_FILE = "student_data.csv"
MODEL_FILE = "student_model.pkl"

features = [
    "study_hours", "attendance", "previous_score",
    "assignments_completed", "sleep_hours", "internet_access"
]

data = pd.read_csv(DATA_FILE)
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
    "mae": float(mean_absolute_error(y_test, predictions)),
    "mse": float(mean_squared_error(y_test, predictions)),
    "r2": float(r2_score(y_test, predictions)),
    "features": features,
}

joblib.dump({"model": model, "features": features, "metrics": metrics}, MODEL_FILE)
print("Model saved to", MODEL_FILE)
print("MAE:", round(metrics["mae"], 2))
print("MSE:", round(metrics["mse"], 2))
print("R2:", round(metrics["r2"], 2))
