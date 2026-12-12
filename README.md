# Student Performance Prediction

A beginner-friendly machine learning project using Python, Scikit-learn, Joblib, and Streamlit.

## Project files
- `app.py` — Streamlit web application.
- `train_model.py` — trains and evaluates the Random Forest regression model.
- `student_data.csv` — generated sample dataset (600 rows).
- `student_model.pkl` — pre-trained model and evaluation metrics.
- `requirements.txt` — Python dependencies.

## Run locally
1. Install Python.
2. Open a terminal in this folder.
3. Run `pip install -r requirements.txt`.
4. Run `streamlit run app.py`.

## Deploy on Streamlit Community Cloud
1. Upload all files in this folder to a GitHub repository.
2. Go to https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select your repository and the `main` branch.
4. Set **Main file path** to `app.py`, then deploy.

## Retrain the model
Run `python train_model.py` after installing requirements. The script reads `student_data.csv` and recreates `student_model.pkl`.

## Dataset note
The CSV is synthetic sample data created for learning and demonstration. It is not real student data. Model scores are educational estimates and should not be used for consequential decisions.
