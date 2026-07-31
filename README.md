# Diabetes Prediction System

## Project Description

The Diabetes Prediction System is a Machine Learning project that predicts whether a person is likely to have diabetes based on medical information. The project uses multiple machine learning algorithms, compares their performance, and deploys the best-performing model using a Streamlit web application.

---

## Dataset

Dataset Name: Pima Indians Diabetes Dataset

Target Variable:
- Outcome
  - 0 = No Diabetes
  - 1 = Diabetes

Features:
- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age

---

## Project Workflow

1. Load Dataset
2. Data Preprocessing
3. Feature Scaling
4. Train-Test Split
5. Manual Hyperparameter Search (SVM)
6. GridSearchCV
7. RandomizedSearchCV
8. Train Multiple Models
9. Compare Model Performance
10. Save Best Model
11. Build Streamlit Frontend

---

## Machine Learning Algorithms

- Support Vector Machine (SVM)
- Random Forest Classifier
- AdaBoost Classifier
- Gradient Boosting Classifier
- XGBoost Classifier

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

---

## Project Structure

```
Diabetes_Prediction/
│── diabetes.csv
│── train_model.py
│── app.py
│── model.pkl
│── scaler.pkl
│── columns.pkl
│── requirements.txt
└── README.md
```

---

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## Run the Training File

```bash
python train_model.py
```

This generates:
- model.pkl
- scaler.pkl
- columns.pkl

---

## Run the Streamlit Application

```bash
python -m streamlit run app.py
```

---

## Output

The application accepts patient details as input and predicts whether the person is likely to have diabetes.

Possible Outputs:

- Person is likely to have Diabetes.
- Person is not likely to have Diabetes.

---

## Future Improvements

- Improve model accuracy using additional datasets.
- Add graphical visualizations.
- Deploy the application online using Streamlit Community Cloud.
- Add probability scores and confidence levels.

---

## Author

**Shruti Koshtwar**

AIML Internship Project