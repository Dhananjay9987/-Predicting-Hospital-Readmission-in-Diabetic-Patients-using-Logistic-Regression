# Predicting Hospital Readmission in Diabetic Patients using Logistic Regression

# Project Overview 

 * This project aims to predict hospital readmissions for diabetic patients using Logistic Regression. Hospital readmission is a critical healthcare metric; predicting it helps hospitals reduce costs and provide better patient care.
 * The model analyzes patient demographics, hospital stay details, medical procedures, and treatment information to predict whether a patient will be readmitted within 30 days

# Objective

 * Predict if a patient will be readmitted to the hospital within 30 days (<30).
 * Identify key features influencing readmission.
 * Assist hospitals in proactive patient management.

# Dataset

 * Source: UCI Machine Learning Repository – Diabetes 130-US hospitals dataset
 * Records: 101,766
 * Features: 50, including:
   * Demographics: age, race, gender
   * Hospitalization: time in hospital, number of lab procedures, medications
   * Visits & Diagnoses: outpatient, emergency, inpatient visits, number of diagnoses
   * Treatment Indicators: diabetes medication change
 * Target: readmitted
   * <30 → readmitted within 30 days (1)
   * >30 or NO → not readmitted (0)

# Technologies Used

 * Python 3.x
 * Libraries: pandas, numpy, scikit-learn
 * IDE: PyCharm

 # Data Preprocessing

  * Removed unnecessary columns: encounter_id, patient_nbr.
  * Converted target variable readmitted → binary readmitted_flag.
  * Converted age from string ranges [70-80) to numeric midpoints.
  * Selected numeric features for modeling:
    * age, time_in_hospital, num_lab_procedures, num_medications, number_outpatient, number_emergency, number_inpatient, number_diagnoses
  * Performed train-test split (80% train, 20% test) with stratification.
  * Applied StandardScaler to numeric features.

# Model

 * Algorithm: Logistic Regression
 * Parameters:
   * max_iter=500
   * class_weight='balanced'
 * Trained on scaled numeric features.

# Evaluation Metrics

 * Accuracy
 * Precision
 * Recall
 * F1 Score
 * Confusion Matrix
 * Sample Output:
    * Accuracy: 0.62
    * Precision: 0.59
    * Recall: 0.41
    * F1 Score: 0.48
    * Confusion Matrix:
    * [[13800  2500]
    *  [ 4700  3300]]
 * Feature Importance:
    * number_inpatient         0.87
    * num_lab_procedures       0.45
    * num_medications          0.32
    * time_in_hospital         0.28
    * age                      0.15
    * number_diagnoses         0.12
    * number_outpatient       -0.05
    * number_emergency        -0.08

# How to run

 * Install required libraries:
   * pip install pandas scikit-learn numpy
 * Place diabetic_data.csv in the project directory.
 * Run the script:
   * python main.py
 * The script outputs:
   * Dataset shape and sample rows
   * Model evaluation metrics
   * Feature importance
  
# Future Work

 * Include categorical features (race, gender, diabetesMed) with one-hot encoding.
 * Test advanced models: Random Forest, XGBoost, Neural Networks.
 * Hyperparameter tuning for better performance.
 * Deploy as a web app for hospital use.

# References

 * UCI Diabetes Dataset
 * Scikit-Learn Logistic Regression
 * Pandas Documentation
