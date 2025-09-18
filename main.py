# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Step 2: Load Dataset
df = pd.read_csv('diabetic_data.csv')
print(df.shape)
print(df.head())

# Step 3: Preprocess

# Drop unneeded columns
df = df.drop(columns=['encounter_id', 'patient_nbr'])

# Convert readmitted to binary flag
df['readmitted_flag'] = df['readmitted'].apply(lambda x: 1 if x == "<30" else 0)
df = df.drop(columns=['readmitted'])

# Convert age ranges like [70-80) to numeric (midpoint)
def convert_age(age_str):
    age_str = age_str.strip('[]()')
    start, end = age_str.split('-')
    return (int(start) + int(end)) / 2

df['age'] = df['age'].apply(convert_age)

# Select numeric features
features = [
    'age', 'time_in_hospital', 'num_lab_procedures', 'num_medications',
    'number_outpatient', 'number_emergency', 'number_inpatient', 'number_diagnoses'
]
X = df[features]
y = df['readmitted_flag']

# Step 4: Split & Scale
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 5: Train Logistic Regression
model = LogisticRegression(max_iter=500, class_weight='balanced')
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

# Step 6: Evaluate
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1 Score:", f1)
print("Confusion Matrix:\n", cm)

# Step 7: Interpret results
coeffs = pd.Series(model.coef_[0], index=features)
print("Feature Coefficients:\n", coeffs.sort_values(ascending=False))
