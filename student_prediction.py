from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

# =========================
# DATASET (20 STUDENTS)
# =========================
# Features: [Study Hours, Attendance %]

X = np.array([
    [1, 20], [1, 25], [1, 30], [2, 30], [2, 35],
    [2, 40], [3, 40], [3, 45], [3, 50], [4, 50],
    [4, 55], [5, 60], [6, 65], [7, 70], [8, 75],
    [9, 80], [10, 85], [11, 90], [12, 95], [5, 65]
])

y = np.array([
    0,0,0,0,0,
    0,0,0,0,1,
    1,1,1,1,1,
    1,1,1,1,1
])

# =========================
# FEATURE SCALING (IMPORTANT)
# =========================
scaler = StandardScaler()
X = scaler.fit_transform(X)

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# =========================
# MODEL
# =========================
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# =========================
# TEST PREDICTION
# =========================
y_pred = model.predict(X_test)

print("===== MODEL RESULTS =====\n")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =========================
# NEW STUDENT PREDICTION
# =========================
print("\n===== NEW STUDENT =====")

new_student = np.array([[12, 95]])
new_student = scaler.transform(new_student)

result = model.predict(new_student)

if result[0] == 1:
    print("PASS ✅")
else:
    print("FAIL ❌")