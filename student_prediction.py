from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

# =========================
# DATASET (20 STUDENTS)
# =========================
# Features: [Study Hours, Attendance %]

X = np.array([
    [1, 20], [1, 25], [1, 30], [1, 35], [2, 30],
    [2, 35], [2, 40], [2, 45], [3, 40], [3, 45],
    [3, 50], [4, 50], [4, 55], [5, 60], [5, 65],
    [6, 70], [7, 75], [8, 80], [9, 90], [10, 95]
])

# 0 = Fail, 1 = Pass
y = np.array([
    0,0,0,0,0,
    0,0,0,0,0,
    1,1,1,1,1,
    1,1,1,1,1
])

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
# PREDICTION ON TEST DATA
# =========================
y_pred = model.predict(X_test)

# =========================
# RESULTS
# =========================
print("===== STUDENT PASS/FAIL SVM MODEL =====\n")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Fail", "Pass"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =========================
# NEW STUDENT PREDICTION (HYBRID LOGIC)
# =========================
print("\n===== NEW STUDENT PREDICTION =====")

new_student = np.array([[9, 90]])  # change values here

h, a = new_student[0]  # hours, attendance

result = model.predict(new_student)

# =========================
# RULE BASED SAFETY CHECK
# =========================
if h < 2 or a < 35:
    print("Result: FAIL ❌ (Low performance rule)")
else:
    if result[0] == 1:
        print("Result: PASS ✅")
    else:
        print("Result: FAIL ❌")
