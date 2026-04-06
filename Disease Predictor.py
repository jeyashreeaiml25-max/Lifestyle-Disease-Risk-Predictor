# Preventive Lifestyle Disease Risk Prediction System

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# STEP 1: CREATE DATASET
# -------------------------------
data = {
    'Age': [25, 45, 35, 50, 23, 40, 60, 30, 55, 28],
    'BMI': [22, 28, 26, 31, 20, 29, 33, 24, 30, 23],
    'SleepHours': [7, 5, 6, 4, 8, 5, 3, 7, 4, 7],
    'PhysicalActivity': [3, 1, 2, 0, 4, 1, 0, 3, 1, 3],
    'ScreenTime': [4, 7, 6, 8, 3, 7, 9, 4, 8, 5],
    'JunkFoodIntake': [2, 4, 3, 5, 1, 4, 5, 2, 4, 2]
}

df = pd.DataFrame(data)

print("\n📊 DATASET:\n")
print(df)


# -------------------------------
# STEP 2: CALCULATE RISK SCORE
# -------------------------------
def calculate_risk(row):
    risk = 0

    if row['Age'] > 40:
        risk += 15
    if row['BMI'] > 25:
        risk += 20
    if row['SleepHours'] < 6:
        risk += 15
    if row['PhysicalActivity'] < 2:
        risk += 20
    if row['ScreenTime'] > 6:
        risk += 15
    if row['JunkFoodIntake'] > 3:
        risk += 15

    return risk


df['RiskScore'] = df.apply(calculate_risk, axis=1)

print("\n📈 RISK SCORES:\n")
print(df)


# -------------------------------
# STEP 3: CLASSIFY RISK
# -------------------------------
def classify_risk(score):
    if score < 30:
        return "Low"
    elif score < 60:
        return "Medium"
    else:
        return "High"


df['RiskLevel'] = df['RiskScore'].apply(classify_risk)

print("\n⚠️ RISK LEVELS:\n")
print(df[['RiskScore', 'RiskLevel']])


# -------------------------------
# STEP 4: VISUALIZATION
# -------------------------------
plt.figure()
sns.countplot(x='RiskLevel', data=df)
plt.title("Risk Level Distribution")
plt.show()

plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Feature Correlation")
plt.show()


# -------------------------------
# STEP 5: MACHINE LEARNING MODEL
# -------------------------------
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X = df[['Age','BMI','SleepHours','PhysicalActivity','ScreenTime','JunkFoodIntake']]
y = df['RiskLevel']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

print("\n🤖 MODEL TRAINED SUCCESSFULLY")


# -------------------------------
# STEP 6: MODEL ACCURACY
# -------------------------------
accuracy = model.score(X_test, y_test)
print("✅ Model Accuracy:", accuracy)


# -------------------------------
# STEP 7: USER INPUT PREDICTION
# -------------------------------
print("\n🔍 ENTER NEW USER DETAILS:")

age = int(input("Age: "))
bmi = float(input("BMI: "))
sleep = float(input("Sleep Hours: "))
activity = int(input("Physical Activity (0-5): "))
screen = float(input("Screen Time: "))
junk = int(input("Junk Food Intake (1-5): "))

new_user = pd.DataFrame([[age, bmi, sleep, activity, screen, junk]],
                        columns=['Age','BMI','SleepHours','PhysicalActivity','ScreenTime','JunkFoodIntake'])

prediction = model.predict(new_user)

print("\n🎯 PREDICTED RISK LEVEL:", prediction[0])


# -------------------------------
# STEP 8: SUGGESTIONS
# -------------------------------
def give_suggestions(age, bmi, sleep, activity, screen, junk):
    tips = []

    if bmi > 25:
        tips.append("Maintain healthy weight")
    if sleep < 6:
        tips.append("Improve sleep schedule")
    if activity < 2:
        tips.append("Increase physical activity")
    if screen > 6:
        tips.append("Reduce screen time")
    if junk > 3:
        tips.append("Reduce junk food intake")

    return tips


tips = give_suggestions(age, bmi, sleep, activity, screen, junk)

print("\n💡 HEALTH SUGGESTIONS:")
for tip in tips:
    print("-", tip)