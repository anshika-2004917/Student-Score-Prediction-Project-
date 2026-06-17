import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================
# Load Dataset
# ==========================

data = pd.read_csv("Students Performance Dataset.csv")





# ==========================
# Input and Output
# ==========================

X = data[["Study_Hours_per_Week"]]
y = data["Final_Score"]



# ==========================
# Train Model
# ==========================

model = LinearRegression()
model.fit(X, y)

# ==========================
# Predictions
# ==========================

y_pred = model.predict(X)

# ==========================
# Regression Metrics
# ==========================

mae = mean_absolute_error(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print("MAE :", round(mae, 2))
print("MSE :", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R²  :", round(r2, 4))

# ==========================
# User Prediction
# ==========================

hours = float(input("\nEnter Study Hours per Week: "))

prediction = model.predict([[hours]])

print(f"Predicted Final Score: {prediction[0]:.2f}")

# ==========================
# Regression Line
# ==========================

plt.figure(figsize=(10,6))

plt.hist(data["Final_Score"],bins =30, color='skyblue' , edgecolor = 'black')

plt.title("DISTRIBUTION OF FINAL EXAM SCORES")
plt.xlabel("Final exam score")
plt.ylabel("Number of students")
plt.grid(True)


plt.show()