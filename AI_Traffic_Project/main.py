# ===============================
# 🚦 AI-Based Traffic Prediction
# ===============================

# 1️⃣ Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 2️⃣ Load Dataset
data = pd.read_csv("traffic.csv")

print("First 5 rows:")
print(data.head())

print("\nData Info:")
print(data.info())

print("\nData Description")
print(data.describe())

# 3️⃣ Convert date_time column to datetime
data['date_time'] = pd. to_datetime(data['date_time'])

# 4️⃣ Feature Engineering
data['hour'] = data['date_time'].dt.hour
data['day'] = data['date_time'].dt.day
data['weekday'] = data['date_time'].dt.weekday


print("\nUpdated Data:")
print(data.head())

plt.plot(data['hour'], data['traffic_volume'])
plt.xlabel("Hour")
plt.ylabel("Traffic Volume")
plt.title("Traffic volume by Hour")
plt.show()
# ===============================
# MACHINE LEARNING PART
# ===============================
from sklearn.model_selection import train_test_split 
from sklearn.ensemble import RandomForestRegressor 
from sklearn.metrics import mean_absolute_error, r2_score


# 5️⃣ Select Features & Target
X = data[['hour', 'day', 'weekday', 'temperature']]
y = data['traffic_volume']

# 6️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Model
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# =====================================
# 7️⃣ Model Comparison
# =====================================
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor()
}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print(name)
    print("MAE:", mean_absolute_error(y_test, preds))
    print("R2:", r2_score(y_test, preds))
 
    print("------------------------")


# =====================================
# 8️⃣ Train Best Model (Random Forest)
# =====================================
from sklearn.model_selection import GridSearchCV

# Define parameter grid
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

grid_search = GridSearchCV(
    RandomForestRegressor(),
    param_grid,
    cv=3,
    scoring='r2',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

print("Best Parameters:", grid_search.best_params_)

# 9️⃣ Predictions
predictions = best_model.predict(X_test)

# 🔟 Actual vs Predicted Graph
import matplotlib.pyplot as plt


plt.scatter(y_test, predictions)
plt.xlabel("Actual Traffic Volume")
plt.ylabel("Predicted Traffic Volume")
plt.title("Actual vs Predicted Traffic")
plt.show()

# 1️⃣1️⃣ Save Model
joblib.dump(best_model, "traffic_model.pkl")

# Train Model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Performance:")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)