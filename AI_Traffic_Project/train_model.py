import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib

# Generate dataset
data = {
    "hour": np.random.randint(0, 24, 500),
    "day": np.random.randint(0, 7, 500),
    "vehicle_count": np.random.randint(10, 500, 500),
    "weather": np.random.randint(0, 3, 500),
}

df = pd.DataFrame(data)

# STRONG impact formula (important change)
df["traffic"] = (
    df["vehicle_count"] * 5 +
    df["hour"] * 20 +
    df["weather"] * 100 +
    df["day"] * 15
)

X = df[["hour", "day", "vehicle_count", "weather"]]
y = df["traffic"]

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

joblib.dump(model, "traffic_model.pkl")

print("Model retrained and saved successfully!")