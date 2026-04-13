import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ----------------------------
# STEP 1: CREATE DATASET (SIMULATION)
# ----------------------------

data = pd.DataFrame({
    'hour': np.tile(np.arange(0,24), 10),
    'day': np.repeat(np.arange(0,10), 24)
})

# Simulated energy usage pattern
data['Energy'] = 50 + data['hour']*5 + data['day']*2 + np.random.randint(0,20,size=len(data))

print("Dataset Preview:")
print(data.head())

# ----------------------------
# STEP 2: SPLIT DATA
# ----------------------------

X = data[['hour','day']]
y = data['Energy']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42)

# ----------------------------
# STEP 3: TRAIN MODEL
# ----------------------------

model = MLPRegressor(hidden_layer_sizes=(50,50), max_iter=500)
model.fit(X_train, y_train)

# ----------------------------
# STEP 4: PREDICTION
# ----------------------------

predictions = model.predict(X_test)

# ----------------------------
# STEP 5: EVALUATION
# ----------------------------

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nMAE:", mae)
print("R2 Score:", r2)

# ----------------------------
# STEP 6: VISUALIZATION
# ----------------------------

plt.scatter(y_test, predictions)
plt.xlabel("Actual Energy")
plt.ylabel("Predicted Energy")
plt.title("Actual vs Predicted Energy")
plt.show()

# ----------------------------
# STEP 7: NEW PREDICTION
# ----------------------------

new_data = np.array([[14, 3]])  # hour=14, day=3
prediction = model.predict(new_data)

print("\nFuture Energy Prediction:", prediction[0])

input("Press Enter to exit...")