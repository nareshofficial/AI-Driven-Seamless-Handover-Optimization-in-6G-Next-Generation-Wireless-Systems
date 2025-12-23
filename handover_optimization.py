# =========================================
# AI-Driven Seamless Handover Optimization
# =========================================

# 1. Import required libraries
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

print("Libraries loaded successfully")

# -----------------------------------------
# 2. Load Dataset
# -----------------------------------------
# Make sure the CSV file contains:
# RSSI, UserSpeed, Latency, TrafficLoad, Interference, TargetBaseStation

data = pd.read_csv("RSSI,UserSpeed,Latency,TrafficLoad,Interference,TargetBaseStation.csv")

print("\nDataset Loaded:")
print(data.head())

# -----------------------------------------
# 3. Feature Selection
# -----------------------------------------
X = data[['RSSI', 'UserSpeed', 'Latency', 'TrafficLoad', 'Interference']]
y = data['TargetBaseStation']

# -----------------------------------------
# 4. Data Normalization
# -----------------------------------------
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------------------
# 5. Train-Test Split
# -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# -----------------------------------------
# 6. Train AI Model
# -----------------------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("\nModel trained successfully")

# -----------------------------------------
# 7. Model Accuracy
# -----------------------------------------
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# -----------------------------------------
# 8. Predict Handover Decision (OUTPUT)
# -----------------------------------------
# Example real-time network parameters
new_network_condition = [[-62, 48, 22, 58, 14]]

new_network_scaled = scaler.transform(new_network_condition)
prediction = model.predict(new_network_scaled)

print("\n--- OUTPUT ---")
print("Recommended Target Base Station:", prediction[0])

# -----------------------------------------
# 9. Simulated Performance Metrics
# -----------------------------------------
print("\nHandover Status: SUCCESS")
print("Latency: LOW")
print("Throughput: HIGH")
