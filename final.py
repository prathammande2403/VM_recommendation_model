import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import joblib

# -----------------------------
# 0️⃣ Load VM specs and XGBoost model
# -----------------------------
specs = pd.read_csv(r"C:\Users\ASUS\Desktop\vm pricing\specs.csv")

# Load trained XGBoost model + label encoder
xgb_model = joblib.load(r"C:\Users\ASUS\Desktop\vm pricing\xgb_vm_model.pkl")
le_vm = joblib.load(r"C:\Users\ASUS\Desktop\vm pricing\le_vm.pkl")

# Recommendation function using vm_score directly
def recommend_vm(cpu_req, ram_req, gpu_req, top_k=1):
    features = pd.DataFrame([[cpu_req, ram_req, gpu_req]],
                            columns=["cpu_req", "ram_req", "gpu_req"])
    probs = xgb_model.predict_proba(features)[0]
    order = np.argsort(probs)[::-1]
    classes = le_vm.inverse_transform(order)
    
    recommendations = []
    for idx, cls in zip(order, classes):
        vm_row = specs[specs["vm_type"] == cls]
        if vm_row.empty:
            continue
        vm_specs = vm_row.iloc[0]

        # ✅ Use vm_score from specs.csv instead of manual cpu+ram+gpu
        perf_score = vm_specs["vm_score"]  
        cost = vm_specs["base_price"]

        score = (probs[idx] * perf_score) / (cost + 1e-6)
        recommendations.append((cls, float(probs[idx]), float(score), float(cost)))
    
    if not recommendations:
        return [("No valid VM found", 0.0, 0.0, 0.0)]
    
    return sorted(recommendations, key=lambda x: x[2], reverse=True)[:top_k]

# -----------------------------
# 1️⃣ Load LSTM model and data
# -----------------------------
lstm_model = load_model(r"C:\Users\ASUS\Desktop\vm pricing\lstm_cpu_model.h5")
df = pd.read_csv(r"C:\Users\ASUS\Desktop\vm pricing\generalized_data_lstm.csv", parse_dates=["timestamp"])
df.set_index("timestamp", inplace=True)

# -----------------------------
# ✅ CORRECTED: 1️⃣B) Pre-process data to match training
# The LSTM model was trained on 15-minute, smoothed data.
# We must apply the same preprocessing for prediction.
# -----------------------------
df["vm_score"] = df["vm_score"].clip(1, 100) # Clip to match training
df_15m = df["vm_score"].resample("15T").mean().to_frame("vm_score")
df_15m["vm_score_smooth"] = df_15m["vm_score"].ewm(span=4, adjust=False).mean()

# Use the smoothed score for prediction
data = df_15m[["vm_score_smooth"]].values
scaler = joblib.load("scaler.pkl")
data_scaled = scaler.transform(data)

# -----------------------------
# 2️⃣ Create sequences for LSTM
# -----------------------------
SEQ_LENGTH = 60
def create_sequences(data, seq_length):
    X, times = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        # Use the timestamp from the smoothed data
        times.append(df_15m.index[i + seq_length])
    return np.array(X), np.array(times)

X_seq, times_seq = create_sequences(data_scaled, SEQ_LENGTH)

# -----------------------------
# 3️⃣ Predict VM Score with LSTM
# -----------------------------
y_pred_scaled = lstm_model.predict(X_seq)
y_pred = scaler.inverse_transform(y_pred_scaled)

df_pred = pd.DataFrame({
    'timestamp': times_seq,
    'vm_score_pred': y_pred.flatten()
})
df_pred.set_index('timestamp', inplace=True)

# -----------------------------
# 4️⃣ Aggregate to hourly for visualization
# -----------------------------
df_pred_hourly = df_pred.resample('H').mean()
df_pred_hourly['vm_score_actual'] = df['vm_score'].resample('H').mean()
df_pred_vs_actual = pd.concat([
    df_pred['vm_score_pred'],
    df_15m['vm_score']  # or 'vm_score' if you want raw
], axis=1)
# Limit timeframe to 5 days
start_time = df_pred_hourly.index.min()
end_time = start_time + pd.Timedelta(days=5)
df_pred_hourly = df_pred_hourly.loc[start_time:end_time]


# -----------------------------
# 5️⃣ Select a single VM for the whole period
# -----------------------------

# Map vm_score_pred to realistic CPU/RAM/GPU requirements
cpu_req_series = (df_pred['vm_score_pred'] * 8 / 100).apply(lambda x: max(1, int(x)))
ram_req_series = (df_pred['vm_score_pred'] * 16 / 100).apply(lambda x: max(1, int(x)))
gpu_req_series = df_pred['vm_score_pred'].apply(lambda x: 1 if x > 65 else 0)

# Take the maximum requirements over all timestamps
cpu_max = cpu_req_series.max()
ram_max = ram_req_series.max()
gpu_max = gpu_req_series.max()

# Recommend a single VM for the entire period
single_vm_recommendation = recommend_vm(cpu_req=cpu_max, ram_req=ram_max, gpu_req=gpu_max)[0]
vm_name, prob, rec_score, cost = single_vm_recommendation

# Assign the same VM, cost, and money_saved to all timestamps
df_pred_hourly['recommended_vm'] = vm_name
df_pred_hourly['vm_cost'] = cost
baseline_cost = specs['base_price'].max()
df_pred_hourly['money_saved'] = baseline_cost - cost


# -----------------------------
# 6️⃣ Plot VM Score forecast & recommendations
# -----------------------------
plt.figure(figsize=(15,6))
plt.plot(df_pred_hourly.index, df_pred_hourly['vm_score_actual'], label='Actual VM Score', marker='o')
plt.plot(df_pred_hourly.index, df_pred_hourly['vm_score_pred'], label='Predicted VM Score', marker='x', color='orange')

# Annotate recommended VM only once
plt.text(
    df_pred_hourly.index[0],  # x-position: first timestamp
    df_pred_hourly['vm_score_pred'].max() + 5,  # y-position: slightly above max
    f"Recommended VM: {df_pred_hourly['recommended_vm'].iloc[0]}\nCost: ${df_pred_hourly['vm_cost'].iloc[0]:.0f}",
    fontsize=10,
    color='red',
    bbox=dict(facecolor='white', alpha=0.7, edgecolor='red')
)

plt.xlabel("Time")
plt.ylabel("VM Score")
plt.title("VM Score Forecast & Single VM Recommendation")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
