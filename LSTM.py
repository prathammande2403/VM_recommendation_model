import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import regularizers
from tensorflow.keras.losses import Huber
from tensorflow.keras.models import save_model

# -------------------------------
# 1) Load vm_score and pre-process
# -------------------------------
df = pd.read_csv("generalized_data_lstm.csv", parse_dates=["timestamp"])
df.set_index("timestamp", inplace=True)

# Ensure vm_score is present and clipped to [1,100]
df["vm_score"] = df["vm_score"].clip(1, 100)

# A) Downsample to 15-minute mean (reduces high-frequency noise)
df_15m = df["vm_score"].resample("15T").mean().to_frame("vm_score")

# B) Smooth with EMA (tweak span for more/less smoothing)
# ✅ FIXED: Reduced span from 12 to 4 to make the model more responsive to peaks and valleys.
df_15m["vm_score_smooth"] = df_15m["vm_score"].ewm(span=4, adjust=False).mean()

# Use smoothed score as the training target
series = df_15m[["vm_score_smooth"]].dropna()

# -------------------------------
# 2) Scale
# -------------------------------
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(series)
print("Data scaled successfully.")
joblib.dump(scaler, "scaler.pkl")
# -------------------------------
# 3) Create sequences
# -------------------------------
SEQ_LENGTH = 60
def create_sequences(data, seq_length):
    X, y, times = [], [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
        times.append(series.index[i + seq_length])
    return np.array(X), np.array(y), np.array(times)

X, y, times = create_sequences(data_scaled, SEQ_LENGTH)

# -------------------------------
# 4) Split data
# -------------------------------
split_index = int(0.8 * len(X))
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]
y_times_test = times[split_index:]
print(f"Train/Test split: {X_train.shape[0]} / {X_test.shape[0]}")

# -------------------------------
# 5) Build and train LSTM model
# -------------------------------
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(25, activation='relu'),
    Dense(1)
])

# Use Huber loss for robustness against outliers
model.compile(optimizer='adam', loss=Huber(delta=1.0))

es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
rlr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1)

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=64,
    callbacks=[es, rlr],
    verbose=1
)

# -------------------------------
# 6) Save the trained model
# -------------------------------
save_model(model, r"C:\Users\ASUS\Desktop\vm pricing\lstm_cpu_model.h5")
print("Model saved to 'lstm_cpu_model.h5'")

# Optional: Predict and plot for verification
y_pred_scaled = model.predict(X_test)
y_pred = scaler.inverse_transform(y_pred_scaled)
y_actual = scaler.inverse_transform(y_test)

pred_df = pd.DataFrame({
    "timestamp": y_times_test,
    "vm_score_pred": y_pred.flatten(),
    "vm_score_actual": y_actual.flatten()
}).set_index("timestamp")

end_time = pred_df.index.max()
start_time = end_time - pd.Timedelta(days=5)
pred_5d = pred_df.loc[start_time:end_time]

plt.figure(figsize=(15,5))
plt.plot(pred_5d.index, pred_5d["vm_score_actual"], label="Actual VM Score (smoothed)")
plt.plot(pred_5d.index, pred_5d["vm_score_pred"], label="Predicted VM Score (smoothed)", linestyle='--')
plt.title("LSTM VM Score Forecast on Smoothed Data (Reduced Smoothing)")
plt.xlabel("Time")
plt.ylabel("VM Score")
plt.legend()
plt.show()




