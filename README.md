# ⚡ VM Auto-Sizing with LSTM + XGBoost

This project demonstrates a **cloud VM auto-sizing pipeline** that uses:
- **LSTM** → to forecast future workload intensity (`vm_score`) from synthetic time-series data.  
- **XGBoost** → to recommend the most cost-efficient VM type based on predicted workload.  

The system helps answer:  
👉 *"Given predicted demand, which VM type should I choose to minimize cost while meeting performance requirements?"*

---

## 📌 Features
- 📊 **Time-Series Forecasting**  
  - LSTM model trained on **synthetic workload data** (`vm_score`).  
  - Data is preprocessed with **15-minute resampling + exponential smoothing**.  
  - Forecasts VM score over the next period.  

- 🤖 **VM Recommendation**  
  - XGBoost model trained on **synthetic VM specs dataset** (`specs.csv`).  
  - Maps predicted workload (`vm_score`) to **CPU, RAM, GPU** requirements.  
  - Selects the best VM balancing **performance vs cost**.  

- 💰 **Cost Savings**  
  - Computes baseline cost vs recommended VM.  
  - Shows potential savings by right-sizing instead of always choosing the most expensive VM.  

---

## 📂 Project Structure
