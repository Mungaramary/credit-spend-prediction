# 💳 Credit Spend Risk Dashboard

An uncertainty-aware **credit decision support system** that predicts customer spending ranges and assigns actionable credit decisions using behavioral risk signals.

This project demonstrates how machine learning outputs can be translated into **real operational decisions**, rather than raw predictions.

---

## 🚀 Live Application
*(https://credit-spend-prediction-rdhsuzgsxdjcjxrymqjzkw.streamlit.app/)*

---

## 🎯 Problem Statement

Credit teams must decide whether to approve, review, or block customer spending increases — often under uncertainty and limited behavioral signals.

This system addresses that challenge by:
- Predicting **spend ranges instead of point estimates**
- Separating **customer risk** from **model uncertainty**
- Applying **transparent decision rules** suitable for real-world use

---

## 🧠 Modeling Approach

### 1. Customer Segmentation
Customers are segmented by credit limit:
- **Low**
- **Medium**
- **High**

Each segment is modeled independently to capture different spending behaviors.

---

### 2. Quantile Regression (Uncertainty-Aware)
For each segment, two quantile models are trained:
- Lower quantile → conservative spend estimate
- Upper quantile → optimistic spend estimate

This produces a **spend range** instead of a single prediction.

---

### 3. Behavioral Risk Scoring
Risk is computed independently of the model using:
- Credit utilization
- Payment consistency
- Exposure relative to credit limit

This ensures decisions remain interpretable and controllable.

---

### 4. Decision Policy
Final decisions are based on:
- Behavioral risk score
- Prediction uncertainty (range width)

| Decision       | Meaning |
|---------------|---------|
| AUTO_APPROVE  | Low risk, stable predictions |
| REVIEW        | Moderate risk or uncertainty |
| BLOCK         | High behavioral risk |

---

## 📊 Dashboard Features

- Upload customer CSVs or generate sample customers
- Manual single-customer analysis
- Portfolio-level risk KPIs
- Customer-level spend ranges
- Transparent approval decisions
- Behavioral risk explanations

---

## 🗂️ Project Structure
credit_spend_prediction/
│
├── app.py
├── requirements.txt
├── README.md
│
├── src/
│ ├── predict.py
│ ├── utils.py
│
├── models/
│ ├── low_q20.pkl
│ ├── low_q80.pkl
│ ├── medium_q25.pkl
│ ├── medium_q75.pkl
│ ├── high_q30.pkl
│ ├── high_q70.pkl



---

## ⚠️ Limitations & Responsible Use

- This tool is **not a production credit scoring system**
- Predictions are based on historical behavioral proxies
- No real customer data is included
- Intended for **decision support and demonstration purposes only**

---

## 🔮 Future Improvements

- Automated model retraining
- Data drift detection
- SHAP-based explanations
- Policy configuration via UI
- API deployment

---

## 👤 Author

**Mary Mung'ara**  
Data & Analytics | Applied Machine Learning  

