# DecodeLabs-Internship
Data Science Internship @Decode Labs
# End-to-End Fraud Detection Pipeline

An optimized, production-ready machine learning pipeline built to detect fraudulent credit card transactions within a highly imbalanced dataset (99:1 ratio). This project implements advanced resampling techniques, scikit-learn pipelines to prevent data leakage, and threshold optimization to balance user friction against financial loss.

## 🚀 Key Features

*   **Leakage-Free Resampling:** Implements SMOTE (Synthetic Minority Over-sampling Technique) inside an `imblearn.pipeline.Pipeline` context to guarantee synthetic data never bleeds into validation splits during training.
*   **Multi-Model Benchmarking:** Trains and hyperparameter-tunes both linear (Logistic Regression) and non-linear (Random Forest) models using stratified cross-validation.
*   **Strict Metric Optimization:** Discards misleading accuracy metrics to focus entirely on **Precision**, **Recall**, **ROC-AUC**, and **PR-AUC**.
*   **Post-Processing Threshold Tuning:** Offers a manual probability threshold override mechanism to dynamically manage the business-critical tradeoff between fraud detection and user false alarms.

---

## 📦 Project Structure

```text
├── fraudDetect.py     # Main end-to-end training and evaluation script
├── README.md          # Project documentation and analysis
└── requirements.txt   # Core project dependencies
```

---

## 🛠️ Installation & Setup

1. **Clone the repository and navigate to your workspace:**
   ```bash
   cd /workspaces/DecodeLabs-Internship/
   ```

2. **Install dependencies:**
   ```bash
   pip install numpy pandas scikit-learn imbalanced-learn
   ```

3. **Run the pipeline script:**
   ```bash
   python3 fraudDetect.py
   ```

---

## 📊 Evaluation Metrics & Business Context

In fraud detection, **Accuracy is a deceptive metric**. If 99% of transactions are legitimate, a broken model predicting "Legit" 100% of the time yields a 99% accuracy score while failing to catch any fraud. This framework prioritizes:

*   **Recall (Sensitivity):** The proportion of actual fraud caught. High recall ensures the business stops maximum fraud losses.
*   **Precision:** The proportion of flagged transactions that are actually fraudulent. High precision prevents freezing legitimate customer cards.
*   **PR-AUC (Precision-Recall Area Under Curve):** The definitive metric for imbalanced data optimization, tracking false positive vulnerabilities much more aggressively than standard ROC-AUC.

---

## 📉 Production Model Analysis

### 1. Performance Overview
The system exposes a severe class imbalance tradeoff when evaluated at the standard `0.50` decision threshold:

*   **Logistic Regression:** Catches 100% of fraud instances (`Recall = 1.00`), but flags false alarms on 33% of legitimate transactions (`Precision = 0.67`).
*   **Random Forest:** Catches 99% of fraud instances (`Recall = 0.99`), but registers a higher false-alarm rate (`Precision = 0.61`).

### 2. Feature Explainability

#### Logistic Regression Coefficients
*   **`Amount` (2.6098):** Recognized as the single most critical risk multiplier. As transaction amounts increase, the probability of a fraud flag scales exponentially.
*   **`V3` (1.0545) & `V5` (-1.0841):** Successfully discriminated as targeted positive and negative indicators of anomalous user behavior.

#### Random Forest Feature Importances
*   **`Amount` (72.43% Weight):** Dominated tree splits, confirming that transaction value behaves as the primary axis for high-risk categorization.

---

## ⚙️ Post-Processing Threshold Optimization

Because the default `0.50` prediction threshold triggers significant customer friction (blocking ~30% of legitimate accounts), the pipeline provides a **Post-Processing Threshold Optimization** block. 

By scaling the decision cutoff probability higher, you can drastically boost Precision while managing a minor, calculated concession in Recall:

| Decision Threshold | Precision (User Experience) | Recall (Fraud Prevention) | Business Impact |
| :--- | :--- | :--- | :--- |
| **0.50 (Default)** | ~67% | 100% | Catch all fraud; High support center volume. |
| **0.70** | ↑ Rising | ↓ Stable | *Optimized Target Zone for standard risk profile.* |
| **0.95** | Max High | ↓ Falling | Zero user friction; High financial fraud leakage. |

---

## 🔮 Future Enhancements
*   Swap out basic SMOTE for **SMOTE-Tomek Links** or **Edited Nearest Neighbors (ENN)** to cleanly shave down synthetic boundaries.
*   Integrate a **Financial Cost Matrix** directly into the objective function (e.g., scoring a False Negative as the loss of transaction value, and a False Positive as a fixed $5 operational support cost).