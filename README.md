# 🔐 Phishing Email Detection Model

An intelligent Machine Learning-based phishing email detection system built using **Scikit-learn**, **TF-IDF**, and **hand-crafted cybersecurity features** to classify emails as:

- 🚨 Phishing
- ✅ Safe

The model combines:
- Natural Language Processing (NLP)
- URL analysis
- Structural email feature engineering
- Ensemble Machine Learning models

to detect malicious emails with high accuracy.

---

# 🚀 Features

## ✅ Machine Learning Classification
Detects phishing emails using:
- TF-IDF text vectorization
- Structural security indicators
- Ensemble classification models

---

## 🧠 Models Implemented

The project compares multiple ML algorithms:

| Model | Purpose |
|---|---|
| Random Forest | Feature importance & ensemble learning |
| Gradient Boosting | Sequential boosting classifier |
| Logistic Regression | Linear probabilistic classifier |

The best model is automatically selected using:
- AUC-ROC Score
- Accuracy
- Cross-validation performance

---

# 🔍 Feature Engineering

The system extracts advanced phishing indicators from emails.

## URL-Based Features
- URL count
- Suspicious domains (`.xyz`, `.tk`, `.info`)
- IP address usage
- Long URLs
- Numeric-heavy URLs
- `@` symbol misuse

---

## Social Engineering Indicators
Detects urgency/manipulation keywords such as:
- urgent
- verify
- suspended
- winner
- alert
- action required

---

## Financial Bait Detection
Identifies:
- Prize scams
- Gift card scams
- Refund scams
- Free money offers

---

## Structural Features
- Capital letter ratio
- Exclamation count
- Question mark count
- HTML tag presence
- Text length

---

## Brand Impersonation Detection
Detects fake impersonation attempts for brands like:
- PayPal
- Amazon
- Apple
- Microsoft
- Netflix
- Google
- Banks
- IRS

---

# 📂 Dataset

The project uses a synthetic dataset containing:

Type, Count 

Phishing Emails, 30
Safe Emails, 30 

Total:
60 Emails
