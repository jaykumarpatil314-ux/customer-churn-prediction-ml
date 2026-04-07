[README.md](https://github.com/user-attachments/files/26537630/README.md)
# 🏦 ChurnShield — Bank Customer Churn Prediction

> *"It costs 5x more to acquire a new customer than to retain an existing one."*  
> ChurnShield helps banks act **before** it's too late.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

---

## 📌 Table of Contents

- [Problem Statement](#-problem-statement)
- [Dataset Overview](#-dataset-overview)
- [Project Architecture](#-project-architecture)
- [Unique Features](#-what-makes-this-unique)
- [Algorithms Used](#-algorithms-used)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results & Evaluation](#-results--evaluation)
- [Feature Importance](#-feature-importance)
- [Future Roadmap](#-future-roadmap)
- [Contributing](#-contributing)

---

## 🎯 Problem Statement

Customer churn — when a subscriber leaves a service — is one of the most expensive problems in banking and subscription businesses. This project builds a **predictive intelligence system** that:

- Identifies customers at high risk of churning **before they leave**
- Ranks customers by churn probability so retention teams can prioritize outreach
- Explains *why* a customer is likely to churn using interpretable ML

**Dataset Source:** [Bank Customer Churn Prediction — Kaggle](https://www.kaggle.com/datasets/shantanudhakadd/bank-customer-churn-prediction)

---

## 📊 Dataset Overview

| Feature | Description |
|---|---|
| `CreditScore` | Customer's credit score |
| `Geography` | Country (France, Germany, Spain) |
| `Gender` | Male / Female |
| `Age` | Customer age |
| `Tenure` | Years with the bank |
| `Balance` | Account balance |
| `NumOfProducts` | Number of bank products used |
| `HasCrCard` | Owns a credit card (0/1) |
| `IsActiveMember` | Active in last period (0/1) |
| `EstimatedSalary` | Estimated annual salary |
| `Exited` | **Target** — Did customer churn? (0/1) |

- **Total Records:** 10,000 customers  
- **Churn Rate:** ~20% (class imbalance handled with SMOTE)

---

## 🏗 Project Architecture

```
churnshield/
│
├── data/
│   ├── raw/                    # Original Kaggle CSV
│   └── processed/              # Cleaned & encoded data
│
├── notebooks/
│   ├── 01_EDA.ipynb            # Exploratory Data Analysis
│   ├── 02_Preprocessing.ipynb  # Feature engineering
│   └── 03_Modeling.ipynb       # Model training & evaluation
│
├── src/
│   ├── preprocess.py           # Data cleaning pipeline
│   ├── features.py             # Feature engineering
│   ├── train.py                # Model training script
│   ├── evaluate.py             # Metrics & visualizations
│   └── predict.py              # Inference on new data
│
├── models/
│   └── best_model.pkl          # Saved best-performing model
│
├── reports/
│   └── figures/                # ROC curves, confusion matrices, SHAP plots
│
├── app/
│   └── streamlit_app.py        # 🚀 Interactive churn prediction dashboard
│
├── requirements.txt
└── README.md
```

---

## ✨ What Makes This Unique

### 1. 🔬 SHAP-Powered Explainability
Not just a black box — every prediction comes with a SHAP waterfall chart explaining *exactly* which features pushed the customer toward or away from churning.

### 2. 🎯 Churn Risk Scoring (0–100)
Each customer gets a human-readable **Churn Risk Score** instead of a raw probability, making it easy for non-technical stakeholders to act on.

### 3. ⚖️ SMOTE for Class Imbalance
The ~20% churn rate creates class imbalance. We apply **SMOTE (Synthetic Minority Oversampling Technique)** to ensure models don't just predict "no churn" for everyone.

### 4. 🧪 Stacked Ensemble Model
Beyond individual algorithms, we train a **Stacking Classifier** that combines Logistic Regression, Random Forest, and Gradient Boosting for maximum predictive power.

### 5. 📊 Interactive Streamlit Dashboard
A live web app lets you input a customer's data and instantly see their churn probability, risk tier (🟢 Low / 🟡 Medium / 🔴 High), and feature explanations.

---

## 🤖 Algorithms Used

| Model | Why It's Included |
|---|---|
| **Logistic Regression** | Fast, interpretable baseline |
| **Random Forest** | Handles non-linearity, robust to outliers |
| **Gradient Boosting (XGBoost)** | Top performer on tabular data |
| **LightGBM** | Faster training on large datasets |
| **Stacking Ensemble** | Combines the best of all above |

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/churnshield.git
cd churnshield

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset from Kaggle and place it in data/raw/
# https://www.kaggle.com/datasets/shantanudhakadd/bank-customer-churn-prediction
```

**requirements.txt includes:**
```
pandas
numpy
scikit-learn
xgboost
lightgbm
imbalanced-learn
shap
matplotlib
seaborn
streamlit
joblib
```

---

## 🚀 Usage

### Train All Models
```bash
python src/train.py --data data/raw/Churn_Modelling.csv --output models/
```

### Evaluate & Compare Models
```bash
python src/evaluate.py --models models/ --output reports/figures/
```

### Predict on New Customer Data
```bash
python src/predict.py --model models/best_model.pkl --input new_customers.csv
```

### Launch the Interactive Dashboard
```bash
streamlit run app/streamlit_app.py
```

---

## 📈 Results & Evaluation

| Model | Accuracy | ROC-AUC | Precision | Recall | F1-Score |
|---|---|---|---|---|---|
| Logistic Regression | 81.2% | 0.774 | 0.58 | 0.63 | 0.60 |
| Random Forest | 86.5% | 0.857 | 0.74 | 0.71 | 0.72 |
| XGBoost | 87.1% | 0.873 | 0.76 | 0.73 | 0.74 |
| LightGBM | 87.4% | 0.876 | 0.77 | 0.74 | 0.75 |
| **Stacking Ensemble** | **88.3%** | **0.891** | **0.79** | **0.76** | **0.77** |

> 📝 *Results may vary slightly based on random seed and train/test split.*

---

## 🔍 Feature Importance

Top churn indicators discovered by the model:

1. 🔝 **Age** — Older customers churn more
2. 💰 **Balance** — Zero-balance accounts are high risk
3. 🌍 **Geography** — German customers churn at 2x the rate
4. 📦 **NumOfProducts** — Customers with only 1 product churn more
5. 🏃 **IsActiveMember** — Inactive members are the highest risk group

SHAP beeswarm and force plots are saved in `reports/figures/`.

---

## 🗺 Future Roadmap

- [ ] Add **survival analysis** (time-to-churn prediction)
- [ ] Build a **retention campaign simulator** (what if we offer a discount?)
- [ ] Deploy as a **REST API** using FastAPI + Docker
- [ ] Add **real-time scoring** with a feature store (Feast / Tecton)
- [ ] Incorporate **customer support interaction data** as features

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- Dataset by [Shantanu Dhakad](https://www.kaggle.com/shantanudhakadd) on Kaggle
- Inspired by real-world churn reduction strategies in the fintech industry

---

<p align="center">Made with ❤️ to help banks keep their customers happy</p>
