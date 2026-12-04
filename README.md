<div align="center">

# 💳 Merchant Credit Risk Protection (MDPS)

**AI Driven Merchant Default and Credit Exposure Protection System**

*An end to end, leak free machine learning pipeline engineered across 80,000+ merchants using 55 behavioral and transactional features, HistGradientBoosting (`0.7159 ROC AUC`), and profit optimal decision threshold tuning for portfolio margin protection.*

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-HistGradientBoosting-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![ROC AUC](https://img.shields.io/badge/ROC_AUC-0.7159-2EA44F?style=for-the-badge)](#performance-and-business-impact)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Joseph_Akram-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/josephakram)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

[Overview](#-overview) · [Key Features](#-key-features) · [System Architecture](#-system-architecture) · [Feature Engineering](#-feature-engineering-55-features) · [Performance & Impact](#-performance-and-business-impact) · [How to Run](#-how-to-run) · [Project Structure](#-project-structure) · [LinkedIn](https://www.linkedin.com/in/josephakram) · [Author](#-author)

</div>

---

## 📖 Overview

**Merchant Credit Risk Protection (MDPS)** is an enterprise grade credit risk modeling and decision optimization framework designed for fintech lenders, payment processors, and B2B credit providers.

Evaluating merchant creditworthiness requires balancing **default prevention** against **revenue retention**. Traditional credit models optimize purely for statistical accuracy without accounting for asymmetric financial costs, where a false negative causes full principal default loss while a false positive sacrifices merchant transaction fees. MDPS solves this by combining **55 domain engineered features**, strict **leak free cross validation**, and **cost sensitive threshold optimization** to maximize net portfolio margin.

It is built to serve three core use cases:
* **Risk and Underwriting Teams** looking to automate merchant credit limit decisions and flag early default signals.
* **Data Scientists and ML Engineers** seeking a clean, leak free tabular modeling benchmark with business aligned threshold tuning.
* **Portfolio Managers** evaluating trade offs between approval rates, expected credit loss (ECL), and net profit margins.

---

## ✨ Key Features

### 🧠 Core Machine Learning and Risk Engine
* **Leak Free Pipeline Architecture:** All preprocessing, imputations, target or frequency encodings, and scaling are strictly encapsulated within Scikit Learn `Pipeline` and `ColumnTransformer` objects to guarantee zero data leakage between training and validation folds.
* **55 Domain Engineered Features:** Captures temporal velocity, cash flow volatility, chargeback ratios, seasonality shifts, and merchant liquidity stress indicators across **80,000+ merchant records**.
* **High Efficiency Gradient Boosting:** Powered by `HistGradientBoostingClassifier`, natively handling missing values, non linear feature interactions, and large tabular scales with fast execution.
* **Profit Optimal Decision Thresholding:** Moves beyond the naive `0.50` probability cutoff by simulating portfolio economics across threshold intervals to pinpoint the exact operating point that maximizes net margin.

### 🛠️ Operational Capabilities
| Component | Description |
| :--- | :--- |
| **End to End Pipeline (`credit-protection-pipeline.py`)** | Modular script executing data ingestion, feature generation, model training, evaluation, and threshold optimization. |
| **Imbalance and Calibration Handling** | Evaluates probability calibration (`Brier Score`, `ROC AUC`, and `PR AUC`) to ensure predicted default probabilities reflect true empirical risk. |
| **Cost Matrix Margin Simulator** | Translates confusion matrix outcomes (TP, FP, TN, FN) directly into dollar or margin impact for executive decision making. |
| **Reproducible Execution** | Deterministic random seeds and pinned dependencies in `requirements.txt` for consistent results across environments. |

---

## 🏗️ System Architecture

```text
┌──────────────────────┐     ┌───────────────────────────┐     ┌─────────────────────────────┐
│   Raw Merchant Data  │ ──▶ │  Leak Free Feature Eng.   │ ──▶ │   HistGradientBoosting      │
│   (80K+ Merchants)   │     │  (55 Behavioral Features) │     │   (ROC AUC: 0.7159)         │
└──────────────────────┘     └───────────────────────────┘     └──────────────┬──────────────┘
                                                                              │
┌──────────────────────┐     ┌───────────────────────────┐                    ▼
│  Portfolio Margin    │ ◀── │  Profit Optimal Threshold │ ◀── ┌─────────────────────────────┐
│  Protection Decision │     │  Tuning (Cost Matrix)     │     │  Calibrated Default Probs   │
└──────────────────────┘     └───────────────────────────┘     └─────────────────────────────┘
```

---

## 🧪 Feature Engineering (55 Features)

The pipeline transforms raw merchant activity logs into **55 predictive risk signals** grouped across five analytical pillars:

| # | Feature Category | Signals and Risk Indicators Captured |
| :- | :--- | :--- |
| **1** | **Transaction Velocity and Volume** | Rolling transaction counts, gross merchandise value (GMV) trends, and sudden drop offs in processing volume. |
| **2** | **Cash Flow Volatility** | Standard deviation of daily or weekly settlements, payout frequency shifts, and revenue concentration ratios. |
| **3** | **Dispute and Chargeback Stress** | Refund to sales ratios, chargeback acceleration, and customer dispute spikes preceding insolvency. |
| **4** | **Credit Utilization and Exposure** | Outstanding advance to revenue ratios, repayment velocity, and liquidity buffer indicators. |
| **5** | **Merchant Tenure and Stability** | Account age, seasonality adjusted growth rates, and categorical risk encoding. |

---

## 📊 Performance and Business Impact

* **Primary Discrimination Metric:** **`0.7159 ROC AUC`** out of fold validation performance on 80,000+ merchant profiles.
* **Margin Optimization:** Replacing static probability cutoffs with a **profit optimal decision threshold** aligns model predictions directly with portfolio unit economics, filtering out high exposure defaults while preserving profitable merchant volume.
* **Zero Data Leakage:** Verified end to end isolation of validation folds ensures production ready generalization.

---

## 🚀 How to Run

### Prerequisites
* Python `3.9+`
* `pip` package manager

### 1. Clone the Repository
```bash
git clone https://github.com/joseph-akram/merchant-credit-risk-protection.git
cd merchant-credit-risk-protection
```

### 2. Create a Virtual Environment and Install Dependencies
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Execute the Credit Protection Pipeline
```bash
python credit-protection-pipeline.py
```

---

## 📂 Project Structure

```text
merchant-credit-risk-protection/
├── credit-protection-pipeline.py   # Main ML pipeline: preprocessing, 55 features, HGB model & threshold tuning
├── requirements.txt                # Pinned Python dependencies
├── LICENSE                         # MIT License
└── README.md                       # Project documentation
```

---

## 🛠️ Built With

* **[Python 3](https://www.python.org/)** — Core programming language.
* **[Scikit Learn](https://scikit-learn.org/)** — `HistGradientBoostingClassifier`, leak free `Pipeline`, `ColumnTransformer`, and evaluation metrics.
* **[NumPy](https://numpy.org/) and [Pandas](https://pandas.pydata.org/)** — High performance vectorized feature engineering across 80K+ rows.

---

## ⚠️ Disclaimer

This repository demonstrates an analytical credit risk modeling and threshold optimization pipeline for research, portfolio, and educational purposes. Production deployment in regulated financial environments requires institution specific calibration, fair lending compliance auditing, and ongoing drift monitoring.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome.
1. Fork the repository.
2. Create your feature branch (`git checkout -b feature/threshold-visualization`).
3. Commit your changes (`git commit -m 'Add profit curve visualization'`).
4. Push to the branch (`git push origin feature/threshold-visualization`).
5. Open a Pull Request.

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Joseph Akram**
* **GitHub:** [@joseph-akram](https://github.com/joseph-akram)
* **LinkedIn:** [linkedin.com/in/josephakram](https://www.linkedin.com/in/josephakram)

If this project sparked an idea, helped your workflow, or caught your eye, drop a ⭐ on the repo and hit **Follow** for more builds in machine learning and risk analytics.
