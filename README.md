<div align="center">

# 💳 Merchant Credit Risk Protection (MDPS)

**AI-Driven Merchant Default & Credit Exposure Protection System**

*An end-to-end, leak-free machine learning pipeline engineered across 80,000+ merchants using 55 behavioral & transactional features, HistGradientBoosting (`0.7159 ROC AUC`), and profit-optimal decision threshold tuning for portfolio margin protection.*

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-HistGradientBoosting-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![ROC AUC](https://img.shields.io/badge/ROC_AUC-0.7159-2EA44F?style=for-the-badge)](#performance--business-impact)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

[Overview](#-overview) · [Key Features](#-key-features) · [System Architecture](#-system-architecture) · [Feature Engineering](#-feature-engineering-55-features) · [How to Run](#-how-to-run) · [Author](#-author)

</div>

---

## 📖 Overview

**Merchant Credit Risk Protection (MDPS)** is an enterprise-grade credit risk modeling and decision-optimization framework designed for fintech lenders, payment processors, and B2B credit providers. 

Evaluating merchant creditworthiness requires balancing **default prevention** against **revenue retention**. Traditional credit models optimize purely for statistical accuracy without accounting for asymmetric financial costs (where a false negative causes full principal default loss, while a false positive sacrifices merchant transaction fees). MDPS solves this by combining **55 domain-engineered features**, strict **leak-free cross-validation**, and **cost-sensitive threshold optimization** to maximize net portfolio margin.

It is built to serve three core use cases:
- **Risk & Underwriting Teams** looking to automate merchant credit limit decisions and flag early default signals.
- **Data Scientists & ML Engineers** seeking a clean, leak-free tabular modeling benchmark with business-aligned threshold tuning.
- **Portfolio Managers** evaluating trade-offs between approval rates, expected credit loss (ECL), and net profit margins.

---

## ✨ Key Features

### 🧠 Core Machine Learning & Risk Engine
- **Leak-Free Pipeline Architecture:** All preprocessing, imputations, target/frequency encodings, and scaling are strictly encapsulated within Scikit-Learn `Pipeline` and `ColumnTransformer` objects to guarantee zero data leakage between training and validation folds.
- **55 Domain-Engineered Features:** Captures temporal velocity, cash-flow volatility, chargeback ratios, seasonality shifts, and merchant liquidity stress indicators across **80,000+ merchant records**.
- **High-Efficiency Gradient Boosting:** Powered by `HistGradientBoostingClassifier`, natively handling missing values, non-linear feature interactions, and large tabular scales with fast execution.
- **Profit-Optimal Decision Thresholding:** Moves beyond the naive `0.50` probability cutoff by simulating portfolio economics across threshold intervals to pinpoint the exact operating point that maximizes net margin.

### 🛠️ Operational Capabilities
| Component | Description |
| :--- | :--- |
| **End-to-End Pipeline (`credit-protection-pipeline.py`)** | Modular script executing data ingestion, feature generation, model training, evaluation, and threshold optimization. |
| **Imbalance & Calibration Handling** | Evaluates probability calibration (`Brier Score` / `ROC AUC` / `PR AUC`) to ensure predicted default probabilities reflect true empirical risk. |
| **Cost-Matrix Margin Simulator** | Translates confusion matrix outcomes (TP, FP, TN, FN) directly into dollar/margin impact for executive decision-making. |
| **Reproducible Execution** | Deterministic random seeds and pinned dependencies in `requirements.txt` for consistent results across environments. |

---

## 🏗️ System Architecture

```text
┌──────────────────────┐     ┌───────────────────────────┐     ┌─────────────────────────────┐
│   Raw Merchant Data  │ ──▶ │  Leak-Free Feature Eng.   │ ──▶ │   HistGradientBoosting      │
│   (80K+ Merchants)   │     │  (55 Behavioral Features) │     │   (ROC AUC: 0.7159)         │
└──────────────────────┘     └───────────────────────────┘     └──────────────┬──────────────┘
                                                                              │
┌──────────────────────┐     ┌───────────────────────────┐                    ▼
│  Portfolio Margin    │ ◀── │  Profit-Optimal Threshold │ ◀── ┌─────────────────────────────┐
│  Protection Decision │     │  Tuning (Cost Matrix)     │     │  Calibrated Default Probs   │
└──────────────────────┘     └───────────────────────────┘     └─────────────────────────────┘



---

## 👤 Author

**Joseph Akram**
* **GitHub:** [@joseph-akram](https://github.com/joseph-akram)

If this project sparked an idea, helped your workflow, or caught your eye, drop a ⭐ on the repo and hit **Follow** for more builds in machine learning and risk analytics.
