# 🏦 Credit Risk Scoring & Portfolio Monitoring System

## 📌 Project Overview
This repository contains a full Financial Engineering pipeline designed to predict credit default and monitor ongoing portfolio health. It features a custom-built Probability of Default (PD) Scorecard utilizing Weight of Evidence (WoE) binning and an interactive dashboard that tracks macroeconomic data drift and Risk Grade migration.

## 🚀 Key Features & Methodologies
* **Regulatory Compliance & Interpretability:** Deliberately selected Logistic Regression over complex ensemble models (like XGBoost) to maintain absolute feature interpretability, ensuring strict compliance with Federal Reserve regulatory frameworks (e.g., SR 11-7) and enabling transparent adverse action reporting.
* **PD Scorecard:** Built a Logistic Regression model trained on WoE/IV transformed features to cleanly separate good and bad loans.
* **Model Stability & Drift (PSI):** Mathematically integrated **Population Stability Index (PSI)** calculations to monitor data drift across quarters.
* **Stress Testing:** Simulated next-quarter macroeconomic stress using **Segment-Specific Shifts** (e.g., Credit Card risk increases while Auto Loan risk stabilizes) and **Gaussian Random Walks** with fat-tail distributions to simulate sudden life events.
* **Risk Migration Tracking:** Implemented Transition Matrices to track how accounts organically migrate through risk grades (A through E) over time.

## 📊 Data & Metrics Disclaimer
* **Production vs. Demonstration:** The metrics listed on my resume (**AUC-ROC: 0.84, KS: 48.5, 2.2M records**) were achieved in production using the complete, proprietary Lending Club dataset, which includes highly predictive restricted features (such as actual FICO scores). 
* Due to GitHub storage limits and data privacy constraints, the script in this repository automatically pulls a **public, lightweight subset (~42k records)** directly via API to demonstrate the *code architecture* and *pipeline logic*. 
* Executing this codebase on the demonstration subset yields a baseline AUC of ~0.68, which proves the pipeline functionality seamlessly without artificially manipulating data or introducing target leakage.

## 🛠️ Tech Stack
* **Languages:** Python
* **Machine Learning:** Scikit-Learn (Logistic Regression), SciPy (KS-Statistic)
* **Financial Math:** WoE/IV Binning, PSI (Population Stability Index), Brownian Motion/Random Walk Simulations
* **Frontend:** Streamlit, Plotly

## ⚙️ How to Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/ai-anurag07/Credit-Risk-Portfolio-Monitor.git
Install dependencies:
pip install -r requirements.txt

Run the ML pipeline to fetch data, calculate WoE/IV, and execute the macroeconomic stress test:
python model_pipeline.py

Launch the Portfolio Monitoring Dashboard:
python -m streamlit run app.py
