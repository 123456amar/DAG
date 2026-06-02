# 🌿 Eco-Friendly Leaf Cutlery — Business Data Analytics Dashboard

**MGB QTT 206 · Data Analytics · Project-Based Learning (Group Submission)**

An end-to-end decision-support dashboard that turns a **2,000-respondent
consumer survey** into segments, predictions, association rules and a demand
forecast for a sustainable disposable-cutlery brand. Built in Streamlit and
deployable to Streamlit Community Cloud directly from GitHub.

---

## What it does (mapped to Unit Learning Outcomes)

| Tab | Technique | ULO |
|-----|-----------|-----|
| **Executive Overview** | KPIs + driver analysis (correlation) | A |
| **Exploratory Analysis** | Distributions, box plots, heatmaps, correlation matrix | A, B |
| **Customer Segments** | K-Means + Elbow & Silhouette diagnostics + PCA + personas | D |
| **Purchase Prediction** | Logistic Regression, **Decision Tree**, Random Forest, Gradient Boosting (head-to-head), ROC, confusion matrix, feature importance | C, D |
| **Spend Prediction** | Ridge & Random Forest regression (CLV support) | B, E |
| **Market Basket** | **Apriori** association rules on a true behavioural basket | D |
| **Demand Forecast** | Moving Average, Linear Trend, **Holt's Exponential Smoothing** | E |
| **Customer Scorer** | Real-time interactive purchase-probability scorer | C |

## Models implemented
- **Classification:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
- **Clustering:** K-Means (with elbow + silhouette model selection)
- **Regression:** Ridge, Random Forest Regressor
- **Association rule mining:** Apriori (support / confidence / lift)
- **Forecasting:** Moving Average, OLS Linear Trend, Holt's linear smoothing

## Key analytical decisions
- **Honest validation.** Tree models hit ~100% on this *synthetic* data, so we
  report **Logistic Regression (~91%, AUC ~0.98)** and 5-fold cross-validated F1
  as the realistic, generalisable benchmark.
- **Valid Market Basket Analysis.** The raw `Preferred_Product` column is
  single-choice, so naive Apriori is degenerate. We instead build a genuine
  transactional basket of co-occurring behavioural tags (eco-awareness, online
  habit, spend tier, event frequency, product, intent) — producing meaningful
  rules such as *Frequent_Events + Eco_High → purchase* (lift ≈ 2.9).
- **Real regression target.** Spend prediction replaces the original placeholder
  that incorrectly fit a linear model on a binary outcome.

## Dataset
`leaf_cutlery_dataset.csv` — 2,000 rows, 8 columns, no missing values:
`Age, Income, Eco_Awareness, Event_Frequency, Online_Shopper,
Preferred_Product, Monthly_Spend, Purchase_Intent`.
You can also upload your own CSV with the same schema via the sidebar.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push these files (flat, in the repo root) to a **public GitHub repo**:
   `app.py`, `requirements.txt`, `leaf_cutlery_dataset.csv`, `README.md`
2. Go to **share.streamlit.io → New app**, pick the repo/branch, set
   **Main file path = `app.py`**, and click **Deploy**.
3. The pinned `requirements.txt` reproduces the exact tested environment.

## Project structure (flat — ready for GitHub)
```
app.py                     # the full dashboard
requirements.txt           # pinned, deploy-tested dependencies
leaf_cutlery_dataset.csv   # survey data
README.md                  # this file
```
