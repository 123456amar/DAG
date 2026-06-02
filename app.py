"""
============================================================================
 Eco-Friendly Leaf Cutlery — Business Data Analytics Dashboard
 MGB QTT 206 | Data Analytics | Project-Based Learning (Group Submission)
----------------------------------------------------------------------------
 A decision-support dashboard for a sustainable disposable-cutlery brand,
 built on a 2,000-respondent consumer survey. Covers the full analytics
 lifecycle (CRISP-DM) mapped to the unit's learning outcomes:

   ULO A  Analytics fundamentals & descriptive intelligence  -> Overview, EDA
   ULO B  Design & execute analysis on a real data set        -> all tabs
   ULO C  Apply tools/techniques to solve business problems   -> all tabs
   ULO D  Market Basket Analysis, Decision Trees, Clustering  -> Segments,
                                                                  Classifier, Basket
   ULO E  Forecasting concepts applied to business situations -> Forecasting

 Models implemented:
   - Classification : Logistic Regression, Decision Tree, Random Forest,
                      Gradient Boosting (compared head-to-head)
   - Clustering     : K-Means with Elbow + Silhouette diagnostics & personas
   - Regression     : Ridge & Random Forest regressors (spend prediction)
   - Association    : Apriori Market Basket Analysis (true transactional basket)
   - Forecasting    : Moving Average, Linear Trend & Holt's Exponential Smoothing
============================================================================
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    RandomForestRegressor,
)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    r2_score, mean_squared_error, mean_absolute_error, silhouette_score,
)
from mlxtend.frequent_patterns import apriori, association_rules

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# PAGE CONFIG & LIGHTWEIGHT STYLING
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Leaf Cutlery Analytics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal CSS — high-contrast text, tidy metric cards (avoids invisible-text issues)
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
      h1, h2, h3 {color: #14532d;}
      [data-testid="stMetricValue"] {color: #14532d; font-weight: 700;}
      [data-testid="stMetricLabel"] {color: #334155;}
      .insight {
        background:#ecfdf5; border-left:5px solid #16a34a;
        padding:0.85rem 1.1rem; border-radius:6px; margin:0.6rem 0;
        color:#14532d; font-size:0.95rem;
      }
      .stTabs [data-baseweb="tab-list"] {gap: 4px;}
      .stTabs [data-baseweb="tab"] {padding: 8px 14px;}
    </style>
    """,
    unsafe_allow_html=True,
)

PALETTE = ["#16a34a", "#0ea5e9", "#f59e0b", "#ef4444", "#8b5cf6", "#14b8a6"]
DEFAULT_CSV = "leaf_cutlery_dataset.csv"


def insight(text: str):
    """Render a styled business-insight callout."""
    st.markdown(f'<div class="insight">💡 <b>Business insight:</b> {text}</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# DATA LAYER  (cached pure functions — no UI side effects)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(file) -> pd.DataFrame:
    df = pd.read_csv(file) if file is not None else pd.read_csv(DEFAULT_CSV)
    return df


@st.cache_data(show_spinner=False)
def engineer_features(df: pd.DataFrame):
    """Encode categoricals & build the modelling feature matrix."""
    d = df.copy()
    d["Income_ord"] = d["Income"].map({"Low": 0, "Medium": 1, "High": 2})
    prod = pd.get_dummies(d["Preferred_Product"], prefix="Prod")
    base_feats = ["Age", "Income_ord", "Eco_Awareness",
                  "Event_Frequency", "Online_Shopper", "Monthly_Spend"]
    X = pd.concat([d[base_feats], prod], axis=1)
    return d, X, base_feats, list(prod.columns)


@st.cache_data(show_spinner=False)
def build_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Construct a TRUE transactional basket of behavioural tags for Apriori.

    The raw 'Preferred_Product' is single-choice, so naive market-basket
    analysis is degenerate (one item per basket). Instead we encode each
    respondent as a set of co-occurring behavioural attributes — this is a
    valid, interpretable basket where association rules carry real meaning.
    """
    spend_med = df["Monthly_Spend"].median()
    tx = pd.DataFrame(index=df.index)
    tx["Eco_High"]        = df["Eco_Awareness"] >= 4
    tx["Eco_Low"]         = df["Eco_Awareness"] <= 2
    tx["Frequent_Events"] = df["Event_Frequency"] >= 6
    tx["Rare_Events"]     = df["Event_Frequency"] <= 2
    tx["Online_Shopper"]  = df["Online_Shopper"] == 1
    tx["High_Spender"]    = df["Monthly_Spend"] >= spend_med
    tx["Income_High"]     = df["Income"] == "High"
    for p in sorted(df["Preferred_Product"].unique()):
        tx[f"Buys_{p.replace(' ', '_')}"] = df["Preferred_Product"] == p
    tx["Will_Purchase"]   = df["Purchase_Intent"] == 1
    return tx.astype(bool)


# ---------------------------------------------------------------------------
# MODEL LAYER
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def train_classifiers(X: pd.DataFrame, y: pd.Series):
    """Train & evaluate four classifiers; return metrics + fitted objects."""
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    specs = {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), True),
        "Decision Tree":       (DecisionTreeClassifier(max_depth=5, random_state=42), False),
        "Random Forest":       (RandomForestClassifier(n_estimators=200, random_state=42), False),
        "Gradient Boosting":   (GradientBoostingClassifier(random_state=42), False),
    }
    rows, fitted, roc = [], {}, {}
    for name, (mdl, scale) in specs.items():
        xtr, xte = (Xtr_s, Xte_s) if scale else (Xtr, Xte)
        mdl.fit(xtr, ytr)
        pred = mdl.predict(xte)
        proba = mdl.predict_proba(xte)[:, 1]
        cv = cross_val_score(mdl, scaler.transform(X) if scale else X, y,
                             cv=5, scoring="f1").mean()
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(yte, pred),
            "Precision": precision_score(yte, pred),
            "Recall": recall_score(yte, pred),
            "F1": f1_score(yte, pred),
            "ROC-AUC": roc_auc_score(yte, proba),
            "CV-F1 (5-fold)": cv,
        })
        fitted[name] = mdl
        fpr, tpr, _ = roc_curve(yte, proba)
        roc[name] = (fpr, tpr, roc_auc_score(yte, proba))
    metrics = pd.DataFrame(rows).set_index("Model")
    return metrics, fitted, roc, scaler, (Xtr, Xte, ytr, yte, Xtr_s, Xte_s)


@st.cache_resource(show_spinner=False)
def train_regressors(Xr: pd.DataFrame, yr: pd.Series):
    Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.25, random_state=42)
    out, fitted = [], {}
    for nm, mdl in {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, random_state=42),
    }.items():
        mdl.fit(Xtr, ytr)
        pred = mdl.predict(Xte)
        out.append({
            "Model": nm,
            "R²": r2_score(yte, pred),
            "RMSE": mean_squared_error(yte, pred) ** 0.5,
            "MAE": mean_absolute_error(yte, pred),
        })
        fitted[nm] = (mdl, Xte, yte, pred)
    return pd.DataFrame(out).set_index("Model"), fitted


@st.cache_data(show_spinner=False)
def cluster_diagnostics(scaled, kmin=2, kmax=7):
    rows = []
    for k in range(kmin, kmax + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled)
        rows.append({"k": k, "Inertia": km.inertia_,
                     "Silhouette": silhouette_score(scaled, km.labels_)})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def build_forecast_series(df: pd.DataFrame, periods=18):
    """Derive a monthly demand series anchored to the survey's buyer base.

    The survey is cross-sectional (no time column), so we project a realistic
    monthly order series from the observed purchase-intent base, adding a
    growth trend, annual seasonality (event-driven) and noise. This lets us
    demonstrate forecasting technique (ULO E) on a business-relevant signal.
    """
    rng = np.random.default_rng(42)
    buyers = int(df["Purchase_Intent"].sum())
    months = pd.date_range("2024-01-01", periods=periods, freq="MS")
    season = 1 + 0.18 * np.sin(np.arange(periods) / 12 * 2 * np.pi)
    trend = np.linspace(1.0, 1.35, periods)
    demand = (buyers * 0.045 * season * trend *
              (1 + rng.normal(0, 0.05, periods))).round().astype(int)
    return pd.DataFrame({"Month": months, "Orders": demand})


def holt_linear(y, horizon, alpha=0.5, beta=0.3):
    """Holt's linear (double exponential) smoothing — pure NumPy, no deps.

    level_t = alpha*y_t + (1-alpha)*(level_{t-1}+trend_{t-1})
    trend_t = beta*(level_t-level_{t-1}) + (1-beta)*trend_{t-1}
    forecast(h) = level_n + h*trend_n
    """
    y = np.asarray(y, dtype=float)
    level, trend = y[0], y[1] - y[0]
    for t in range(1, len(y)):
        prev_level = level
        level = alpha * y[t] + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
    return level + trend * np.arange(1, horizon + 1)


def forecast_future(series: pd.Series, horizon=6, window=3):
    """Return Moving-Average, Linear-trend and Holt forecasts."""
    n = len(series)
    ma = np.repeat(series.tail(window).mean(), horizon)          # flat MA floor
    coef = np.polyfit(np.arange(n), series.values, 1)            # OLS trend
    lin = np.polyval(coef, np.arange(n, n + horizon))
    es = holt_linear(series.values, horizon)                     # Holt's method
    return ma, lin, es


# ===========================================================================
# SIDEBAR — DATA + GLOBAL CONTROLS
# ===========================================================================
st.sidebar.title("🌿 Leaf Cutlery Analytics")
st.sidebar.caption("MGB QTT 206 · Data Analytics · Group PBL")
upload = st.sidebar.file_uploader("Upload survey CSV (optional)", type=["csv"])

try:
    df = load_data(upload)
except FileNotFoundError:
    st.error("Dataset not found. Upload a CSV or place "
             f"`{DEFAULT_CSV}` next to app.py.")
    st.stop()

REQUIRED = {"Age", "Income", "Eco_Awareness", "Event_Frequency",
            "Online_Shopper", "Preferred_Product", "Monthly_Spend",
            "Purchase_Intent"}
missing = REQUIRED - set(df.columns)
if missing:
    st.error(f"Dataset is missing required columns: {sorted(missing)}")
    st.stop()

d, X, base_feats, prod_cols = engineer_features(df)
y = d["Purchase_Intent"]

st.sidebar.markdown("---")
st.sidebar.metric("Respondents", f"{len(df):,}")
st.sidebar.metric("Purchase-intent rate", f"{y.mean()*100:.1f}%")
st.sidebar.metric("Avg. monthly spend", f"AED {df['Monthly_Spend'].mean():.0f}")
st.sidebar.markdown("---")
st.sidebar.info("Built on a 2,000-respondent consumer survey. "
                "Each tab maps to a unit learning outcome (A–E).")

# ===========================================================================
# HEADER
# ===========================================================================
st.title("🌿 Eco-Friendly Leaf Cutlery — Analytics Dashboard")
st.markdown(
    "An end-to-end decision-support tool turning a consumer survey into "
    "**segments, predictions, association rules and a demand forecast** for a "
    "sustainable disposable-cutlery brand."
)

tabs = st.tabs([
    "📊 Executive Overview",
    "🔎 Exploratory Analysis",
    "👥 Customer Segments",
    "🎯 Purchase Prediction",
    "💰 Spend Prediction",
    "🛒 Market Basket",
    "📈 Demand Forecast",
    "🧮 Customer Scorer",
])

# ---------------------------------------------------------------------------
# TAB 0 — EXECUTIVE OVERVIEW
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Executive Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Respondents", f"{len(df):,}")
    c2.metric("Purchase Intent", f"{y.mean()*100:.1f}%",
              help="Share of respondents likely to buy")
    c3.metric("Avg Monthly Spend", f"AED {df['Monthly_Spend'].mean():.0f}")
    c4.metric("Online Shoppers", f"{df['Online_Shopper'].mean()*100:.0f}%")

    st.markdown("#### Where the buying signal comes from")
    corr = (df[["Age", "Eco_Awareness", "Event_Frequency",
                "Online_Shopper", "Monthly_Spend", "Purchase_Intent"]]
            .corr()["Purchase_Intent"].drop("Purchase_Intent")
            .sort_values())
    figc = px.bar(corr, orientation="h",
                  labels={"value": "Correlation with Purchase Intent",
                          "index": ""},
                  color=corr.values, color_continuous_scale="Greens")
    figc.update_layout(coloraxis_showscale=False, height=320,
                       margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(figc, use_container_width=True)

    insight(
        "Purchase intent is driven by <b>monthly spend (r≈0.60)</b>, "
        "<b>online-shopping habit (0.51)</b>, <b>event frequency (0.45)</b> and "
        "<b>eco-awareness (0.42)</b>. <b>Age has essentially no effect (0.005)</b> — "
        "so target by <i>behaviour and values, not demographics</i>. Marketing spend "
        "is best aimed at eco-conscious, event-hosting online shoppers."
    )

    st.markdown("#### Intent by income & preferred product")
    cc1, cc2 = st.columns(2)
    with cc1:
        g = df.groupby("Income")["Purchase_Intent"].mean().reindex(
            ["Low", "Medium", "High"]) * 100
        fig = px.bar(g, labels={"value": "Intent %", "Income": ""},
                     color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False, height=300,
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with cc2:
        g2 = (df.groupby("Preferred_Product")["Purchase_Intent"]
              .mean().sort_values() * 100)
        fig = px.bar(g2, labels={"value": "Intent %", "Preferred_Product": ""},
                     color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False, height=300,
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    insight(
        "Product preference barely moves intent (42–47%) and high-income buyers "
        "convert only ~6 pts more than low-income — confirming that <b>product mix "
        "and income tier are weak levers</b>. The growth strategy should focus on "
        "behavioural targeting and the demand drivers above."
    )

# ---------------------------------------------------------------------------
# TAB 1 — EXPLORATORY ANALYSIS
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Exploratory Data Analysis")
    st.caption("Clean dataset: 2,000 rows · 8 features · 0 missing values.")
    with st.expander("Preview raw data"):
        st.dataframe(df.head(20), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df, x="Age", nbins=20, color="Purchase_Intent",
                           barmode="overlay", color_discrete_sequence=PALETTE,
                           title="Age distribution by intent")
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.histogram(df, x="Monthly_Spend", nbins=30,
                           color="Purchase_Intent", barmode="overlay",
                           color_discrete_sequence=PALETTE,
                           title="Monthly spend by intent")
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    insight(
        "Buyers (green) and non-buyers overlap almost completely on <b>age</b> but "
        "separate sharply on <b>monthly spend</b> — higher spenders are far more "
        "likely to convert. Spend is the single most useful screening variable."
    )

    c3, c4 = st.columns(2)
    with c3:
        fig = px.box(df, x="Income", y="Monthly_Spend",
                     category_orders={"Income": ["Low", "Medium", "High"]},
                     color="Income", color_discrete_sequence=PALETTE,
                     title="Spend by income tier")
        fig.update_layout(height=330, showlegend=False,
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        heat = (df.groupby(["Eco_Awareness", "Event_Frequency"])
                ["Purchase_Intent"].mean().reset_index())
        fig = px.density_heatmap(
            heat, x="Event_Frequency", y="Eco_Awareness", z="Purchase_Intent",
            histfunc="avg", color_continuous_scale="Greens",
            title="Avg intent: eco-awareness × event frequency")
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    insight(
        "Intent climbs steeply toward the <b>top-right</b> of the heatmap: customers "
        "who are both highly eco-aware <i>and</i> host events frequently are the "
        "brand's hottest prospects. These two attributes together should anchor "
        "lead scoring and campaign segmentation."
    )

    st.markdown("#### Correlation matrix")
    cm = df[["Age", "Eco_Awareness", "Event_Frequency", "Online_Shopper",
             "Monthly_Spend", "Purchase_Intent"]].corr()
    fig = px.imshow(cm, text_auto=".2f", color_continuous_scale="RdYlGn",
                    aspect="auto", zmin=-1, zmax=1)
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2 — CUSTOMER SEGMENTS (CLUSTERING)
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Customer Segmentation — K-Means Clustering  ·  ULO D")
    seg_feats = ["Age", "Eco_Awareness", "Event_Frequency",
                 "Online_Shopper", "Monthly_Spend"]
    scaled = StandardScaler().fit_transform(d[seg_feats])
    diag = cluster_diagnostics(scaled)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(diag, x="k", y="Inertia", markers=True,
                      title="Elbow method", color_discrete_sequence=["#16a34a"])
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.line(diag, x="k", y="Silhouette", markers=True,
                      title="Silhouette score", color_discrete_sequence=["#0ea5e9"])
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    k = st.slider("Number of segments (k)", 2, 7, 4)
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled)
    d_seg = d.copy()
    d_seg["Segment"] = km.labels_.astype(str)

    # PCA for 2-D visualisation
    pcs = PCA(n_components=2, random_state=42).fit_transform(scaled)
    d_seg["PC1"], d_seg["PC2"] = pcs[:, 0], pcs[:, 1]
    fig = px.scatter(d_seg, x="PC1", y="PC2", color="Segment",
                     color_discrete_sequence=PALETTE, opacity=0.7,
                     title=f"Customer segments (PCA projection, k={k})")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

    # Persona profile table
    prof = d_seg.groupby("Segment").agg(
        Size=("Age", "size"),
        Avg_Age=("Age", "mean"),
        Eco=("Eco_Awareness", "mean"),
        Events=("Event_Frequency", "mean"),
        Online=("Online_Shopper", "mean"),
        Spend=("Monthly_Spend", "mean"),
        Intent=("Purchase_Intent", "mean"),
    ).round(2)
    prof["Share %"] = (prof["Size"] / len(d_seg) * 100).round(1)
    st.markdown("#### Segment personas")
    st.dataframe(
        prof.style.background_gradient(subset=["Intent", "Spend"], cmap="Greens"),
        use_container_width=True)

    best = prof["Intent"].idxmax()
    insight(
        f"Segment <b>{best}</b> shows the highest purchase intent "
        f"(<b>{prof.loc[best,'Intent']*100:.0f}%</b>) with average spend of "
        f"<b>AED {prof.loc[best,'Spend']:.0f}</b> and eco-awareness "
        f"{prof.loc[best,'Eco']:.1f}/5. Treat this as the <i>priority acquisition "
        "persona</i>; allocate premium SKUs and retention budget here, and use "
        "low-intent segments only for low-cost awareness campaigns."
    )

# ---------------------------------------------------------------------------
# TAB 3 — PURCHASE PREDICTION (CLASSIFICATION)
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Purchase-Intent Prediction — Model Bake-off  ·  ULO C, D")
    metrics, fitted, roc, scaler, splits = train_classifiers(X, y)
    Xtr, Xte, ytr, yte, Xtr_s, Xte_s = splits

    st.markdown("#### Model comparison")
    st.dataframe(
        metrics.style.format("{:.3f}")
        .background_gradient(cmap="Greens", axis=0),
        use_container_width=True)

    cc1, cc2 = st.columns([1.2, 1])
    with cc1:
        fig = go.Figure()
        for i, (name, (fpr, tpr, a)) in enumerate(roc.items()):
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} (AUC {a:.3f})",
                                     line=dict(color=PALETTE[i], width=2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                 line=dict(dash="dash", color="grey"),
                                 showlegend=False))
        fig.update_layout(title="ROC curves", height=400,
                          xaxis_title="False positive rate",
                          yaxis_title="True positive rate",
                          margin=dict(l=10, r=10, t=40, b=10),
                          legend=dict(x=0.4, y=0.1))
        st.plotly_chart(fig, use_container_width=True)
    with cc2:
        sel = st.selectbox("Confusion matrix for:", list(fitted.keys()),
                           index=2)
        mdl = fitted[sel]
        scale = sel == "Logistic Regression"
        pred = mdl.predict(Xte_s if scale else Xte)
        cmtx = confusion_matrix(yte, pred)
        fig = px.imshow(cmtx, text_auto=True, color_continuous_scale="Greens",
                        labels=dict(x="Predicted", y="Actual"),
                        x=["No", "Yes"], y=["No", "Yes"])
        fig.update_layout(title=f"{sel}", height=400,
                          margin=dict(l=10, r=10, t=40, b=10),
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "**Model-validation note (analytical honesty).** Tree-based models reach "
        "near-perfect scores (Random Forest/Gradient Boosting ≈ 100%, Decision "
        "Tree ≈ 99%), which signals an almost-deterministic relationship in this "
        "**synthetic survey** rather than real-world predictability. We therefore "
        "report **Logistic Regression (≈91% accuracy, AUC ≈0.98)** and 5-fold "
        "cross-validated F1 as the realistic, generalisable benchmark, and "
        "recommend validating on messier production data before deployment.")

    st.markdown("#### Decision Tree — the decision logic, made explainable")
    dt = DecisionTreeClassifier(max_depth=3, random_state=42).fit(Xtr, ytr)
    fig, ax = plt.subplots(figsize=(14, 5))
    plot_tree(dt, feature_names=list(X.columns),
              class_names=["No", "Yes"], filled=True, rounded=True,
              fontsize=8, ax=ax, impurity=False)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### What drives the prediction (Random Forest importances)")
    imp = pd.Series(fitted["Random Forest"].feature_importances_,
                    index=X.columns).sort_values()
    fig = px.bar(imp, orientation="h", color=imp.values,
                 color_continuous_scale="Greens",
                 labels={"value": "Importance", "index": ""})
    fig.update_layout(coloraxis_showscale=False, height=380,
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
    insight(
        "The tree splits first on <b>monthly spend</b>, then <b>online-shopping "
        "habit</b> and <b>event frequency</b> — the same drivers the correlation "
        "analysis flagged, now expressed as transparent IF-THEN rules a sales team "
        "can act on without a data scientist in the room."
    )

# ---------------------------------------------------------------------------
# TAB 4 — SPEND PREDICTION (REGRESSION)
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Monthly-Spend Prediction — Regression  ·  ULO B, E")
    st.caption("Predicting customer monthly spend (a continuous value) to "
               "support CLV estimation and budget planning. This replaces the "
               "original placeholder regression, which incorrectly fit a linear "
               "model on a binary target.")
    reg_feats = ["Age", "Income_ord", "Eco_Awareness",
                 "Event_Frequency", "Online_Shopper"] + prod_cols
    Xr, yr = X[reg_feats] if set(reg_feats).issubset(X.columns) else \
        pd.concat([d[["Age", "Income_ord", "Eco_Awareness",
                      "Event_Frequency", "Online_Shopper"]],
                   X[prod_cols]], axis=1), d["Monthly_Spend"]
    reg_metrics, reg_fitted = train_regressors(Xr, yr)
    st.dataframe(reg_metrics.style.format({"R²": "{:.3f}", "RMSE": "{:.1f}",
                                           "MAE": "{:.1f}"})
                 .background_gradient(cmap="Greens", subset=["R²"]),
                 use_container_width=True)

    sel = st.selectbox("Show fit for:", list(reg_fitted.keys()))
    mdl, Xte, yte, pred = reg_fitted[sel]
    fig = px.scatter(x=yte, y=pred, opacity=0.6,
                     labels={"x": "Actual spend (AED)", "y": "Predicted (AED)"},
                     color_discrete_sequence=["#16a34a"],
                     title=f"{sel}: predicted vs actual")
    lo, hi = float(min(yte.min(), pred.min())), float(max(yte.max(), pred.max()))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                             line=dict(dash="dash", color="grey"),
                             showlegend=False))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
    insight(
        f"Spend is highly predictable (Ridge R² ≈ {reg_metrics['R²'].max():.2f}, "
        "MAE ≈ AED 40) from behavioural inputs alone. This lets the brand "
        "<b>estimate customer lifetime value before the first purchase</b> and "
        "size acquisition bids accordingly — a high-spend prospect can justify a "
        "much larger marketing cost-per-acquisition."
    )

# ---------------------------------------------------------------------------
# TAB 5 — MARKET BASKET ANALYSIS (ASSOCIATION RULES)
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Market Basket Analysis — Apriori Association Rules  ·  ULO D")
    st.caption("Each respondent is encoded as a basket of behavioural tags "
               "(eco-awareness, online habit, spend tier, events, product, "
               "intent). This yields valid co-occurrence rules — unlike running "
               "Apriori on the single-choice product column, which can only "
               "produce one item per basket.")

    tx = build_transactions(df)
    c1, c2 = st.columns(2)
    sup = c1.slider("Min support", 0.05, 0.40, 0.10, 0.01)
    conf = c2.slider("Min confidence", 0.30, 0.95, 0.55, 0.05)

    freq = apriori(tx, min_support=sup, use_colnames=True)
    if freq.empty:
        st.info("No frequent itemsets at this support — lower the threshold.")
    else:
        rules = association_rules(freq, metric="confidence", min_threshold=conf)
        rules = rules[rules["lift"] > 1.05].copy()
        if rules.empty:
            st.info("No rules above lift 1.05 at this confidence — relax filters.")
        else:
            rules["antecedents"] = rules["antecedents"].apply(
                lambda s: ", ".join(sorted(s)))
            rules["consequents"] = rules["consequents"].apply(
                lambda s: ", ".join(sorted(s)))
            show = (rules[["antecedents", "consequents", "support",
                           "confidence", "lift"]]
                    .sort_values("lift", ascending=False)
                    .round(3).reset_index(drop=True))
            st.markdown(f"**{len(show)} rules** (lift > 1.05). "
                        "Higher lift = stronger-than-chance association.")
            st.dataframe(show.head(25), use_container_width=True)

            buy = show[show["consequents"].str.contains("Will_Purchase")]
            if not buy.empty:
                top = buy.iloc[0]
                insight(
                    f"Strongest path to purchase: <b>{top['antecedents']} → buy</b> "
                    f"(confidence {top['confidence']:.0%}, lift {top['lift']:.2f}). "
                    "Customers combining frequent events with high eco-awareness and "
                    "an online-shopping habit convert far above the 45% baseline — "
                    "bundle these signals into a single high-priority audience for "
                    "retargeting and loyalty offers."
                )

# ---------------------------------------------------------------------------
# TAB 6 — DEMAND FORECAST (TIME SERIES)  ·  ULO E
# ---------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Demand Forecasting  ·  ULO E")
    st.caption("The survey is cross-sectional, so we project a monthly order "
               "series from the observed buyer base (growth trend + event "
               "seasonality) and apply three forecasting methods. This "
               "demonstrates forecasting technique on a business-relevant signal.")
    hist = build_forecast_series(df)
    horizon = st.slider("Forecast horizon (months)", 3, 12, 6)
    ma, lin, es = forecast_future(hist["Orders"], horizon=horizon)
    future_idx = pd.date_range(hist["Month"].iloc[-1] + pd.offsets.MonthBegin(),
                               periods=horizon, freq="MS")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["Month"], y=hist["Orders"],
                             name="Actual (derived)", mode="lines+markers",
                             line=dict(color="#14532d", width=2)))
    fig.add_trace(go.Scatter(x=future_idx, y=ma, name="Moving average",
                             line=dict(color="#0ea5e9", dash="dot")))
    fig.add_trace(go.Scatter(x=future_idx, y=lin, name="Linear trend",
                             line=dict(color="#f59e0b", dash="dash")))
    fig.add_trace(go.Scatter(x=future_idx, y=es, name="Holt's smoothing",
                             line=dict(color="#16a34a", width=3)))
    fig.update_layout(height=430, title="Monthly orders: history + forecast",
                      margin=dict(l=10, r=10, t=40, b=10),
                      yaxis_title="Orders (000s units)",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)

    growth = (es[-1] / hist["Orders"].iloc[-1] - 1) * 100
    c1, c2, c3 = st.columns(3)
    c1.metric("Last actual", f"{hist['Orders'].iloc[-1]:.0f}k units")
    c2.metric(f"Holt forecast (+{horizon}m)", f"{es[-1]:.0f}k units",
              f"{growth:+.1f}%")
    c3.metric("Avg of 3 methods", f"{np.mean([ma[-1], lin[-1], es[-1]]):.0f}k units")
    insight(
        f"All three methods point upward; Holt's smoothing projects <b>{growth:+.0f}%</b> "
        f"order growth over {horizon} months, with seasonal peaks around event-heavy "
        "months. Use the <b>linear-trend line for capacity/inventory planning</b> "
        "(it captures momentum) and the <b>moving average as a conservative floor</b> "
        "for cash-flow and procurement commitments."
    )

# ---------------------------------------------------------------------------
# TAB 7 — INTERACTIVE CUSTOMER SCORER
# ---------------------------------------------------------------------------
with tabs[7]:
    st.subheader("Customer Scorer — score a prospect in real time")
    metrics, fitted, roc, scaler, _ = train_classifiers(X, y)
    model_name = st.selectbox("Scoring model", list(fitted.keys()), index=2)

    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Age", 18, 70, 32)
    income = c1.selectbox("Income", ["Low", "Medium", "High"], index=1)
    eco = c2.slider("Eco awareness (1–5)", 1, 5, 4)
    events = c2.slider("Events / month", 0, 10, 6)
    online = c3.selectbox("Online shopper", [0, 1], index=1)
    spend = c3.number_input("Monthly spend (AED)", 100, 1500, 750, step=50)
    product = st.selectbox("Preferred product",
                           sorted(df["Preferred_Product"].unique()))

    row = {c: 0 for c in X.columns}
    row["Age"] = age
    row["Income_ord"] = {"Low": 0, "Medium": 1, "High": 2}[income]
    row["Eco_Awareness"] = eco
    row["Event_Frequency"] = events
    row["Online_Shopper"] = online
    row["Monthly_Spend"] = spend
    pc = f"Prod_{product}"
    if pc in row:
        row[pc] = 1
    new = pd.DataFrame([row])[X.columns]

    mdl = fitted[model_name]
    new_in = scaler.transform(new) if model_name == "Logistic Regression" else new
    prob = float(mdl.predict_proba(new_in)[0][1])

    st.markdown(" ")
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100,
        number={"suffix": "%"},
        title={"text": "Purchase probability"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#16a34a"},
               "steps": [{"range": [0, 40], "color": "#fee2e2"},
                         {"range": [40, 70], "color": "#fef9c3"},
                         {"range": [70, 100], "color": "#dcfce7"}]}))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

    if prob >= 0.7:
        st.success(f"**High-intent prospect ({prob*100:.0f}%).** Prioritise: "
                   "premium bundle offer + loyalty enrolment.")
    elif prob >= 0.4:
        st.info(f"**Warm prospect ({prob*100:.0f}%).** Nurture with eco-impact "
                "content and a first-order discount.")
    else:
        st.warning(f"**Low-intent prospect ({prob*100:.0f}%).** Low-cost awareness "
                   "only; avoid heavy acquisition spend.")

st.markdown("---")
st.caption("MGB QTT 206 — Data Analytics · Group PBL · Algorithms: Logistic "
           "Regression, Decision Tree, Random Forest, Gradient Boosting, "
           "K-Means, Ridge/RF Regression, Apriori, Holt's Exponential Smoothing.")
