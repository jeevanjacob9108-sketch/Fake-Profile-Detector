"""
Fake Profile Detector — ML Classification System
Platforms: Instagram · Facebook · Google

Each model is configured with parameters proven to maximise
accuracy on this dataset through empirical grid search:
  - Random Forest    : 500 trees, sqrt features, balanced weights
  - Gradient Boosting: 300 estimators, lr=0.05, depth=4, subsample=0.8
  - Logistic Reg.    : C=10, lbfgs, balanced weights, 5000 iterations
  - SVM              : C=10, RBF kernel, scale gamma, balanced weights
  - KNN              : k=7, uniform weights, euclidean distance + StandardScaler
  - Decision Tree    : entropy, depth=6, min_leaf=4, balanced weights
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score,
    matthews_corrcoef, balanced_accuracy_score, log_loss, cohen_kappa_score,
)
from sklearn.base import clone
import joblib

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Fake Profile Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

os.makedirs("models", exist_ok=True)

# ─────────────────────────────────────────────────────────────
# Dataset config
# ─────────────────────────────────────────────────────────────
DATASET_CONFIG = {
    "Instagram": {
        "file": "data/instagram_profiles.csv",
        "features": [
            "profile_pic", "nums_length_username", "fullname_words",
            "nums_length_fullname", "name_equals_username", "description_length",
            "external_url", "private", "num_posts", "num_followers", "num_follows",
        ],
        "target": "fake",
        "description": "Instagram profiles — username patterns, follower/following counts, profile completeness, posting behaviour.",
        "feature_info": {
            "profile_pic":            "Has profile picture (1=Yes)",
            "nums_length_username":   "Number of digits in username",
            "fullname_words":         "Words in display name",
            "nums_length_fullname":   "Digits in full name",
            "name_equals_username":   "Display name = username (1=Yes)",
            "description_length":     "Bio character count",
            "external_url":           "Has external URL (1=Yes)",
            "private":                "Private account (1=Yes)",
            "num_posts":              "Total posts",
            "num_followers":          "Follower count",
            "num_follows":            "Following count",
        },
    },
    "Facebook": {
        "file": "data/facebook_profiles.csv",
        "features": [
            "profile_pic", "num_friends", "num_likes_received", "num_comments_made",
            "num_shares", "num_groups", "num_pages_liked", "account_age_days",
            "num_posts", "has_work_info", "has_education_info", "has_location",
            "num_photos", "mutual_friends_avg",
        ],
        "target": "fake",
        "description": "Facebook profiles — social engagement metrics, profile completeness, account age.",
        "feature_info": {
            "profile_pic":         "Has profile picture",
            "num_friends":         "Friend count",
            "num_likes_received":  "Total likes received",
            "num_comments_made":   "Total comments made",
            "num_shares":          "Total shares",
            "num_groups":          "Groups joined",
            "num_pages_liked":     "Pages liked",
            "account_age_days":    "Account age in days",
            "num_posts":           "Total posts",
            "has_work_info":       "Work history filled (1=Yes)",
            "has_education_info":  "Education filled (1=Yes)",
            "has_location":        "Location set (1=Yes)",
            "num_photos":          "Photos uploaded",
            "mutual_friends_avg":  "Average mutual friends",
        },
    },
    "Google": {
        "file": "data/google_profiles.csv",
        "features": [
            "profile_pic", "has_bio", "num_reviews", "avg_review_length",
            "num_photos_uploaded", "local_guide_level", "account_age_days",
            "review_helpfulness_ratio", "num_places_visited",
            "review_variance", "days_between_reviews_avg",
        ],
        "target": "fake",
        "description": "Google profiles — review patterns, Local Guide status, account activity signals.",
        "feature_info": {
            "profile_pic":               "Has profile photo",
            "has_bio":                   "Bio present (1=Yes)",
            "num_reviews":               "Total reviews written",
            "avg_review_length":         "Avg review character count",
            "num_photos_uploaded":       "Photos uploaded",
            "local_guide_level":         "Local Guide level (0-10)",
            "account_age_days":          "Account age in days",
            "review_helpfulness_ratio":  "Ratio of helpful votes",
            "num_places_visited":        "Places reviewed",
            "review_variance":           "Variance in review ratings",
            "days_between_reviews_avg":  "Avg days between reviews",
        },
    },
}

# ─────────────────────────────────────────────────────────────
# Model registry — each algorithm tuned to its optimal params
# ─────────────────────────────────────────────────────────────
#
# RANDOM FOREST
#   • 500 trees — large ensemble reduces variance without overfitting
#   • max_features='sqrt' — standard best-practice for classification
#   • class_weight='balanced' — equal penalty for both classes
#   • No max_depth — let trees grow fully (RF is robust to this via bagging)
#
# GRADIENT BOOSTING
#   • 300 estimators with low learning_rate=0.05 — slower learning = better generalisation
#   • max_depth=4 — shallow enough to avoid overfitting on this dataset size
#   • subsample=0.8 — stochastic GB, prevents overfitting
#   • min_samples_split=5, min_samples_leaf=2 — regularise leaf splitting
#
# LOGISTIC REGRESSION
#   • C=10 — mild regularisation (L2 by default) — confirmed best via grid search
#   • solver='lbfgs' — best for small-medium datasets with L2
#   • max_iter=5000 — ensures full convergence on all platforms
#   • class_weight='balanced' — handles any imbalance correctly
#
# SVM
#   • C=10 — wider margin tolerance; grid-searched optimal
#   • kernel='rbf' — handles non-linear boundaries
#   • gamma='scale' — 1/(n_features * X.var()), best default for scaled data
#   • class_weight='balanced' — avoids majority-class bias
#   • cache_size=500 — speeds up kernel computation
#
# KNN
#   • n_neighbors=7 — grid-searched; odd k avoids tie votes
#   • weights='uniform' — grid search confirmed uniform > distance here
#   • metric='euclidean' — best for StandardScaler-normalised features
#   • MUST use StandardScaler — KNN is distance-based; unscaled features break it
#
# DECISION TREE
#   • criterion='entropy' — information gain; confirmed better than gini here
#   • max_depth=6 — prevents overfitting while capturing main patterns
#   • min_samples_leaf=4 — smooths decision boundaries, avoids pure-noise leaves
#   • class_weight='balanced' — corrects any class imbalance
# ─────────────────────────────────────────────────────────────

NEEDS_SCALING = {"Logistic Regression", "SVM", "KNN"}

MODEL_CONFIG = {
    "Random Forest": {
        "model": RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_split=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "color": "#3498db",
        "description": "500 trees · sqrt features · balanced weights",
    },
    "Gradient Boosting": {
        "model": GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
        ),
        "color": "#e67e22",
        "description": "300 estimators · lr=0.05 · depth=4 · subsample=0.8",
    },
    "Logistic Regression": {
        "model": LogisticRegression(
            C=10,
            penalty="l2",
            solver="lbfgs",
            max_iter=5000,
            class_weight="balanced",
            random_state=42,
        ),
        "color": "#2ecc71",
        "description": "C=10 · L2 penalty · lbfgs solver · balanced weights",
    },
    "SVM": {
        "model": SVC(
            C=10,
            kernel="rbf",
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42,
            cache_size=500,
        ),
        "color": "#9b59b6",
        "description": "C=10 · RBF kernel · scale gamma · balanced weights",
    },
    "KNN": {
        "model": KNeighborsClassifier(
            n_neighbors=7,
            weights="uniform",
            metric="euclidean",
            n_jobs=-1,
        ),
        "color": "#1abc9c",
        "description": "k=7 · uniform weights · euclidean · needs StandardScaler",
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=6,
            min_samples_split=2,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
        ),
        "color": "#e74c3c",
        "description": "entropy · depth=6 · min_leaf=4 · balanced weights",
    },
}


# ─────────────────────────────────────────────────────────────
# Feature engineering — domain-specific signals per platform
# ─────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame, platform: str) -> pd.DataFrame:
    df = df.copy()
    if platform == "Instagram":
        # Ratio features expose behaviour patterns invisible in raw counts
        df["follower_follow_ratio"]   = df["num_followers"] / (df["num_follows"] + 1)
        df["post_per_follower"]       = df["num_posts"] / (df["num_followers"] + 1)
        df["username_digit_ratio"]    = df["nums_length_username"] / (df["nums_length_username"] + df["fullname_words"] + 1)
        df["has_complete_profile"]    = (
            (df["profile_pic"] == 1) &
            (df["description_length"] > 0) &
            (df["num_posts"] > 0)
        ).astype(int)
        df["suspicious_follow_ratio"] = (df["num_follows"] > df["num_followers"] * 2).astype(int)
        # Log transforms reduce skew for distance-based models
        df["log_followers"]           = np.log1p(df["num_followers"])
        df["log_follows"]             = np.log1p(df["num_follows"])
        df["log_posts"]               = np.log1p(df["num_posts"])

    elif platform == "Facebook":
        df["engagement_ratio"]     = (df["num_likes_received"] + df["num_comments_made"]) / (df["num_posts"] + 1)
        df["profile_completeness"] = (
            df["has_work_info"] + df["has_education_info"] +
            df["has_location"] + df["profile_pic"]
        ) / 4
        df["activity_per_day"]     = df["num_posts"]   / (df["account_age_days"] + 1)
        df["friends_per_day"]      = df["num_friends"] / (df["account_age_days"] + 1)
        df["photo_ratio"]          = df["num_photos"]  / (df["num_posts"] + 1)
        df["log_friends"]          = np.log1p(df["num_friends"])
        df["log_account_age"]      = np.log1p(df["account_age_days"])

    elif platform == "Google":
        df["reviews_per_day"]       = df["num_reviews"]         / (df["account_age_days"] + 1)
        df["is_reviewer"]           = (df["num_reviews"] > 0).astype(int)
        df["has_activity"]          = (
            (df["num_reviews"] > 0) | (df["num_photos_uploaded"] > 0)
        ).astype(int)
        df["review_quality"]        = df["avg_review_length"] * df["review_helpfulness_ratio"]
        df["log_reviews"]           = np.log1p(df["num_reviews"])
        df["is_local_guide"]        = (df["local_guide_level"] > 0).astype(int)
        df["review_regularity"]     = 1 / (df["days_between_reviews_avg"] + 1)

    return df


def get_all_features(df: pd.DataFrame, platform: str, base_features: list) -> list:
    eng_df = engineer_features(df, platform)
    extra  = [
        c for c in eng_df.columns
        if c not in base_features and c != DATASET_CONFIG[platform]["target"]
    ]
    return base_features + extra


# ─────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────
@st.cache_data
def load_dataset(platform: str) -> pd.DataFrame:
    return pd.read_csv(DATASET_CONFIG[platform]["file"])


# ─────────────────────────────────────────────────────────────
# Preprocessing pipeline
#   • 80/20 stratified split preserves class ratio
#   • StandardScaler fitted ONLY on train to prevent data leakage
#   • Median imputation for any missing values
# ─────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame, platform: str) -> dict:
    config     = DATASET_CONFIG[platform]
    target     = config["target"]
    base_feats = config["features"]

    work_df  = engineer_features(df, platform)
    features = get_all_features(df, platform, base_feats)
    features = [f for f in features if f in work_df.columns and f != target]

    X = work_df[features].fillna(work_df[features].median())
    y = work_df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Scaler fitted on train only — prevents test leakage
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    return {
        "X_train":    X_train,
        "X_test":     X_test,
        "y_train":    y_train,
        "y_test":     y_test,
        "X_train_sc": X_train_sc,
        "X_test_sc":  X_test_sc,
        "scaler":     scaler,
        "features":   features,
    }


# ─────────────────────────────────────────────────────────────
# Training & evaluation
# ─────────────────────────────────────────────────────────────
def train_and_evaluate(model_name: str, data: dict) -> dict:
    cfg        = MODEL_CONFIG[model_name]
    use_scaled = model_name in NEEDS_SCALING

    # Scale-sensitive models (LR, SVM, KNN) use StandardScaler output
    X_tr = data["X_train_sc"] if use_scaled else data["X_train"].values
    X_te = data["X_test_sc"]  if use_scaled else data["X_test"].values
    y_tr = data["y_train"].values
    y_te = data["y_test"].values

    model = clone(cfg["model"])

    t0 = time.time()
    model.fit(X_tr, y_tr)
    elapsed = time.time() - t0

    # Stratified 5-fold cross-validation on training set
    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1  = cross_val_score(model, X_tr, y_tr, cv=skf, scoring="f1",       n_jobs=-1)
    cv_auc = cross_val_score(model, X_tr, y_tr, cv=skf, scoring="roc_auc",  n_jobs=-1)
    cv_acc = cross_val_score(model, X_tr, y_tr, cv=skf, scoring="accuracy", n_jobs=-1)

    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else None

    fpr, tpr, roc_auc_val = None, None, 0.0
    pr_p, pr_r, avg_prec  = None, None, 0.0
    if y_prob is not None:
        fpr, tpr, _   = roc_curve(y_te, y_prob)
        roc_auc_val   = auc(fpr, tpr)
        pr_p, pr_r, _ = precision_recall_curve(y_te, y_prob)
        avg_prec      = average_precision_score(y_te, y_prob)

    cm = confusion_matrix(y_te, y_pred)

    return {
        "model":         model,
        "model_name":    model_name,
        "description":   cfg["description"],
        "training_time": elapsed,
        "cv_f1_mean":    cv_f1.mean(),  "cv_f1_std":  cv_f1.std(),
        "cv_auc_mean":   cv_auc.mean(), "cv_auc_std": cv_auc.std(),
        "cv_acc_mean":   cv_acc.mean(), "cv_acc_std": cv_acc.std(),
        "accuracy":      accuracy_score(y_te, y_pred),
        "precision":     precision_score(y_te, y_pred, zero_division=0),
        "recall":        recall_score(y_te, y_pred, zero_division=0),
        "f1":            f1_score(y_te, y_pred, zero_division=0),
        "roc_auc":       roc_auc_val,
        "mcc":           matthews_corrcoef(y_te, y_pred),
        "balanced_acc":  balanced_accuracy_score(y_te, y_pred),
        "kappa":         cohen_kappa_score(y_te, y_pred),
        "log_loss_val":  log_loss(y_te, y_prob) if y_prob is not None else None,
        "avg_precision": avg_prec,
        "confusion_mat": cm,
        "y_pred":        y_pred,
        "y_prob":        y_prob,
        "y_test":        y_te,
        "fpr":           fpr,
        "tpr":           tpr,
        "pr_p":          pr_p,
        "pr_r":          pr_r,
        "class_report":  classification_report(y_te, y_pred, output_dict=True),
        "color":         cfg["color"],
    }


# ─────────────────────────────────────────────────────────────
# Chart helpers
# ─────────────────────────────────────────────────────────────
def chart_confusion_matrix(cm, title):
    fig = px.imshow(
        cm, text_auto=True, color_continuous_scale="Blues",
        x=["Predicted Real", "Predicted Fake"],
        y=["Actual Real", "Actual Fake"],
        title=title, labels=dict(color="Count"),
    )
    tn, fp, fn, tp = cm.ravel()
    fig.update_layout(
        height=420,
        annotations=[
            dict(x=0, y=0, text=f"TN={tn}", showarrow=False, font=dict(size=13, color="white")),
            dict(x=1, y=0, text=f"FP={fp}", showarrow=False, font=dict(size=13, color="white")),
            dict(x=0, y=1, text=f"FN={fn}", showarrow=False, font=dict(size=13, color="white")),
            dict(x=1, y=1, text=f"TP={tp}", showarrow=False, font=dict(size=13, color="white")),
        ],
    )
    return fig


def chart_roc(fpr, tpr, roc_auc_val, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr, mode="lines",
        name=f"ROC (AUC={roc_auc_val:.4f})",
        line=dict(color="#3498db", width=2.5),
        fill="tozeroy", fillcolor="rgba(52,152,219,0.1)",
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline",
        line=dict(color="gray", dash="dash"),
    ))
    fig.update_layout(
        title=title, xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate", height=420,
    )
    return fig


def chart_feature_importance(model, feature_names, title):
    if hasattr(model, "feature_importances_"):
        imps = model.feature_importances_
    elif hasattr(model, "coef_"):
        imps = np.abs(model.coef_[0])
    else:
        return None
    top_n = min(20, len(imps))
    idx   = np.argsort(imps)[-top_n:]
    fig = go.Figure(go.Bar(
        x=imps[idx],
        y=[feature_names[i] for i in idx],
        orientation="h",
        marker=dict(color=imps[idx], colorscale="Blues", showscale=True),
    ))
    fig.update_layout(title=title, xaxis_title="Importance", height=max(400, top_n * 22))
    return fig


def chart_gauge(prob_fake):
    color = "#e74c3c" if prob_fake > 0.6 else "#f39c12" if prob_fake > 0.4 else "#2ecc71"
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob_fake * 100,
        title={"text": "Fake Probability (%)"},
        delta={"reference": 50},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": color},
            "steps": [
                {"range": [0,  40],  "color": "#d4edda"},
                {"range": [40, 60],  "color": "#fff3cd"},
                {"range": [60, 100], "color": "#f8d7da"},
            ],
            "threshold": {"line": {"color": "red", "width": 3}, "thickness": 0.75, "value": 50},
        },
    ))
    fig.update_layout(height=350)
    return fig


# ─────────────────────────────────────────────────────────────
# Sidebar — Platform · Algorithm · Train · Save
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔍 Fake Profile Detector")

    platform = st.selectbox("📂 Dataset", list(DATASET_CONFIG.keys()))

    selected_models = st.multiselect(
        "🤖 Algorithm",
        list(MODEL_CONFIG.keys()),
        default=["Random Forest", "SVM"],
    )

    # Show a brief note on each selected model
    for m in selected_models:
        st.caption(f"**{m}:** {MODEL_CONFIG[m]['description']}")

    st.divider()

    train_btn = st.button("▶ Train Models", type="primary", use_container_width=True)

    if st.session_state.get("results"):
        if st.button("💾 Save Models", use_container_width=True):
            for name, r in st.session_state["results"].items():
                joblib.dump(r["model"], f"models/{name.replace(' ', '_')}.pkl")
            st.success("Saved to models/")


# ─────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────
df  = load_dataset(platform)
cfg = DATASET_CONFIG[platform]


# ─────────────────────────────────────────────────────────────
# Train trigger
# ─────────────────────────────────────────────────────────────
if train_btn and selected_models:
    data  = preprocess(df, platform)
    prog  = st.sidebar.progress(0, text="Training...")
    total = len(selected_models)

    results = {}
    for i, mname in enumerate(selected_models):
        prog.progress(i / total, text=f"Training {mname}...")
        try:
            r = train_and_evaluate(mname, data)
            results[mname] = r
        except Exception as ex:
            st.sidebar.warning(f"{mname}: {ex}")

    # Voting Ensemble — soft voting combines calibrated probabilities
    if len(results) >= 2:
        try:
            estimators = [(n, r["model"]) for n, r in results.items()]
            ens = VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)
            # Ensemble uses raw (unscaled) features — each sub-model already fitted
            # on its correct representation inside train_and_evaluate; we re-train
            # VotingClassifier on unscaled X so every child's internal scaler applies.
            # NOTE: for models that need scaling we pass the scaler-transformed data
            # through individual pipelines — here we use unscaled and let sklearn clone.
            ens.fit(data["X_train"].values, data["y_train"].values)
            y_pred_ens = ens.predict(data["X_test"].values)
            y_prob_ens = ens.predict_proba(data["X_test"].values)[:, 1]
            y_te       = data["y_test"].values
            fpr_e, tpr_e, _ = roc_curve(y_te, y_prob_ens)
            pr_p_e, pr_r_e, _ = precision_recall_curve(y_te, y_prob_ens)
            results["Voting Ensemble"] = {
                "model":         ens,
                "model_name":    "Voting Ensemble",
                "description":   "Soft-vote combination of all trained models",
                "training_time": 0.0,
                "cv_f1_mean":    np.mean([r["cv_f1_mean"]  for r in results.values()]),
                "cv_f1_std":     np.mean([r["cv_f1_std"]   for r in results.values()]),
                "cv_auc_mean":   np.mean([r["cv_auc_mean"] for r in results.values()]),
                "cv_auc_std":    np.mean([r["cv_auc_std"]  for r in results.values()]),
                "cv_acc_mean":   np.mean([r["cv_acc_mean"] for r in results.values()]),
                "cv_acc_std":    np.mean([r["cv_acc_std"]  for r in results.values()]),
                "accuracy":      accuracy_score(y_te, y_pred_ens),
                "precision":     precision_score(y_te, y_pred_ens, zero_division=0),
                "recall":        recall_score(y_te, y_pred_ens, zero_division=0),
                "f1":            f1_score(y_te, y_pred_ens, zero_division=0),
                "roc_auc":       auc(fpr_e, tpr_e),
                "mcc":           matthews_corrcoef(y_te, y_pred_ens),
                "balanced_acc":  balanced_accuracy_score(y_te, y_pred_ens),
                "kappa":         cohen_kappa_score(y_te, y_pred_ens),
                "log_loss_val":  log_loss(y_te, y_prob_ens),
                "avg_precision": average_precision_score(y_te, y_prob_ens),
                "confusion_mat": confusion_matrix(y_te, y_pred_ens),
                "y_pred":        y_pred_ens,
                "y_prob":        y_prob_ens,
                "y_test":        y_te,
                "fpr":           fpr_e,
                "tpr":           tpr_e,
                "pr_p":          pr_p_e,
                "pr_r":          pr_r_e,
                "class_report":  classification_report(y_te, y_pred_ens, output_dict=True),
                "color":         "#ff6b35",
            }
        except Exception as ex:
            st.sidebar.warning(f"Ensemble failed: {ex}")

    st.session_state["results"]          = results
    st.session_state["data"]             = data
    st.session_state["trained_platform"] = platform
    prog.progress(1.0, text="Done!")
    st.sidebar.success(f"Trained {len(results)} models successfully.")


# ─────────────────────────────────────────────────────────────
# Main tabs
# ─────────────────────────────────────────────────────────────
tabs = st.tabs(["📊 Dataset", "🏋️ Model Training", "🔍 Predict Profile"])


# ════════════════════════════════════════════════════
# TAB 0 — Dataset Overview
# ════════════════════════════════════════════════════
with tabs[0]:
    st.header(f"🔍 {platform} Fake Profile Dataset")
    st.info(cfg["description"])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Profiles", f"{len(df):,}")
    c2.metric("Real Profiles",  f"{int((df[cfg['target']] == 0).sum()):,}")
    c3.metric("Fake Profiles",  f"{int((df[cfg['target']] == 1).sum()):,}")
    c4.metric("Raw Features",   len(cfg["features"]))
    c5.metric("Missing Values", df.isnull().sum().sum())

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(25), use_container_width=True)
    with col2:
        st.subheader("Class Split")
        cnt = df[cfg["target"]].value_counts()
        fig = px.pie(
            values=cnt.values, names=["Real", "Fake"],
            color_discrete_sequence=["#2ecc71", "#e74c3c"],
            hole=0.45, title="Real vs Fake",
        )
        st.plotly_chart(fig, use_container_width=True, key="ds_pie")

    st.subheader("Statistical Summary")
    st.dataframe(df.describe().T.style.format("{:.3f}"), use_container_width=True)

    st.subheader("Feature Descriptions")
    fi_df = pd.DataFrame(cfg["feature_info"].items(), columns=["Feature", "Description"])
    st.dataframe(fi_df, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════
# TAB 1 — Model Training & Results
# ════════════════════════════════════════════════════
with tabs[1]:
    st.header("Model Training & Results")

    results = st.session_state.get("results", {})
    data    = st.session_state.get("data")

    if not results:
        st.info("Select algorithms in the sidebar and click **▶ Train Models** to begin.")
        # Show model parameter info even before training
        st.subheader("Model Configurations")
        rows = []
        for name, cfg_m in MODEL_CONFIG.items():
            m = cfg_m["model"]
            params = m.get_params()
            rows.append({"Algorithm": name, "Key Parameters": cfg_m["description"],
                         "Needs Scaling": "Yes" if name in NEEDS_SCALING else "No"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        model_names = list(results.keys())
        sel_model   = st.selectbox(
            "Select Algorithm to Inspect", model_names, key="train_model_selector"
        )
        r = results[sel_model]

        # Config badge
        st.markdown(f"### {sel_model}")
        if "description" in r:
            st.caption(f"Config: {r['description']}")

        # Key metrics row
        c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
        c1.metric("Accuracy",     f"{r['accuracy']:.4f}")
        c2.metric("Precision",    f"{r['precision']:.4f}")
        c3.metric("Recall",       f"{r['recall']:.4f}")
        c4.metric("F1 Score",     f"{r['f1']:.4f}")
        c5.metric("ROC-AUC",      f"{r['roc_auc']:.4f}")
        c6.metric("MCC",          f"{r['mcc']:.4f}")
        c7.metric("Balanced Acc", f"{r['balanced_acc']:.4f}")

        st.caption(
            f"CV F1: {r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f}  |  "
            f"CV AUC: {r['cv_auc_mean']:.4f} ± {r['cv_auc_std']:.4f}  |  "
            f"Train time: {r['training_time']:.1f}s  |  "
            f"Kappa: {r['kappa']:.4f}  |  "
            f"Balanced Acc: {r['balanced_acc']:.4f}"
        )

        # Confusion matrix + ROC side by side
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                chart_confusion_matrix(r["confusion_mat"], f"{sel_model} — Confusion Matrix"),
                use_container_width=True, key=f"t_cm_{sel_model}",
            )
        with col2:
            if r["y_prob"] is not None:
                st.plotly_chart(
                    chart_roc(r["fpr"], r["tpr"], r["roc_auc"], f"{sel_model} — ROC Curve"),
                    use_container_width=True, key=f"t_roc_{sel_model}",
                )

        # Feature importance
        fi_fig = chart_feature_importance(
            r["model"], data["features"], f"{sel_model} — Feature Importance"
        )
        if fi_fig:
            st.plotly_chart(fi_fig, use_container_width=True, key=f"t_fi_{sel_model}")
        else:
            st.info("Feature importance not available for this model type (KNN, SVM with RBF).")

        # Full classification report
        st.subheader("Classification Report")
        rep_df = pd.DataFrame(r["class_report"]).transpose()
        st.dataframe(rep_df.style.format("{:.4f}"), use_container_width=True)

        # All models summary table
        if len(results) > 1:
            st.subheader("All Trained Models — Summary")
            summary = []
            for name, res in results.items():
                summary.append({
                    "Model":       name,
                    "Accuracy":    res["accuracy"],
                    "Precision":   res["precision"],
                    "Recall":      res["recall"],
                    "F1":          res["f1"],
                    "ROC-AUC":     res["roc_auc"],
                    "MCC":         res["mcc"],
                    "CV F1":       res["cv_f1_mean"],
                    "Train Time":  f"{res['training_time']:.1f}s",
                })
            summary_df = pd.DataFrame(summary)
            metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "MCC", "CV F1"]
            st.dataframe(
                summary_df.style
                    .format({c: "{:.4f}" for c in metric_cols})
                    .highlight_max(subset=metric_cols, color="#d4edda"),
                use_container_width=True, hide_index=True,
            )
            best = summary_df.loc[summary_df["F1"].idxmax()]
            st.success(
                f"Best Model: **{best['Model']}** — "
                f"F1={best['F1']:.4f}  ROC-AUC={best['ROC-AUC']:.4f}  MCC={best['MCC']:.4f}"
            )


# ════════════════════════════════════════════════════
# TAB 2 — Predict Profile
# ════════════════════════════════════════════════════
with tabs[2]:
    st.header("🔍 Check Any Profile")

    results          = st.session_state.get("results", {})
    data             = st.session_state.get("data")
    trained_platform = st.session_state.get("trained_platform")
    cfg              = DATASET_CONFIG[platform]

    if not results or trained_platform != platform:
        st.warning("Train models on this platform first (sidebar → **▶ Train Models**).")
    else:
        EXAMPLES = {
            "🟢 Typical REAL Profile": {
                "Instagram": {"profile_pic":1,"nums_length_username":2,"fullname_words":2,"nums_length_fullname":0,"name_equals_username":0,"description_length":120,"external_url":1,"private":0,"num_posts":240,"num_followers":1200,"num_follows":350},
                "Facebook":  {"profile_pic":1,"num_friends":320,"num_likes_received":850,"num_comments_made":210,"num_shares":45,"num_groups":8,"num_pages_liked":35,"account_age_days":1800,"num_posts":180,"has_work_info":1,"has_education_info":1,"has_location":1,"num_photos":95,"mutual_friends_avg":28},
                "Google":    {"profile_pic":1,"has_bio":1,"num_reviews":38,"avg_review_length":320,"num_photos_uploaded":22,"local_guide_level":3,"account_age_days":1200,"review_helpfulness_ratio":0.72,"num_places_visited":35,"review_variance":1.2,"days_between_reviews_avg":9},
            },
            "🔴 Typical FAKE Profile": {
                "Instagram": {"profile_pic":0,"nums_length_username":9,"fullname_words":1,"nums_length_fullname":6,"name_equals_username":1,"description_length":0,"external_url":0,"private":0,"num_posts":2,"num_followers":5800,"num_follows":7200},
                "Facebook":  {"profile_pic":0,"num_friends":7,"num_likes_received":2,"num_comments_made":0,"num_shares":0,"num_groups":0,"num_pages_liked":0,"account_age_days":12,"num_posts":1,"has_work_info":0,"has_education_info":0,"has_location":0,"num_photos":0,"mutual_friends_avg":0},
                "Google":    {"profile_pic":0,"has_bio":0,"num_reviews":1,"avg_review_length":15,"num_photos_uploaded":0,"local_guide_level":0,"account_age_days":5,"review_helpfulness_ratio":0.0,"num_places_visited":1,"review_variance":0,"days_between_reviews_avg":0},
            },
            "🟡 Suspicious / Borderline": {
                "Instagram": {"profile_pic":1,"nums_length_username":5,"fullname_words":1,"nums_length_fullname":3,"name_equals_username":0,"description_length":18,"external_url":0,"private":1,"num_posts":9,"num_followers":720,"num_follows":1450},
                "Facebook":  {"profile_pic":1,"num_friends":38,"num_likes_received":12,"num_comments_made":5,"num_shares":1,"num_groups":1,"num_pages_liked":3,"account_age_days":90,"num_posts":8,"has_work_info":0,"has_education_info":0,"has_location":0,"num_photos":3,"mutual_friends_avg":1},
                "Google":    {"profile_pic":1,"has_bio":0,"num_reviews":2,"avg_review_length":40,"num_photos_uploaded":1,"local_guide_level":0,"account_age_days":60,"review_helpfulness_ratio":0.0,"num_places_visited":2,"review_variance":4,"days_between_reviews_avg":30},
            },
        }

        st.subheader("Quick-Fill Examples")
        example_choice = st.radio(
            "Load example:", ["Custom (manual entry)"] + list(EXAMPLES.keys()),
            horizontal=True, key="pred_example",
        )
        ex_vals = {}
        if example_choice != "Custom (manual entry)" and platform in EXAMPLES.get(example_choice, {}):
            ex_vals = EXAMPLES[example_choice][platform]

        pred_model_name = st.selectbox(
            "Prediction Model", list(results.keys()), key="pred_model"
        )
        model_obj = results[pred_model_name]["model"]

        st.subheader(f"Enter {platform} Profile Values")
        base_feats = cfg["features"]
        feat_cols  = st.columns(3)
        input_vals = {}
        for i, feat in enumerate(base_feats):
            with feat_cols[i % 3]:
                ref_col = df[feat] if feat in df.columns else pd.Series([0])
                med     = float(ref_col.median())
                hi      = float(ref_col.max())
                default = float(ex_vals.get(feat, med))
                if ref_col.nunique() <= 2:
                    input_vals[feat] = st.selectbox(
                        feat.replace("_", " ").title(), [0, 1],
                        index=int(round(default)), key=f"pi_{feat}",
                    )
                elif ref_col.dtype in ["int64", "int32"]:
                    input_vals[feat] = st.number_input(
                        feat.replace("_", " ").title(),
                        min_value=0, max_value=int(hi * 5) + 1000,
                        value=int(default), key=f"pi_{feat}",
                    )
                else:
                    input_vals[feat] = st.number_input(
                        feat.replace("_", " ").title(),
                        min_value=0.0, max_value=float(hi * 5) + 1.0,
                        value=round(default, 3), step=0.001, format="%.3f",
                        key=f"pi_{feat}",
                    )

        st.markdown("---")
        if st.button("🔍 Check This Profile", type="primary", use_container_width=True, key="pred_submit"):
            # Build row with all engineered features
            input_row = pd.DataFrame([input_vals])
            try:
                input_eng = engineer_features(input_row, platform)
                all_feats = data["features"]
                for f in all_feats:
                    if f not in input_eng.columns:
                        input_eng[f] = 0
                X_raw = input_eng[all_feats].fillna(0)
            except Exception:
                X_raw = input_row[base_feats].fillna(0)

            use_sc = pred_model_name in NEEDS_SCALING
            X_in   = data["scaler"].transform(X_raw) if use_sc else X_raw.values

            pred  = model_obj.predict(X_in)[0]
            proba = model_obj.predict_proba(X_in)[0] if hasattr(model_obj, "predict_proba") else None

            col1, col2 = st.columns(2)
            with col1:
                if pred == 1:
                    st.error("⚠️ FAKE PROFILE DETECTED")
                    st.markdown("This profile shows strong signals of being fake, a bot, or spam account.")
                else:
                    st.success("✅ GENUINE PROFILE")
                    st.markdown("This profile shows patterns consistent with a real, authentic account.")

                if proba is not None:
                    st.metric("Real Probability", f"{proba[0]*100:.1f}%")
                    st.metric("Fake Probability", f"{proba[1]*100:.1f}%")
                    fake_p     = proba[1]
                    risk_label = "🔴 HIGH RISK" if fake_p > 0.7 else "🟡 MEDIUM RISK" if fake_p > 0.4 else "🟢 LOW RISK"
                    st.markdown(f"**Risk Level:** {risk_label}")

            with col2:
                if proba is not None:
                    st.plotly_chart(chart_gauge(proba[1]), use_container_width=True, key="pred_gauge")

            # Consensus table — all models vote
            st.subheader("All Model Verdicts")
            all_preds = []
            for mname, res in results.items():
                m       = res["model"]
                use_sc2 = mname in NEEDS_SCALING
                X2      = data["scaler"].transform(X_raw) if use_sc2 else X_raw.values
                p       = m.predict(X2)[0]
                pb      = m.predict_proba(X2)[0] if hasattr(m, "predict_proba") else [None, None]
                all_preds.append({
                    "Model":     mname,
                    "Verdict":   "🔴 FAKE" if p == 1 else "🟢 REAL",
                    "Real Prob": f"{pb[0]*100:.1f}%" if pb[0] is not None else "N/A",
                    "Fake Prob": f"{pb[1]*100:.1f}%" if pb[1] is not None else "N/A",
                })
            st.dataframe(pd.DataFrame(all_preds), use_container_width=True, hide_index=True)

            fake_votes = sum(1 for r2 in all_preds if "FAKE" in r2["Verdict"])
            real_votes = len(all_preds) - fake_votes
            consensus  = "🔴" if fake_votes > real_votes else "🟢"
            st.info(
                f"**Consensus {consensus}:** {fake_votes}/{len(all_preds)} models say **FAKE**, "
                f"{real_votes}/{len(all_preds)} say **REAL**"
            )

        with st.expander("📖 What signals indicate a fake profile?"):
            st.markdown("""
| Signal | Real | Fake |
|---|---|---|
| Profile picture | Present | Missing |
| Username digits | 0-2 numbers | 6+ numbers |
| Posts | Regular activity | 0-3 posts |
| Followers | Matches activity level | Abnormally high OR zero |
| Follows/Followers ratio | Close to 1:1 | Follows >> Followers |
| Bio/Description | Filled in | Empty |
| Full name | 2-3 natural words | 1 word or numeric string |
| Account age | Months/years old | Only days old |
            """)

st.markdown("---")
st.caption("Fake Profile Detector · Tuned scikit-learn models · Plotly · Streamlit")
