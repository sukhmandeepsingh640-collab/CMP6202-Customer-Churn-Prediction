"""
CMP6202 Customer Churn Prediction
Student: Sukhmandeep | Student ID: 2414555

Run from the project root:
    python src/train.py

The script downloads the IBM Telco Customer Churn sample CSV if it is not
already present in data/raw/. It writes metrics, predictions and figures to
outputs/. All preprocessing is fitted inside pipelines to reduce leakage.
"""
from pathlib import Path
import urllib.request
import warnings
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
URL = ("https://raw.githubusercontent.com/IBM/"
       "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv")
RANDOM_STATE = 42

def load_data():
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading IBM sample dataset...")
        urllib.request.urlretrieve(URL, DATA)
    df = pd.read_csv(DATA)
    required = {"customerID", "Churn", "TotalCharges"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df

def save_eda(df):
    # Customer identifier is not a predictive feature.
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn"].value_counts().rename_axis("Churn").to_csv(OUT/"class_counts.csv")
    summary = df.describe(include="all").transpose()
    summary.to_csv(OUT/"descriptive_statistics.csv")
    missing = df.isna().sum().rename("missing_count").to_frame()
    missing["missing_percent"] = 100 * missing["missing_count"] / len(df)
    missing.to_csv(OUT/"missingness.csv")

    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x="Churn", color="steelblue")
    plt.title("Customer churn class distribution")
    plt.tight_layout()
    plt.savefig(FIG/"01_churn_distribution.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8,4))
    sns.histplot(data=df, x="tenure", hue="Churn", bins=30,
                 stat="density", common_norm=False, element="step")
    plt.title("Tenure distribution by churn status")
    plt.tight_layout()
    plt.savefig(FIG/"02_tenure_by_churn.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8,4))
    sns.countplot(data=df, x="Contract", hue="Churn")
    plt.title("Churn by contract type")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(FIG/"03_contract_churn.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8,4))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges", color="steelblue")
    plt.title("Monthly charges by churn status")
    plt.tight_layout()
    plt.savefig(FIG/"04_monthly_charges.png", dpi=180)
    plt.close()

def build_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", num_pipe, numeric),
        ("categorical", cat_pipe, categorical)
    ])

def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba)
    }, pred, proba

def main():
    df = load_data()
    print(f"Raw data shape: {df.shape}")
    print(f"Duplicate customer IDs: {df['customerID'].duplicated().sum()}")
    print(f"Target distribution:\n{df['Churn'].value_counts(dropna=False)}")

    save_eda(df)
    # TotalCharges is numeric in meaning but stored as text in the source.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop_duplicates(subset=["customerID"]).copy()
    y = df["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Unexpected values found in target column Churn.")
    X = df.drop(columns=["Churn", "customerID"])

    # Hold-out test data is kept separate from model selection.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    pre = build_preprocessor(X_train)
    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE,
            min_samples_leaf=10
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, class_weight="balanced_subsample",
            min_samples_leaf=2, n_jobs=2, random_state=RANDOM_STATE
        )
    }

    fitted = {}
    rows = []
    preds = {}
    probs = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocess", build_preprocessor(X_train)),
                         ("model", estimator)])
        pipe.fit(X_train, y_train)
        result, pred, proba = evaluate(name, pipe, X_test, y_test)
        rows.append(result)
        fitted[name] = pipe
        preds[name], probs[name] = pred, proba
        print("\n", name, "\n", classification_report(y_test, pred,
                                                       target_names=["No churn","Churn"]))

    # Tune Random Forest with stratified CV on training data only.
    rf_pipe = Pipeline([
        ("preprocess", build_preprocessor(X_train)),
        ("model", RandomForestClassifier(
            class_weight="balanced_subsample", random_state=RANDOM_STATE,
            n_jobs=2
        ))
    ])
    params = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 12],
        "model__min_samples_leaf": [3, 5],
        "model__max_features": ["sqrt"]
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(rf_pipe, params, scoring="f1", cv=cv,
                          n_jobs=2, refit=True, verbose=1)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    result, best_pred, best_proba = evaluate(
        "Tuned Random Forest", best, X_test, y_test
    )
    rows.append(result)
    fitted["Tuned Random Forest"] = best
    preds["Tuned Random Forest"], probs["Tuned Random Forest"] = best_pred, best_proba

    pd.DataFrame([evaluate(name, model, X_train, y_train)[0] for name, model in fitted.items()]).to_csv(OUT/"training_metrics.csv", index=False)
    results = pd.DataFrame(rows).sort_values("f1", ascending=False)
    results.to_csv(OUT/"model_metrics.csv", index=False)
    (OUT/"best_parameters.json").write_text(
        json.dumps(search.best_params_, indent=2), encoding="utf-8"
    )
    (OUT/"cross_validation_best_f1.txt").write_text(
        f"Best mean CV F1: {search.best_score_:.6f}\n"
        f"Best parameters: {search.best_params_}\n", encoding="utf-8"
    )

    # Visual comparisons use the same held-out test observations.
    ax = results.set_index("model")[["accuracy","precision","recall","f1","roc_auc"]].plot(
        kind="bar", figsize=(11,5), ylim=(0,1), rot=15
    )
    ax.set_ylabel("Score")
    ax.set_title("Held-out test performance comparison")
    plt.tight_layout()
    plt.savefig(FIG/"05_model_comparison.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7,6))
    ax = plt.gca()
    for name, model in fitted.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.set_title("ROC curves on held-out test set")
    plt.tight_layout()
    plt.savefig(FIG/"06_roc_curves.png", dpi=180)
    plt.close()

    # Confusion matrix for each model, preserving label order.
    for name, pred in preds.items():
        cm = confusion_matrix(y_test, pred, labels=[0,1])
        plt.figure(figsize=(4.5,4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["No churn","Churn"],
                    yticklabels=["No churn","Churn"])
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"Confusion matrix: {name}")
        plt.tight_layout()
        safe = name.lower().replace(" ", "_")
        plt.savefig(FIG/f"cm_{safe}.png", dpi=180)
        plt.close()

    # Permutation importance is computed on the fitted best model and test set.
    # It is model-agnostic; correlated variables can share/suppress importance.
    importance = permutation_importance(
        best, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE,
        scoring="f1", n_jobs=2
    )
    imp = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std
    }).sort_values("importance_mean", ascending=False)
    imp.to_csv(OUT/"permutation_importance.csv", index=False)
    top = imp.head(12).sort_values("importance_mean")
    plt.figure(figsize=(8,6))
    plt.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    plt.xlabel("Decrease in F1 after permutation")
    plt.title("Permutation feature importance – tuned Random Forest")
    plt.tight_layout()
    plt.savefig(FIG/"07_feature_importance.png", dpi=180)
    plt.close()

    pd.DataFrame({
        "actual_churn": y_test.values,
        **{f"prob_{k.lower().replace(' ','_')}": v for k,v in probs.items()},
        **{f"pred_{k.lower().replace(' ','_')}": v for k,v in preds.items()}
    }).to_csv(OUT/"test_predictions.csv", index=False)

    print("\n=== FINAL TEST METRICS ===")
    print(results.to_string(index=False))
    print(f"\nBest CV F1: {search.best_score_:.4f}")
    print(f"Best parameters: {search.best_params_}")
    print(f"\nOutputs saved in: {OUT}")

if __name__ == "__main__":
    main()
