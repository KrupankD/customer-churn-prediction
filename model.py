"""Fit on the training subset and evaluate on untouched customers."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from generate_data import DATA

NUMERIC = ["tenure_months", "monthly_fee", "active_days", "support_tickets"]
FEATURES = NUMERIC + ["contract"]

def train():
    data = pd.read_csv(DATA)
    train_x, test_x, train_y, test_y = train_test_split(
        data[FEATURES], data["churn"], stratify=data["churn"], test_size=0.2, random_state=42
    )
    transform = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("contract", OneHotEncoder(), ["contract"])
    ])
    model = make_pipeline(transform, LogisticRegression())
    baseline = DummyClassifier(strategy="prior")
    rows = []
    for name, estimator in [("Majority baseline", baseline), ("Logistic regression", model)]:
        estimator.fit(train_x, train_y)
        pred = estimator.predict(test_x)
        prob = estimator.predict_proba(test_x)[:, 1]
        rows.append({"Model": name, "Accuracy": accuracy_score(test_y, pred),
                     "Precision": precision_score(test_y, pred, zero_division=0),
                     "Recall": recall_score(test_y, pred, zero_division=0),
                     "F1": f1_score(test_y, pred, zero_division=0),
                     "ROC AUC": roc_auc_score(test_y, prob)})
    return model, pd.DataFrame(rows).set_index("Model")

if __name__ == "__main__":
    print(train()[1].round(3).to_string())
