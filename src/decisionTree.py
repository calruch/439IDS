#!/usr/bin/env python3
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, classification_report)
from sklearn.model_selection import train_test_split
import joblib
import os

warnings.filterwarnings("ignore")
from flow_features import extract_features

ARCHIVE_DIR   = Path("archive")
MODELS_DIR    = Path("models")
MODEL_PATH    = MODELS_DIR / "decisionTreeModel.joblib"
FEATURES_PATH = MODELS_DIR / "decisionTreeFeatures.joblib"

# Columns that identify a flow but aren't predictive features
COLUMNS_DROP = [
    "FLOW_ID", "IPV4_SRC_ADDR", "IPV4_DST_ADDR",
    "FIRST_SWITCHED", "LAST_SWITCHED", "ANALYSIS_TIMESTAMP",
    "ID", "ANOMALY", "ALERT",
]

LABEL_COL_CANDIDATES = [
    "ANOMALY", "anomaly", "Label", "label", "LABEL", " Label",
    "Attack", "attack", "ATTACK", "class", "CLASS",
    "category", "CATEGORY", "target", "TARGET",
]

def detectLabelColumn(df):
    for candidate in LABEL_COL_CANDIDATES:
        if candidate in df.columns:
            return candidate
    stripped_map = {col.strip(): col for col in df.columns}
    for candidate in LABEL_COL_CANDIDATES:
        if candidate.strip() in stripped_map:
            original = stripped_map[candidate.strip()]
            print(f"Label column detected (after stripping): '{original}'")
            return original
    print("\nERROR: Could not find a label column in your CSV.")
    print(f"Columns found ({len(df.columns)} total):")
    for col in df.columns:
        print(f"  '{col}'")
    print("\nAdd the correct name to LABEL_COL_CANDIDATES at the top of decisionTree.py")
    raise KeyError("No label column found. See column list above.")

class DecisionTreeModel:
    def __init__(self):
        """
        Initializes the Decision Tree model.
        """
        # We use 'entropy' to measure the quality of splits
        self.model = DecisionTreeClassifier(
            criterion="entropy",
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
        )
        # Initialize feature_columns to None - will be used to ensure the exact same features are used in testing
        self.featureColumns = None

    def fit(self, X_train, y_train):
        # Trains the decision tree model on the provided training data.
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
         # Makes predictions using the trained tree.
        return self.model.predict(X_test)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(self, y, y_pred):
        # Evaluates the model's performance using accuracy, precision, recall, and F1 score.
        accuracy  = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, average="weighted", zero_division=0)
        recall    = recall_score(y, y_pred, average="weighted", zero_division=0)
        f1        = f1_score(y, y_pred, average="weighted", zero_division=0)
        return accuracy, precision, recall, f1

    def printRules(self, max_depth: int = 4):
        if self.featureColumns is None:
            print("Model not trained yet.")
            return
        rules = export_text(
            self.model,
            feature_names=self.featureColumns,
            max_depth=max_depth,
        )
        print("\n── Decision Tree Rules (top levels) ──")
        print(rules)

    def saveModel(self):

        # Saves the decision tree model and its feature structure to a .joblib file.
        # Ensure the 'models' directory exists before saving
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(self.model,          MODEL_PATH)
        joblib.dump(self.featureColumns, FEATURES_PATH)
        print(f"Saved model    → {MODEL_PATH}")
        print(f"Saved features → {FEATURES_PATH}")

    def loadModel(self):
        # Loads the model and features from the .joblib file.
        self.model          = joblib.load(MODEL_PATH)
        self.featureColumns = joblib.load(FEATURES_PATH)
        print(f"Loaded DT model from {MODEL_PATH}")

    def _cleanData(self, data: pd.DataFrame, label_col: str = "Label") -> pd.DataFrame:
        #gets rid of data thats useless/causes errors
        data = data.replace([np.inf, -np.inf], np.nan)
        data = data.dropna()
        cols_to_drop = [c for c in COLUMNS_DROP if c in data.columns]
        return data.drop(columns=cols_to_drop)

    def preprocessTrainData(self, data: pd.DataFrame):
        label_col = detectLabelColumn(data)
        cleaned   = self._cleanData(data, label_col)
        ytrain    = cleaned[label_col].copy()
        X         = cleaned.drop(columns=[label_col])
        X         = pd.get_dummies(X)
        # Save feature columns to force test data to match
        self.featureColumns = X.columns.tolist()
        return X, ytrain

    def preprocessTestData(self, data: pd.DataFrame):
        
        # Preprocesses the test data to match the exact dimensional structure of the training data.
        
        label_col = detectLabelColumn(data)
        cleaned   = self._cleanData(data, label_col)
        ytest     = cleaned[label_col].copy()
        X         = cleaned.drop(columns=[label_col])
        X         = pd.get_dummies(X)
        # Reindex ensures the test set has the exact same dummy columns as the training set
        X         = X.reindex(columns=self.featureColumns, fill_value=0)
        return X, ytest


    def classify_flow(self, flow) -> tuple[str, float]:
        """
        Classify a live_classifier.Flow object using the loaded DT model.
        Uses extract_features() from flow_features.py
        """
        if self.featureColumns is None:
            raise RuntimeError("Model not loaded. Call loadModel() first.")

        features = extract_features(flow)
        X = pd.DataFrame([features]).reindex(columns=self.featureColumns, fill_value=0)
        X.replace([float("inf"), float("-inf")], 0, inplace=True)

        label      = self.model.predict(X)[0]
        proba      = self.model.predict_proba(X)[0]
        confidence = proba.max()

        return str(label), float(confidence)

def loadArchive(archive_dir: Path, sample_frac: float = 1.0) -> pd.DataFrame:
    #load CSV files
    csv_files = sorted(archive_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in '{archive_dir}'. "
            "Check that ARCHIVE_DIR points to the right folder."
        )

    print(f"Found {len(csv_files)} CSV file(s) in '{archive_dir}'")
    frames = []
    for f in csv_files:
        print(f"  Loading {f.name}...")
        df = pd.read_csv(f, low_memory=False)
        df.columns = df.columns.str.strip()   # CICIDS 2017 has leading spaces on many columns
        if sample_frac < 1.0:
            df = df.sample(frac=sample_frac, random_state=42)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    print(f"\nTotal rows: {len(combined):,}")
    try:
        lc = detectLabelColumn(combined)
        print(f"Label distribution:\n{combined[lc].value_counts()}\n")
    except KeyError:
        pass
    return combined

def main():
    #1. load all CSVs from archive
    data = loadArchive(ARCHIVE_DIR, sample_frac=0.5)

    dt_model = DecisionTreeModel()

    #2. train/test split
    train_data, test_data = train_test_split(
        data, test_size=0.2, random_state=42,
        stratify=data[detectLabelColumn(data)]
    )
    print(f"Train: {len(train_data):,}  |  Test: {len(test_data):,}\n")

    #3. preprocess
    print("Preprocessing data...")
    Xtrain, ytrain = dt_model.preprocessTrainData(train_data)
    Xtest,  ytest  = dt_model.preprocessTestData(test_data)

    #4. train
    print("Training Decision Tree model...")
    dt_model.fit(Xtrain, ytrain)
    print("Training complete.\n")

    #5. evaluate
    print("Evaluating model...")
    y_pred = dt_model.predict(Xtest)

    accuracy, precision, recall, f1 = dt_model.evaluate(ytest, y_pred)
    print("=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}  (weighted)")
    print(f"Recall    : {recall:.4f}  (weighted)")
    print(f"F1 Score  : {f1:.4f}  (weighted)")
    print()
    print("FULL CLASSIFICATION REPORT")
    print(classification_report(ytest, y_pred, zero_division=0))

    #6. print top decision rules
    dt_model.printRules(max_depth=4)

    #7. save
    print("Saving model...")
    dt_model.saveModel()
    print("Done!")


if __name__ == "__main__":
    main()
