#!/usr/bin/env python3
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

warnings.filterwarnings("ignore")
from flow_features import extract_features

ARCHIVE_DIR  = Path("archive")    
MODELS_DIR   = Path("models")
MODEL_PATH   = MODELS_DIR / "logisticRegressionModel.pkl"
SCALER_PATH  = MODELS_DIR / "logisticRegressionScaler.pkl"
FEATURES_PATH = MODELS_DIR / "logisticRegressionFeatures.pkl"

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
        stripped_candidate = candidate.strip()
        if stripped_candidate in stripped_map:
            original = stripped_map[stripped_candidate]
            print(f"Label column detected (after stripping whitespace): '{original}'")
            return original

    print("\nERROR: Could not find a label column in your CSV.")
    print(f"Columns found ({len(df.columns)} total):")
    for col in df.columns:
        print(f"  '{col}'")
    print("\nAdd the correct name to LABEL_COL_CANDIDATES at the top of logRegression.py")
    raise KeyError("No label column found. See column list above.")


class LogisticRegressionModel:
    def __init__(self):
        """
        This will initialize the logistic regression model with specified parameters.
        max iterations is set to 1000 to make sure this converges - netflow is huge and may take a lot of iterations to converge.
        random_state is set to 42 to ensure reproducibility of results.
        """
        # Set up the logistic regression model
        self.model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight=None,   
            solver="lbfgs",             
            C=1.0,
        )
        self.scaler = StandardScaler()
        # Initialize feature_columns to None - will be used to ensure the same features are used
        self.featureColumns = None

    def fit(self, X_train, y_train):
        """
        This will fit the logistic regression model to the training data.
        """
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        """
        This will make predictions using the logistic regression model.
        """
        return self.model.predict(X_test)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def evaluate(self, y, y_pred):
        """
        This will evaluate the logistic regression model using accuracy, precision, recall, and F1 score.
        """
        accuracy  = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, average="weighted", zero_division=0)
        recall    = recall_score(y, y_pred, average="weighted", zero_division=0)
        f1        = f1_score(y, y_pred, average="weighted", zero_division=0)
        return accuracy, precision, recall, f1

    def saveModel(self):
        """
        This will save the logistic regression model to a file.
        """
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(self.model,         MODEL_PATH)
        joblib.dump(self.scaler,        SCALER_PATH)   # was missing — needed at inference
        joblib.dump(self.featureColumns, FEATURES_PATH)
        print(f"Saved model     → {MODEL_PATH}")
        print(f"Saved scaler    → {SCALER_PATH}")
        print(f"Saved features  → {FEATURES_PATH}")

    def loadModel(self):
        """
        This will load the logistic regression model from a file.
        """
        self.model         = joblib.load(MODEL_PATH)
        self.scaler        = joblib.load(SCALER_PATH)
        self.featureColumns = joblib.load(FEATURES_PATH)
        print(f"Loaded LR model from {MODEL_PATH}")

    def _cleanData(self, data: pd.DataFrame, label_col: str = "ANOMALY") -> pd.DataFrame:
        #cleans data of useless/error causing rows
        data = data.replace([np.inf, -np.inf], np.nan)
        data = data.dropna()
        cols_to_drop = [c for c in COLUMNS_DROP if c in data.columns]
        return data.drop(columns=cols_to_drop)

    def preprocessTrainData(self, data: pd.DataFrame):
        """
        This will preprocess the data by dropping the label column and returning the features and labels separately.
        """
        label_col = detectLabelColumn(data)
        cleaned   = self._cleanData(data, label_col)
        ytrain    = cleaned[label_col].copy()
        # This will drop the columns specified in columnsDrop from the data and store it into the x training data.
        X         = cleaned.drop(columns=[label_col])
        # This will convert the categorical features in the x training data into values.
        X         = pd.get_dummies(X)

        # This will save the feature columns to use in the test data preprocessing (ensures the same features are used).
        self.featureColumns = X.columns.tolist()   
        # This will normalize the training attributes
        Xtrain = self.scaler.fit_transform(X)       
        return Xtrain, ytrain

    def preprocessTestData(self, data: pd.DataFrame):
        """
        This will preprocess the data by dropping the label column and returning the features and labels separately.
        """
        label_col = detectLabelColumn(data)
        cleaned = self._cleanData(data, label_col)
        ytest   = cleaned[label_col].copy()
        # This will drop the columns specified in columnsDrop from the data.
        X       = cleaned.drop(columns=[label_col])
        # This will convert the categorical features in the x test data into values.
        X       = pd.get_dummies(X)

        # This will make sure all of the test data has the same features as the training data by reindexing to the same feature columns
        X     = X.reindex(columns=self.featureColumns, fill_value=0)
        # This will normalize the test attributes
        Xtest = self.scaler.transform(X)
        return Xtest, ytest

    def classify_flow(self, flow) -> tuple[str, float]:
        """
        Classify a live_classifier.Flow object using the loaded LR model.
        Uses extract_features() from flow_features.py
        """
        if self.featureColumns is None:
            raise RuntimeError("Model not loaded. Call loadModel() first.")

        features = extract_features(flow)
        X = pd.DataFrame([features]).reindex(columns=self.featureColumns, fill_value=0)
        X.replace([float("inf"), float("-inf")], 0, inplace=True)
        X_scaled = self.scaler.transform(X)

        label      = self.model.predict(X_scaled)[0]
        proba      = self.model.predict_proba(X_scaled)[0]
        confidence = proba.max()

        return str(label), float(confidence)
def loadArchive(archive_dir: Path, sample_frac: float = 1.0) -> pd.DataFrame:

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
    #1. load all CSVs from the archive folder
    data = loadArchive(ARCHIVE_DIR, sample_frac=0.5)

    logRegM = LogisticRegressionModel()

    #2. Split into train/test — no separate files needed
    train_data, test_data = train_test_split(
        data, test_size=0.2, random_state=42,
        stratify=data[detectLabelColumn(data)]
    )
    print(f"Train: {len(train_data):,}  |  Test: {len(test_data):,}\n")

    #3. preprocess
    Xtrain, ytrain = logRegM.preprocessTrainData(train_data)
    Xtest,  ytest  = logRegM.preprocessTestData(test_data)

    #4. train
    print("Training logistic regression model...")
    logRegM.fit(Xtrain, ytrain)
    print("Training complete.\n")

    #5. evaluate
    y_pred = logRegM.predict(Xtest)
    accuracy, precision, recall, f1 = logRegM.evaluate(ytest, y_pred)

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

    #6. Save
    logRegM.saveModel()


if __name__ == "__main__":
    main()
