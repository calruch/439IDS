"""
dataset: https://www.unb.ca/cic/datasets/ids-2017.html
"""

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path("./archive")

FEATURES = [
    " Flow Duration",
    " Total Fwd Packets",
    " Total Backward Packets",
    "Total Length of Fwd Packets",
    " Total Length of Bwd Packets",
    " Fwd Packet Length Max",
    " Fwd Packet Length Min",
    " Fwd Packet Length Mean",
    " Bwd Packet Length Max",
    " Bwd Packet Length Min",
    " Bwd Packet Length Mean",
    " Flow Bytes/s",
    " Flow Packets/s",
    " Flow IAT Mean",     
    " Flow IAT Std",
    " Fwd IAT Total",
    " Fwd IAT Mean",
    " Bwd IAT Total",
    " Bwd IAT Mean",
    " Fwd PSH Flags",     
    " Bwd PSH Flags",
    " Fwd URG Flags",
    " Bwd URG Flags",
    " Fwd Header Length",
    " Bwd Header Length",
    " Fwd Packets/s",
    " Bwd Packets/s",
    " Min Packet Length",
    " Max Packet Length",
    " Packet Length Mean",
    " Packet Length Std",
    " Packet Length Variance",
    " FIN Flag Count",
    " SYN Flag Count",
    " RST Flag Count",
    " PSH Flag Count",
    " ACK Flag Count",
    " URG Flag Count",
    " CWE Flag Count",
    " ECE Flag Count",
    " Down/Up Ratio",
    " Average Packet Size",
    " Avg Fwd Segment Size",
    " Avg Bwd Segment Size",
    " Subflow Fwd Packets",
    " Subflow Fwd Bytes",
    " Subflow Bwd Packets",
    " Subflow Bwd Bytes",
    " Init_Win_bytes_forward",
    " Init_Win_bytes_backward",
    " act_data_pkt_fwd",
    " min_seg_size_forward",
    "Active Mean",
    " Active Std",
    " Active Max",
    " Active Min",
    "Idle Mean",
    " Idle Std",
    " Idle Max",
    " Idle Min",
]

LABEL_COL = " Label"

def load_data(data_dir: Path, sample_frac: float = 0.3) -> pd.DataFrame:

    csv_files = list(data_dir.glob("*.csv"))

    print(f"Found {len(csv_files)} CSV files")
    frames = []
    for f in csv_files:
        print(f"  Loading {f.name}...")
        df = pd.read_csv(f, low_memory=False)
        df.columns = df.columns.str.strip() 
        if sample_frac < 1.0:
            df = df.sample(frac=sample_frac, random_state=42)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    print(f"\nTotal rows loaded: {len(combined):,}")
    print(f"Label distribution:\n{combined[LABEL_COL.strip()].value_counts()}\n")
    return combined

def preprocess(df: pd.DataFrame):
    df.columns = df.columns.str.strip()
    features_stripped = [f.strip() for f in FEATURES]
    available = [f for f in features_stripped if f in df.columns]
    missing = set(features_stripped) - set(available)
    if missing:
        print(f"Warning: {len(missing)} features not found, skipping: {missing}")

    X = df[available].copy()
    y_raw = df["Label"].copy()
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    mask = X.notna().all(axis=1)
    X = X[mask]
    y_raw = y_raw[mask]

    print(f"Rows after dropping inf/NaN: {len(X):,}")

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    print(f"Classes: {list(le.classes_)}\n")
    return X, y, le


def build_pipeline(n_neighbors: int = 7) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(
            n_neighbors=n_neighbors,
            metric="manhattan",       #more robust to outliers than euclidean
            weights="distance",       #closer neighbors vote more strongly
            algorithm="ball_tree",    #faster than brute force for this size
            n_jobs=-1,                #use all CPU cores
        ))
    ])


def tune_k(X_train, y_train, k_range=range(3, 16, 2)):
    #cross validate to find best k
    print("Tuning k via 3-fold cross-validation...")
    scores = []
    for k in k_range:
        pipe = build_pipeline(n_neighbors=k)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        #macro F1 is fairer than accuracy on imbalanced classes
        s = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        scores.append(s.mean())
        print(f"  k={k:2d}  macro-F1={s.mean():.4f} ± {s.std():.4f}")

    best_k = list(k_range)[np.argmax(scores)]
    print(f"\nBest k: {best_k} (macro-F1={max(scores):.4f})\n")

    plt.figure(figsize=(7, 4))
    plt.plot(list(k_range), scores, marker="o", color="#1D9E75")
    plt.axvline(best_k, color="#D85A30", linestyle="--", label=f"best k={best_k}")
    plt.xlabel("k"); plt.ylabel("Macro F1"); plt.title("KNN: k tuning (CV)")
    plt.legend(); plt.tight_layout()
    plt.savefig("k_tuning.png", dpi=150); plt.close()
    print("Saved k_tuning.png")
    return best_k


def anomaly_score(pipe: Pipeline, X: np.ndarray) -> np.ndarray:
    scaler = pipe.named_steps["scaler"]
    knn_model = pipe.named_steps["knn"]
    X_scaled = scaler.transform(X)
    distances, _ = knn_model.kneighbors(X_scaled)
    return distances.mean(axis=1)   # average distance to k neighbors


def evaluate(pipe, X_test, y_test, le, threshold_pct=95):
    y_pred = pipe.predict(X_test)
    print("=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    #confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title("KNN Confusion Matrix — CICIDS 2017")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150); plt.close()
    print("Saved confusion_matrix.png")

    #anomaly score distribution
    scores = anomaly_score(pipe, X_test)
    threshold = np.percentile(scores, threshold_pct)

    benign_idx = np.where(y_test == le.transform(["BENIGN"])[0])[0]
    attack_idx = np.where(y_test != le.transform(["BENIGN"])[0])[0]

    plt.figure(figsize=(9, 4))
    plt.hist(scores[benign_idx], bins=80, alpha=0.6, color="#1D9E75", label="Benign", density=True)
    plt.hist(scores[attack_idx], bins=80, alpha=0.6, color="#D85A30", label="Attack", density=True)
    plt.axvline(threshold, color="#7F77DD", linestyle="--",
                label=f"Threshold (p{threshold_pct}) = {threshold:.3f}")
    plt.xlabel("Avg. distance to k neighbors"); plt.ylabel("Density")
    plt.title("Anomaly Score Distribution")
    plt.legend(); plt.tight_layout()
    plt.savefig("anomaly_scores.png", dpi=150); plt.close()
    print("Saved anomaly_scores.png")

    #how many attacks would the distance threshold catch
    flagged = scores > threshold
    caught = flagged[attack_idx].sum()
    fp = flagged[benign_idx].sum()
    print(f"\nDistance threshold (p{threshold_pct} = {threshold:.3f}):")
    print(f"  Attacks flagged by distance alone: {caught}/{len(attack_idx)} "
          f"({100*caught/len(attack_idx):.1f}%)")
    print(f"  Benign flows false-flagged:         {fp}/{len(benign_idx)} "
          f"({100*fp/len(benign_idx):.1f}%)")

    return scores, threshold


def predict_single_flow(pipe, le, flow_features: dict):
    scaler = pipe.named_steps["scaler"]
    knn_model = pipe.named_steps["knn"]
    feature_names = scaler.feature_names_in_
    row = pd.DataFrame([flow_features]).reindex(columns=feature_names, fill_value=0)

    row_scaled = scaler.transform(row)
    label_int = knn_model.predict(row_scaled)[0]
    proba = knn_model.predict_proba(row_scaled)[0]
    distances, neighbor_idx = knn_model.kneighbors(row_scaled)

    print(f"\nPredicted label  : {le.inverse_transform([label_int])[0]}")
    print(f"Confidence        : {proba.max():.2%}")
    print(f"Avg neighbor dist : {distances.mean():.4f}")
    print("Top class probabilities:")
    for cls, p in sorted(zip(le.classes_, proba), key=lambda x: -x[1])[:5]:
        bar = "█" * int(p * 30)
        print(f"  {cls:<30} {p:.3f}  {bar}")

def visualize_clusters(X, y, le, sample_size=10000):
    if len(X) > sample_size:
        idx = np.random.choice(len(X), sample_size, replace=False)
        X = X.iloc[idx]
        y = y[idx]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(12, 8))

    classes = np.unique(y)

    for cls in classes:
        mask = y == cls

        plt.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=8,
            alpha=0.5,
            label=le.inverse_transform([cls])[0]
        )

def visualize_anomalies(pipe, X_test, y_test, threshold):
    scaler = pipe.named_steps["scaler"]

    X_scaled = scaler.transform(X_test)

    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_scaled)

    scores = anomaly_score(pipe, X_test)

    plt.figure(figsize=(12,8))

    sc = plt.scatter(
        X_2d[:,0],
        X_2d[:,1],
        c=scores,
        s=8,
        alpha=0.7
    )

    plt.colorbar(sc, label="Anomaly Score")

    anomalies = scores > threshold

    plt.scatter(
        X_2d[anomalies,0],
        X_2d[anomalies,1],
        s=40,
        marker="x"
    )

    plt.title("Network Traffic Anomaly Visualization")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")

    plt.tight_layout()
    plt.savefig("anomaly_clusters.png", dpi=200)
    plt.close()

    print("Saved anomaly_clusters.png")

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("CICIDS2017 Traffic Visualization (PCA)")
    plt.legend(markerscale=3, fontsize=8)
    plt.tight_layout()

    plt.savefig("traffic_clusters_pca.png", dpi=200)
    plt.close()

    print("Saved traffic_clusters_pca.png")

if __name__ == "__main__":

    #load data
    df = load_data(DATA_DIR, sample_frac=0.5)

    #preprocess
    X, y, le = preprocess(df)
    '''
    visualize_clusters(X, y, le)
    '''
    #train/test split stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train):,} samples  |  Test: {len(X_test):,} samples\n")

    #tune k... just set to like 7 or something if you want to skip
    #best_k = tune_k(X_train, y_train, k_range=range(3, 14, 2))
    best_k = 5

    #train final model
    print(f"Training final model with k={best_k}...")
    pipe = build_pipeline(n_neighbors=best_k)
    pipe.fit(X_train, y_train)
    print("Training complete.\n")

    #evaluate
    scores, threshold = evaluate(pipe, X_test, y_test, le)

    '''
    visualize_anomalies(
    pipe,
    X_test,
    y_test,
    threshold
    )
    '''
    #classify single example flow
    example_flow = {
        "Flow Duration": 58000,
        "Total Fwd Packets": 6,
        "Total Backward Packets": 4,
        "Total Length of Fwd Packets": 480,
        "Total Length of Bwd Packets": 320,
        "Flow Bytes/s": 13793.1,
        "Flow Packets/s": 172.4,
        "SYN Flag Count": 1,
        "ACK Flag Count": 5,
        "RST Flag Count": 0,
        "FIN Flag Count": 1,
        "Average Packet Size": 80.0,
        "Packet Length Mean": 80.0,
    }
    predict_single_flow(pipe, le, example_flow)

    #save the model for later
    import joblib
    joblib.dump(pipe, "knn_cicids2017.joblib")
    joblib.dump(le, "label_encoder.joblib")
    print("\nModel saved to knn_cicids2017.joblib")
    print("Label encoder saved to label_encoder.joblib")

    #to reload and use later:
    #pipe = joblib.load("knn_cicids2017.joblib")
    #le   = joblib.load("label_encoder.joblib")
