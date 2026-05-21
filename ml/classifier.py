"""
Compression Strategy Classifier — Phase 2 ML.

Trains a RandomForest model to predict the best compression strategy
from file features, replacing expensive real-time benchmarking with
instant ML prediction.

Pipeline:
    1. prepare_dataset() → feature matrix + labels + encoders
    2. train_model()     → fitted CalibratedClassifierCV(RandomForestClassifier)
    3. evaluate_model()  → confusion matrix, per-class F1, feature importance
    4. predict_strategy() → (label, confidence) for new files

Safe features (no leakage):
    Numeric:     size_log, entropy_score, video_bitrate,
                 compressibility_delta
    Categorical: file_type, access_frequency, already_compressed, is_video
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)

from storage.models import TrainingRow
import config


# ─────────────────────────────────────────────
# Feature Configuration (safe — no leakage)
# ─────────────────────────────────────────────

NUMERIC_FEATURES = [
    "size_log",
    "entropy_score",
    "video_bitrate",
    "compressibility_delta",
    "delta_percentage",
    "semantic_distance",
]

CATEGORICAL_FEATURES = [
    "file_type",
    "access_frequency",
    "already_compressed",
    "is_video",
]

ALL_FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Strategy classes
STRATEGY_CLASSES = [
    "no_compression",
    "fast_compression",
    "balanced_compression",
    "max_compression",
]


# ─────────────────────────────────────────────
# Step 1: Dataset Preparation
# ─────────────────────────────────────────────

def prepare_dataset(
    rows: List[TrainingRow],
    test_size: float = 0.20,
    random_state: int = 42,
) -> Dict:
    """
    Convert TrainingRow objects into sklearn-ready arrays.
    
    Encoding:
        - Categoricals: LabelEncoder
        - Numerics: log1p for size, others as-is
    
    Args:
        rows: List of TrainingRow objects
        test_size: Fraction for test split (default 0.20)
        random_state: Random seed for reproducibility
    
    Returns:
        Dict with keys: X_train, X_test, y_train, y_test,
                        feature_names, encoders, label_encoder
    """
    # Extract raw values
    raw_data = []
    labels = []

    for row in rows:
        size_log = np.log1p(row.size_bytes)
        is_video = 1 if row.video_bitrate > 0 else 0
        raw_data.append({
            "size_log": size_log,
            "entropy_score": row.entropy_score,
            "video_bitrate": row.video_bitrate,
            "compressibility_delta": row.compressibility_delta,
            "delta_percentage": getattr(row, "delta_percentage", 1.0),
            "semantic_distance": getattr(row, "semantic_distance", -1.0),
            "file_type": row.file_type,
            "access_frequency": row.access_frequency,
            "already_compressed": int(row.already_compressed),
            "is_video": is_video,
        })
        labels.append(row.best_strategy)

    # Fit categorical encoders
    encoders = {}
    for col in CATEGORICAL_FEATURES:
        le = LabelEncoder()
        values = [d[col] for d in raw_data]
        le.fit(list(set(values)))
        encoders[col] = le

    # Build feature matrix
    X = np.zeros((len(raw_data), len(ALL_FEATURE_NAMES)), dtype=np.float64)

    for i, d in enumerate(raw_data):
        # Numerics
        for j, col in enumerate(NUMERIC_FEATURES):
            X[i, j] = d[col]
            
        # Categoricals
        num_len = len(NUMERIC_FEATURES)
        for j, col in enumerate(CATEGORICAL_FEATURES):
            # transform using fitted encoder
            encoded_val = encoders[col].transform([d[col]])[0]
            X[i, num_len + j] = encoded_val

    # Encode labels
    label_enc = LabelEncoder()
    label_enc.fit(STRATEGY_CLASSES)
    y = label_enc.transform(labels)

    # Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    feature_names = (
        NUMERIC_FEATURES +
        [f"{f}_encoded" for f in CATEGORICAL_FEATURES]
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "encoders": encoders,
        "label_encoder": label_enc,
    }


# ─────────────────────────────────────────────
# Step 2: Model Training
# ─────────────────────────────────────────────

def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 120,
    random_state: int = 42,
) -> CalibratedClassifierCV:
    """
    Train a Calibrated RandomForestClassifier with balanced class weights.
    
    cv=3 ensures realistic probabilities using a held-out split per fold.
    
    Args:
        X_train: Training feature matrix
        y_train: Training labels (encoded)
        n_estimators: Number of trees (default 120)
        random_state: Random seed
    
    Returns:
        Fitted CalibratedClassifierCV
    """
    base = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=random_state,
        max_depth=15,
        min_samples_leaf=5,
        n_jobs=-1,
    )
    
    # Wrap in CalibratedClassifierCV for smooth predict_proba
    model = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    model.fit(X_train, y_train)
    return model


# ─────────────────────────────────────────────
# Step 3: Model Evaluation
# ─────────────────────────────────────────────

def evaluate_model(
    model: CalibratedClassifierCV,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder: LabelEncoder,
    feature_names: List[str],
) -> Dict:
    """
    Comprehensive model evaluation with multiple metrics.
    
    Returns:
        Dict with: accuracy, per_class_f1, confusion_matrix,
                   classification_report, feature_importance
    """
    y_pred = model.predict(X_test)
    class_names = label_encoder.classes_

    # Accuracy
    acc = accuracy_score(y_test, y_pred)

    # Per-class F1
    f1_per_class = f1_score(y_test, y_pred, average=None, labels=range(len(class_names)))
    f1_dict = {name: round(f1, 4) for name, f1 in zip(class_names, f1_per_class)}

    # Classification report (text), forces minimum digits logic via strings
    report = classification_report(
        y_test, y_pred,
        target_names=class_names,
        zero_division=0,
        digits=3,
    )

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=range(len(class_names)))

    # Feature importance (must average across internal calibrated estimators)
    if hasattr(model, 'calibrated_classifiers_'):
        importances = np.mean([clf.estimator.feature_importances_ for clf in model.calibrated_classifiers_], axis=0)
    else:
        # Fallback if bare model
        importances = getattr(model, 'feature_importances_', np.zeros(len(feature_names)))
        
    importance_dict = {
        name: round(imp, 4)
        for name, imp in sorted(
            zip(feature_names, importances),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    # Prediction check
    pred_counts = Counter(y_pred)
    total_preds = len(y_pred)
    pred_shares = {class_names[k]: round(v / total_preds * 100, 1) for k, v in pred_counts.items()}

    return {
        "accuracy": round(acc, 4),
        "per_class_f1": f1_dict,
        "classification_report": report,
        "confusion_matrix": cm,
        "class_names": list(class_names),
        "feature_importance": importance_dict,
        "prediction_shares": pred_shares,
        "y_pred": y_pred,  # so we can assertion check unique classes
    }


# ─────────────────────────────────────────────
# Step 4: Prediction
# ─────────────────────────────────────────────

def predict_strategy(
    model,
    encoders: Dict[str, LabelEncoder],
    label_encoder: LabelEncoder,
    features: Dict,
) -> Tuple[str, float]:
    """
    Predict the best compression strategy for a file.
    Includes hardware bypasses for small files, and safe fallbacks for low confidence.
    """
    # 1. Hardware speed bypasses
    size_bytes = features.get("size_bytes", 0)
    if size_bytes < getattr(config, 'MIN_BENCHMARK_SIZE', 1024):
        return "no_compression", 1.0

    # 2. Build feature vector
    x = np.zeros((1, len(ALL_FEATURE_NAMES)), dtype=np.float64)
    
    # Numerics
    x[0, 0] = np.log1p(size_bytes)
    x[0, 1] = features.get("entropy_score", 0.0)
    x[0, 2] = features.get("video_bitrate", 0)
    x[0, 3] = features.get("compressibility_delta", 1.0)
    x[0, 4] = features.get("delta_percentage", 1.0)
    x[0, 5] = features.get("semantic_distance", -1.0)

    # Derive Categoricals
    v_bitrate = features.get("video_bitrate", 0)
    items = {
        "file_type": features.get("file_type", "Other"),
        "access_frequency": features.get("access_frequency", "COLD"),
        "already_compressed": int(features.get("already_compressed", False)),
        "is_video": 1 if v_bitrate > 0 else 0,
    }

    # Apply categoricals safely
    num_len = len(NUMERIC_FEATURES)
    for j, col in enumerate(CATEGORICAL_FEATURES):
        le = encoders.get(col)
        val = items[col]
        # Handle unseen gracefully by picking 0 mode if missing
        if val in le.classes_:
            x[0, num_len + j] = le.transform([val])[0]
        else:
            x[0, num_len + j] = 0

    # 3. Predict Probability
    proba = model.predict_proba(x)[0]
    idx = proba.argmax()
    confidence = float(proba[idx])
    label = label_encoder.inverse_transform([idx])[0]

    # 4. Safe Fallback
    if confidence < 0.50:
        entropy = features.get("entropy_score", 0.0)
        is_already_compressed = bool(features.get("already_compressed", False))
        size_bytes_i = features.get("size_bytes", 0)
        
        if is_already_compressed or entropy > 7.5:
            return "no_compression", confidence
        elif size_bytes_i < getattr(config, 'MIN_BENCHMARK_SIZE', 1024) * 512:
            return "fast_compression", confidence
        else:
            return "balanced_compression", confidence

    return label, round(confidence, 4)


def predict_strategy_batch(
    model,
    encoders: Dict[str, LabelEncoder],
    label_encoder: LabelEncoder,
    features_list: List[Dict],
) -> List[Tuple[str, float]]:
    """
    Predict the best compression strategy for a batch of files.
    Much faster than calling predict_strategy in a loop.
    Returns [(label, confidence), ...]
    """
    n = len(features_list)
    if n == 0:
        return []

    x = np.zeros((n, len(ALL_FEATURE_NAMES)), dtype=np.float64)
    # Quick assert for safety guardrails
    assert x.shape[1] == len(ALL_FEATURE_NAMES), f"Expected shape [n, {len(ALL_FEATURE_NAMES)}]"
    
    bypasses = {}  # index -> (label, confidence)

    num_len = len(NUMERIC_FEATURES)
    for i, features in enumerate(features_list):
        # 1. Hardware speed bypasses
        size_bytes = features.get("size_bytes", 0)
        if size_bytes < getattr(config, 'MIN_BENCHMARK_SIZE', 1024):
            bypasses[i] = ("no_compression", 1.0)
            continue

        # Numerics
        x[i, 0] = np.log1p(size_bytes)
        x[i, 1] = features.get("entropy_score", 0.0)
        x[i, 2] = features.get("video_bitrate", 0)
        x[i, 3] = features.get("compressibility_delta", 1.0)
        x[i, 4] = features.get("delta_percentage", 1.0)
        x[i, 5] = features.get("semantic_distance", -1.0)

        # Categoricals
        v_bitrate = features.get("video_bitrate", 0)
        items = {
            "file_type": features.get("file_type", "Other"),
            "access_frequency": features.get("access_frequency", "COLD"),
            "already_compressed": int(features.get("already_compressed", False)),
            "is_video": 1 if v_bitrate > 0 else 0,
        }

        for j, col in enumerate(CATEGORICAL_FEATURES):
            le = encoders.get(col)
            val = items[col]
            if val in le.classes_:
                x[i, num_len + j] = le.transform([val])[0]
            else:
                x[i, num_len + j] = 0

    # Execute ML in one shot
    probas = model.predict_proba(x)
    max_idxs = probas.argmax(axis=1)
    confidences = probas[np.arange(n), max_idxs]
    labels = label_encoder.inverse_transform(max_idxs)

    results = []
    for i in range(n):
        if i in bypasses:
            results.append(bypasses[i])
            continue

        conf = float(confidences[i])
        lbl = labels[i]
        
        # 4. Safe Fallback
        if conf < 0.50:
            entropy = features_list[i].get("entropy_score", 0.0)
            is_already_compressed = bool(features_list[i].get("already_compressed", False))
            size_bytes_i = features_list[i].get("size_bytes", 0)
            
            if is_already_compressed or entropy > 7.5:
                results.append(("no_compression", conf))
            elif size_bytes_i < getattr(config, 'MIN_BENCHMARK_SIZE', 1024) * 512:
                results.append(("fast_compression", conf))
            else:
                results.append(("balanced_compression", conf))
        else:
            results.append((lbl, round(conf, 4)))

    return results


def retrain_model_from_db(db_path: Optional[str] = None) -> Tuple[Optional[str], Optional[dict]]:
    """
    Retrain the RandomForest model using all benchmark data and profiles in the SQLite database,
    plus synthetic training corpus, and save the model file.
    """
    from storage.database import DatabaseManager
    from ml.dataset_builder import build_full_dataset
    from ml.synthetic_generator import generate_training_corpus
    from ml.model_store import save_model

    # Use a fresh connection
    with DatabaseManager(db_path) as db:
        benchmarks = db.get_all_benchmarks()
        profiles = db.get_all_profiles()
        
        if not benchmarks:
            print("[Retrain] No benchmarks found in database. Cannot retrain.")
            return None, None
            
        print(f"[Retrain] Loading {len(benchmarks)} benchmarks and {len(profiles)} profiles from DB...")
        
        corpus = []
        real_corpus = build_full_dataset(benchmarks, profiles)
        corpus.extend(real_corpus)
        
        # Add synthetic corpus for balanced strategy representation
        synthetic_corpus = generate_training_corpus(target_rows=2000)
        corpus.extend(synthetic_corpus)
        
        print(f"[Retrain] Total dataset size: {len(corpus)} rows ({len(real_corpus)} real/augmented, {len(synthetic_corpus)} synthetic)")
        
        # Prepare, train, evaluate
        data = prepare_dataset(corpus)
        model = train_model(data["X_train"], data["y_train"])
        results = evaluate_model(
            model, data["X_test"], data["y_test"],
            data["label_encoder"], data["feature_names"],
        )
        
        # Save model
        model_path = save_model(
            model=model,
            encoders=data["encoders"],
            label_encoder=data["label_encoder"],
            feature_names=data["feature_names"],
            metrics={"accuracy": results["accuracy"], "per_class_f1": results["per_class_f1"]},
        )
        
        # Update last_trained_benchmark_count in metadata
        db.set_metadata("last_trained_benchmark_count", str(len(benchmarks)))
        
        print(f"[Retrain] Retraining complete. Saved model to {model_path} with accuracy {results['accuracy']:.2%}")
        return model_path, results
