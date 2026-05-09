"""
Verify Phase 2 ML: Compression Strategy Classifier.

Generates a 2000-row training corpus, trains a RandomForest,
evaluates with multiple metrics, and runs hard-assertion sanity tests.

Acceptance criteria:
    1. Accuracy > 70%
    2. Every class F1 >= 0.50
    3. No single class dominates predictions (> 60%)
    4. entropy_score in top-3 important features
    5. 6/6 sanity predictions correct
"""

import random
import sys
import numpy as np

# Fix seed for reproducibility
random.seed(42)
np.random.seed(42)

from ml.synthetic_generator import generate_training_corpus
from ml.classifier import (
    prepare_dataset, train_model, evaluate_model, predict_strategy,
)
from ml.model_store import save_model

PASS = "✅ PASS"
FAIL = "❌ FAIL"


def main():
    print("=" * 80)
    print("PHASE 2 ML: CLASSIFIER VERIFICATION")
    print("=" * 80)

    # ─── Step 1: Generate Training Corpus ───
    print("\n[1/5] Generating 2000-row training corpus...")
    corpus = generate_training_corpus(target_rows=2000)
    print(f"  Generated {len(corpus)} rows")

    from collections import Counter
    strat_dist = Counter(r.best_strategy for r in corpus)
    print(f"  Strategy distribution: {dict(strat_dist)}")

    # ─── Step 2: Prepare Dataset ───
    print("\n[2/5] Preparing dataset (stratified 80/20 split)...")
    data = prepare_dataset(corpus)
    print(f"  Train: {len(data['X_train'])} rows")
    print(f"  Test:  {len(data['X_test'])} rows")
    print(f"  Features: {data['feature_names']}")
    print(f"  Classes: {list(data['label_encoder'].classes_)}")

    # ─── Step 3: Train Model ───
    print("\n[3/5] Training RandomForestClassifier...")
    model = train_model(data["X_train"], data["y_train"])
    print(f"  Model: {model.__class__.__name__}")

    # ─── Step 4: Evaluate ───
    print("\n[4/5] Evaluating model...")
    results = evaluate_model(
        model, data["X_test"], data["y_test"],
        data["label_encoder"], data["feature_names"],
    )

    # Print results
    print(f"\n{'=' * 80}")
    print("CLASSIFICATION REPORT")
    print(f"{'=' * 80}")
    print(results["classification_report"])

    print(f"{'=' * 80}")
    print("CONFUSION MATRIX")
    print(f"{'=' * 80}")
    cm = results["confusion_matrix"]
    class_names = results["class_names"]
    # Header
    print(f"{'':24s}", end="")
    for name in class_names:
        print(f"{name[:12]:>13s}", end="")
    print()
    # Rows
    for i, name in enumerate(class_names):
        print(f"  {name:22s}", end="")
        for j in range(len(class_names)):
            print(f"{cm[i][j]:>13d}", end="")
        print()

    print(f"\n{'=' * 80}")
    print("FEATURE IMPORTANCE")
    print(f"{'=' * 80}")
    for feat, imp in results["feature_importance"].items():
        bar = "█" * int(imp * 50)
        print(f"  {feat:30s}: {imp:.4f}  {bar}")

    print(f"\n{'=' * 80}")
    print("PREDICTION DISTRIBUTION (test set)")
    print(f"{'=' * 80}")
    for strat, pct in sorted(results["prediction_shares"].items()):
        print(f"  {strat:24s}: {pct:.1f}%")

    # ─── Step 5: Acceptance Checks ───
    print(f"\n{'=' * 80}")
    print("ACCEPTANCE CRITERIA")
    print(f"{'=' * 80}")

    all_passed = True

    # Check 1: Accuracy > 70%
    acc = results["accuracy"]
    passed = acc > 0.70
    print(f"\n  Accuracy: {acc:.2%} (threshold: >70%)  {'  ' + PASS if passed else '  ' + FAIL}")
    if not passed:
        all_passed = False

    # Check 2: All class F1 >= 0.50
    f1s = results["per_class_f1"]
    min_f1_class = min(f1s, key=f1s.get)
    min_f1 = f1s[min_f1_class]
    passed = all(f >= 0.50 for f in f1s.values())
    print(f"  Min class F1: {min_f1:.4f} ({min_f1_class}) (threshold: >=0.50)  {'  ' + PASS if passed else '  ' + FAIL}")
    if not passed:
        all_passed = False

    # Check 3: No class dominates predictions > 60%
    max_share_class = max(results["prediction_shares"], key=results["prediction_shares"].get)
    max_share = results["prediction_shares"][max_share_class]
    passed = max_share < 60.0
    print(f"  Max prediction share: {max_share:.1f}% ({max_share_class}) (threshold: <60%)  {'  ' + PASS if passed else '  ' + FAIL}")
    if not passed:
        all_passed = False

    # Check 4: entropy_score in top-3 features
    top_3 = list(results["feature_importance"].keys())[:3]
    passed = "entropy_score" in top_3
    print(f"  Top-3 features: {top_3}  {'  ' + PASS if passed else '  ' + FAIL}")
    if not passed:
        all_passed = False

    # ─── Sanity Predictions ───
    print(f"\n{'=' * 80}")
    print("SANITY PREDICTIONS (hard assertions)")
    print(f"{'=' * 80}")

    sanity_cases = [
        {
            "desc": "Random binary (high entropy, compressed)",
            "features": {"file_type": "Other", "size_bytes": 1024,
                         "entropy_score": 0.98, "access_frequency": "HOT",
                         "already_compressed": True, "video_bitrate": 0,
                         "compressibility_delta": 1.0},
            "expected": "no_compression",
        },
        {
            "desc": "Large text log (low entropy, COLD)",
            "features": {"file_type": "Document", "size_bytes": 10_000_000,
                         "entropy_score": 0.25, "access_frequency": "COLD",
                         "already_compressed": False, "video_bitrate": 0,
                         "compressibility_delta": 0.20},
            "expected_set": ["max_compression", "balanced_compression"],
        },
        {
            "desc": "Medium JSON (moderate entropy, WARM)",
            "features": {"file_type": "Document", "size_bytes": 500_000,
                         "entropy_score": 0.40, "access_frequency": "WARM",
                         "already_compressed": False, "video_bitrate": 0,
                         "compressibility_delta": 0.35},
            "expected_set": ["max_compression", "balanced_compression", "fast_compression"],
        },
        {
            "desc": "Small HOT file",
            "features": {"file_type": "Other", "size_bytes": 2000,
                         "entropy_score": 0.60, "access_frequency": "HOT",
                         "already_compressed": False, "video_bitrate": 0,
                         "compressibility_delta": 0.90},
            "expected_set": ["no_compression", "fast_compression"],
        },
        {
            "desc": "Compressed video (h264)",
            "features": {"file_type": "Video", "size_bytes": 500_000_000,
                         "entropy_score": 0.96, "access_frequency": "COLD",
                         "already_compressed": True, "video_bitrate": 8_000_000,
                         "compressibility_delta": 0.99},
            "expected": "no_compression",
        },
        {
            "desc": "ZIP archive",
            "features": {"file_type": "Archive", "size_bytes": 50_000_000,
                         "entropy_score": 0.95, "access_frequency": "COLD",
                         "already_compressed": True, "video_bitrate": 0,
                         "compressibility_delta": 0.98},
            "expected": "no_compression",
        },
    ]

    sanity_pass = 0
    for case in sanity_cases:
        pred, conf = predict_strategy(
            model, data["encoders"], data["label_encoder"], case["features"],
        )
        # Check against expected
        expected = case.get("expected_set", [case.get("expected")])
        if isinstance(expected, str):
            expected = [expected]
        passed = pred in expected

        status = PASS if passed else FAIL
        print(f"\n  {case['desc']}")
        print(f"    Predicted: {pred} (confidence: {conf:.2%})")
        print(f"    Expected:  {expected}")
        print(f"    {status}")

        if passed:
            sanity_pass += 1
        else:
            all_passed = False

    # ─── Save Model ───
    print(f"\n{'=' * 80}")
    print("SAVING MODEL")
    print(f"{'=' * 80}")

    model_path = save_model(
        model=model,
        encoders=data["encoders"],
        label_encoder=data["label_encoder"],
        feature_names=data["feature_names"],
        metrics={
            "accuracy": results["accuracy"],
            "per_class_f1": results["per_class_f1"],
            "feature_importance": results["feature_importance"],
        },
    )
    print(f"  Saved to: {model_path}")

    # ─── Final Verdict ───
    print(f"\n{'=' * 80}")
    if all_passed:
        print(f"  🚀 ALL CHECKS PASSED — PHASE 2 CLASSIFIER READY")
    else:
        print(f"  ⛔ SOME CHECKS FAILED — review issues above")
    print(f"{'=' * 80}")

    # Hard assertions
    assert results["accuracy"] > 0.70, f"Accuracy {acc:.2%} < 70%"
    assert all(f >= 0.50 for f in f1s.values()), f"Class F1 below 0.50: {f1s}"
    assert max_share < 60.0, f"Class {max_share_class} dominates at {max_share:.1f}%"
    assert sanity_pass >= 5, f"Only {sanity_pass}/6 sanity tests passed"
    assert len(set(results["y_pred"])) >= 3, f"Only {len(set(results['y_pred']))} unique strategies predicted"

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
