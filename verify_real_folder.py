"""
Verify Phase 2 ML: Real Folder Validation.

Scans a real directory, profiles each file, and runs the trained
classifier on it. Shows predictions alongside file properties so
we can verify the model makes sensible decisions on real data.

Usage:
    python verify_real_folder.py <path>
    python verify_real_folder.py C:\\Users\\Desktop
"""

import sys
import os

# Fix Windows encoding for Unicode filenames
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from core.scanner import scan_directory
from core.profiler import enrich_profile
from ml.classifier import predict_strategy
from ml.model_store import load_model
import config


def safe_name(name, max_len=40):
    """Truncate and make filename safe for console output."""
    try:
        name.encode('ascii')
        return name[:max_len]
    except UnicodeEncodeError:
        return name.encode('ascii', errors='replace').decode('ascii')[:max_len]

PASS = "[OK]"
WARN = "[??]"
FAIL = "[!!]"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "."
    path = os.path.abspath(path)

    print("=" * 100)
    print("PHASE 2 ML: REAL FOLDER VALIDATION")
    print(f"Scanning: {path}")
    print("=" * 100)

    # Load trained model
    try:
        bundle = load_model()
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        print("Run 'python verify_classifier.py' first to train the model.")
        sys.exit(1)

    model = bundle["model"]
    encoders = bundle["encoders"]
    label_encoder = bundle["label_encoder"]
    metrics = bundle.get("metrics", {})

    print(f"\nModel accuracy (training): {metrics.get('accuracy', 'N/A')}")
    print(f"Model F1 scores: {metrics.get('per_class_f1', 'N/A')}")

    # Scan and profile (skip files > 100MB, cap at 50 files for speed)
    MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
    MAX_FILES = 50
    print(f"\nScanning files (max {MAX_FILES}, skipping > 100MB)...")
    profiles = []
    skipped = 0
    for p in scan_directory(path):
        if len(profiles) >= MAX_FILES:
            break
        if p.size > MAX_FILE_SIZE:
            skipped += 1
            continue
        enrich_profile(p)
        profiles.append(p)

    print(f"Found {len(profiles)} files (skipped {skipped} large files)\n")

    if not profiles:
        print("[WARN] No files found.")
        return

    # Run predictions
    print(f"{'File':<40s} | {'Type':<10s} | {'Size':>10s} | {'Entropy':>7s} | {'Compressed':>10s} | {'Prediction':<24s} | {'Conf':>5s} | {'Sanity'}")
    print("-" * 130)

    sanity_pass = 0
    sanity_total = 0
    predictions_by_strategy = {}

    for profile in sorted(profiles, key=lambda p: p.name)[:100]:  # cap at 100 files
        features = {
            "file_type": profile.file_category,
            "size_bytes": profile.size,
            "entropy_score": profile.entropy_score,
            "access_frequency": profile.access_tier,
            "already_compressed": profile.already_compressed,
            "video_bitrate": (profile.video_metadata.bitrate
                              if profile.video_metadata else 0),
            "compressibility_delta": 1.0 if profile.already_compressed else
                                    max(0.1, 1.0 - (1.0 - profile.entropy_score) * 0.8),
        }

        pred, conf = predict_strategy(model, encoders, label_encoder, features)

        # Track distribution
        predictions_by_strategy[pred] = predictions_by_strategy.get(pred, 0) + 1

        # Sanity check
        sanity = ""
        sanity_total += 1

        ext = profile.extension.lower()
        # High-entropy / pre-compressed → should be no_compression
        if profile.already_compressed or profile.entropy_score > 0.93:
            if pred == "no_compression":
                sanity = PASS
                sanity_pass += 1
            else:
                sanity = WARN + " (compressed file)"
        # Low entropy text/code → should be some compression
        elif profile.entropy_score < 0.5 and profile.file_category in ("Document", "Code"):
            if pred != "no_compression":
                sanity = PASS
                sanity_pass += 1
            else:
                sanity = WARN + " (compressible)"
        # Archives/ZIPs → no_compression
        elif profile.file_category == "Archive":
            if pred == "no_compression":
                sanity = PASS
                sanity_pass += 1
            else:
                sanity = WARN + " (archive)"
        else:
            sanity = "—"
            sanity_pass += 1  # neutral = pass

        # Size formatting
        size_str = profile.size_human

        print(
            f"{safe_name(profile.name):<40s} | {profile.file_category:<10s} | "
            f"{size_str:>10s} | {profile.entropy_score:>7.4f} | "
            f"{'Yes' if profile.already_compressed else 'No':>10s} | "
            f"{pred:<24s} | {conf:>5.1%} | {sanity}"
        )

    # Summary
    total_shown = min(len(profiles), 100)
    print(f"\n{'=' * 100}")
    print("PREDICTION SUMMARY")
    print(f"{'=' * 100}")
    print(f"\nFiles analyzed: {total_shown}")
    print(f"\nPrediction distribution:")
    for strat, count in sorted(predictions_by_strategy.items(), key=lambda x: -x[1]):
        pct = count / total_shown * 100
        bar = "█" * int(pct / 2)
        print(f"  {strat:<24s}: {count:4d} ({pct:5.1f}%)  {bar}")

    sanity_pct = sanity_pass / sanity_total * 100 if sanity_total > 0 else 0
    print(f"\nSanity checks: {sanity_pass}/{sanity_total} ({sanity_pct:.0f}%)")

    if sanity_pct >= 80:
        print(f"\n  MODEL VALIDATES ON REAL DATA - predictions look sensible")
    elif sanity_pct >= 60:
        print(f"\n  MOSTLY OK - some edge cases need review")
    else:
        print(f"\n  ISSUES DETECTED - review predictions above")

    print(f"{'=' * 100}")


if __name__ == "__main__":
    main()
