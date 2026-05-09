"""
Model Store — Phase 2 ML: Persistence.

Save and load trained classifier models with their encoders,
enabling prediction without retraining.
"""

import os
import pickle
from typing import Dict, Any

# Default model path (relative to project root)
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "trained_model.pkl",
)


def save_model(
    model: Any,
    encoders: Dict,
    label_encoder: Any,
    feature_names: list,
    metrics: Dict = None,
    path: str = None,
) -> str:
    """
    Save trained model, encoders, and metadata to a pickle file.
    
    Args:
        model: Trained sklearn model
        encoders: Dict of fitted LabelEncoders for categorical features
        label_encoder: Fitted LabelEncoder for strategy labels
        feature_names: List of feature names (in order)
        metrics: Optional evaluation metrics dict
        path: Save path (default: ml/trained_model.pkl)
    
    Returns:
        Absolute path of saved file
    """
    if path is None:
        path = DEFAULT_MODEL_PATH

    bundle = {
        "model": model,
        "encoders": encoders,
        "label_encoder": label_encoder,
        "feature_names": feature_names,
        "metrics": metrics or {},
    }

    path = os.path.abspath(path)
    with open(path, "wb") as f:
        pickle.dump(bundle, f)

    return path


def load_model(path: str = None) -> Dict:
    """
    Load a saved model bundle.
    
    Args:
        path: Path to .pkl file (default: ml/trained_model.pkl)
    
    Returns:
        Dict with keys: model, encoders, label_encoder, feature_names, metrics
    
    Raises:
        FileNotFoundError: If model file doesn't exist
    """
    if path is None:
        path = DEFAULT_MODEL_PATH

    path = os.path.abspath(path)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No trained model found at: {path}\n"
            "Run: python main.py ./test_data --train-model"
        )

    with open(path, "rb") as f:
        bundle = pickle.load(f)

    return bundle


def model_exists(path: str = None) -> bool:
    """Check if a trained model file exists."""
    if path is None:
        path = DEFAULT_MODEL_PATH
    return os.path.exists(os.path.abspath(path))
