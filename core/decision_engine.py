"""
Hybrid Decision Engine — Phase 3 Intelligence (Batch Optimized).

Evaluates FeatureVectors using a fast rule-based bypass layer for immediate
hardware decisions (deduplication, hot tier protection, raw video parsing).
If the file qualifies for compression/archival, it defers to the ML Model
(Phase 2) to predict the mathematically optimal compression strategy via batch inference.
"""

from typing import List, Dict, Optional, Tuple
from collections import Counter

from storage.models import FeatureVector, Decision
import config

try:
    from ml.classifier import predict_strategy_batch, ALL_FEATURE_NAMES
except ImportError:
    predict_strategy_batch = None
    ALL_FEATURE_NAMES = []


# ─────────────────────────────────────────────
# Pre-ML Rule Bypasses (Hardware/Logic overrides)
# ─────────────────────────────────────────────

def _rule_duplicate(fv: FeatureVector) -> Optional[Decision]:
    if not fv.is_duplicate:
        return None
    extra_copies = fv.duplicate_count - 1
    savings = fv.size_bytes * extra_copies // fv.duplicate_count
    return Decision(
        path=fv.path, name=fv.name, action="deduplicate-chunks",
        confidence=0.95, confidence_band="HIGH", is_ml_predicted=False,
        decision_source="RULE",
        reasoning=f"File has {fv.duplicate_count} identical copies. Keeping one copy saves ~{extra_copies} redundant copies.",
        priority="HIGH", estimated_savings=savings,
        rules_triggered=["RULE_1_DUPLICATE"]
    )

def _rule_semantic_duplicate(fv: FeatureVector) -> Optional[Decision]:
    if not (0.0 <= fv.semantic_distance <= 0.5):
        return None
    savings = int(fv.size_bytes * 0.90)  # assume 90% savings if we deduplicate
    return Decision(
        path=fv.path, name=fv.name, action="deduplicate-semantically",
        confidence=0.90, confidence_band="HIGH", is_ml_predicted=False,
        decision_source="RULE",
        reasoning=f"File has a conceptual duplicate (distance: {fv.semantic_distance:.4f}). Consolidating versions saves space.",
        priority="HIGH", estimated_savings=savings,
        rules_triggered=["RULE_SEMANTIC_DUPLICATE"]
    )

def _rule_near_duplicate(fv: FeatureVector) -> Optional[Decision]:
    if fv.delta_percentage >= 0.20 or fv.delta_percentage < 0.0:
        return None
    savings = int(fv.size_bytes * (1.0 - fv.delta_percentage))
    return Decision(
        path=fv.path, name=fv.name, action="deduplicate-chunks",
        confidence=0.90, confidence_band="HIGH", is_ml_predicted=False,
        decision_source="RULE",
        reasoning=f"File shares {1.0 - fv.delta_percentage:.1%} of Content-Defined Chunks with another file. CDC saves ~{1.0 - fv.delta_percentage:.1%}.",
        priority="HIGH", estimated_savings=savings,
        rules_triggered=["RULE_NEAR_DUPLICATE"]
    )

def _rule_hot_protection(fv: FeatureVector) -> Optional[Decision]:
    if fv.access_frequency != "HOT" or fv.is_duplicate:
        return None
    return Decision(
        path=fv.path, name=fv.name, action="skip",
        confidence=0.90, confidence_band="HIGH", is_ml_predicted=False,
        decision_source="RULE",
        reasoning=f"File was recently accessed (HOT tier, {fv.days_since_access}d ago). Skipped to preserve read performance.",
        priority="LOW", estimated_savings=0,
        rules_triggered=["RULE_2_HOT_PROTECTION"]
    )

def _rule_raw_video(fv: FeatureVector) -> Optional[Decision]:
    if fv.video_redundancy != "HIGH":
        return None
    savings = int(fv.size_bytes * 0.70)
    return Decision(
        path=fv.path, name=fv.name, action="transcode",
        confidence=0.90, confidence_band="HIGH", is_ml_predicted=False,
        decision_source="RULE",
        reasoning=f"Video has HIGH redundancy ({fv.video_codec}, {fv.video_bitrate // 1000}kbps). Transcoding to HEVC could save ~70% space.",
        priority="HIGH", estimated_savings=savings,
        rules_triggered=["RULE_3_RAW_VIDEO"]
    )

def _rule_moderate_video(fv: FeatureVector) -> Optional[Decision]:
    if fv.video_redundancy != "MEDIUM":
        return None
    savings = int(fv.size_bytes * 0.35)
    return Decision(
        path=fv.path, name=fv.name, action="transcode",
        confidence=0.70, confidence_band="MEDIUM", is_ml_predicted=False,
        decision_source="RULE",
        reasoning=f"Video has MEDIUM redundancy ({fv.video_codec}, {fv.video_bitrate // 1000}kbps). Transcoding could yield moderate space savings.",
        priority="MEDIUM", estimated_savings=savings,
        rules_triggered=["RULE_4_MODERATE_VIDEO"]
    )


# ─────────────────────────────────────────────
# Decision Engine Class
# ─────────────────────────────────────────────

def get_confidence_band(prob: float) -> str:
    """Map probability score to named confidence band."""
    if prob >= 0.80:
        return "HIGH"
    elif prob >= 0.50:
        return "MEDIUM"
    else:
        return "LOW"


class DecisionEngine:
    def __init__(self, ml_bundle: Optional[Dict] = None):
        """
        Initialize the decision engine.
        If ml_bundle is provided, ML predictions handle compression logic.
        """
        self.ml_bundle = ml_bundle
        
        # 0. Safety Guardrail: Verify model schema
        if self.ml_bundle is not None and ALL_FEATURE_NAMES:
            model_features = self.ml_bundle.get("feature_names", [])
            if list(model_features) != list(ALL_FEATURE_NAMES):
                # Critical mismatch, disable ML to prevent silent failures
                self.ml_bundle = None

        self.bypass_rules = [
            _rule_duplicate,
            _rule_semantic_duplicate,
            _rule_near_duplicate,
            _rule_hot_protection,
            _rule_raw_video,
            _rule_moderate_video,
        ]

    def evaluate(self, fv: FeatureVector) -> Decision:
        return self.evaluate_batch([fv])[0]

    def evaluate_batch(self, features: List[FeatureVector]) -> List[Decision]:
        """Evaluate all FeatureVectors efficiently."""
        decisions: List[Optional[Decision]] = [None] * len(features)
        ml_candidates = []
        ml_indices = []

        # 1. Hardware/Logic Bypasses
        for i, fv in enumerate(features):
            bypassed = False
            for rule_fn in self.bypass_rules:
                decision = rule_fn(fv)
                if decision is not None:
                    decisions[i] = decision
                    bypassed = True
                    break
            
            if not bypassed:
                # Prepare dict for ML Predictor
                fv_dict = fv.to_dict()
                fv_dict["compressibility_delta"] = 0.5 if fv.entropy_score < 0.5 else 0.9
                ml_candidates.append(fv_dict)
                ml_indices.append(i)

        # 2. ML Batch Prediction Layer
        if self.ml_bundle is not None and predict_strategy_batch is not None and ml_candidates:
            results = predict_strategy_batch(
                model=self.ml_bundle["model"],
                encoders=self.ml_bundle["encoders"],
                label_encoder=self.ml_bundle["label_encoder"],
                features_list=ml_candidates
            )
            
            # Map Strategy batch to Actions
            for (strategy, confidence), idx in zip(results, ml_indices):
                fv = features[idx]
                band = get_confidence_band(confidence)
                
                if strategy == "no_compression":
                    action = "skip"
                    priority = "LOW"
                    savings = 0
                    reason = f"ML model predicts 'no_compression' is optimal based on file profile (entropy {fv.entropy_score:.2f})."
                elif strategy == "max_compression" and fv.access_frequency == "COLD":
                    action = "archive-to-cold"
                    priority = "HIGH" if fv.size_bytes > 50 * 1024 * 1024 else "MEDIUM"
                    savings = int(fv.size_bytes * 0.40) # Estimated
                    reason = f"ML model recommends deep archival compression ('max_compression') for this cold file."
                else:
                    action = "compress"
                    priority = "MEDIUM"
                    savings = int(fv.size_bytes * 0.30) # Estimated
                    reason = f"ML model selected '{strategy}' to optimize space."

                decisions[idx] = Decision(
                    path=fv.path,
                    name=fv.name,
                    action=action,
                    confidence=confidence,
                    confidence_band=band,
                    is_ml_predicted=True,
                    decision_source="ML",
                    predicted_strategy=strategy,
                    decision_trace={
                        "source": "ML",
                        "prob": round(confidence, 4),
                        "band": band,
                        "top_features": {
                            "entropy": round(fv.entropy_score, 2),
                            "size_log": round(fv_dict["size_bytes"], 2)  # just log original size
                        },
                        "override": False
                    },
                    reasoning=reason,
                    priority=priority,
                    estimated_savings=savings,
                    rules_triggered=["ML_PREDICTION"]
                )

        # 3. Fallback Default Rule (If ML offline or corrupted)
        for i in ml_indices:
            if decisions[i] is None:
                fv = features[i]
                
                # Cold-start safe defaults 
                if getattr(fv, 'video_bitrate', 0) > 0:
                    action, reason = "skip", "Safe default (video) -> no_compression"
                elif fv.size_bytes < getattr(config, 'MIN_BENCHMARK_SIZE', 1024):
                    action, reason = "skip", "Safe default (small) -> no_compression"
                elif fv.access_frequency == "COLD":
                    action, reason = "skip", "Safe default (archive) -> no_compression"
                elif fv.entropy_score < 4.0:
                    action, reason = "compress", "Safe default (low entropy) -> max_compression"
                else:
                    action, reason = "compress", "Safe default -> balanced_compression"

                decisions[i] = Decision(
                    path=fv.path, name=fv.name, action=action,
                    confidence=0.50, confidence_band="LOW", is_ml_predicted=False,
                    decision_source="RULE",
                    decision_trace={"source": "RULE", "override": action == "skip"},
                    reasoning=f"ML offline. {reason}",
                    priority="LOW", estimated_savings=0,
                    rules_triggered=["RULE_SAFE_DEFAULT"]
                )

        return decisions


def summarize_decisions(decisions: List[Decision]) -> Dict:
    """Aggregate decision statistics for reporting."""
    total_savings = sum(d.estimated_savings for d in decisions)
    by_action = Counter(d.action for d in decisions)
    by_priority = Counter(d.priority for d in decisions)
    by_rule = Counter(rule for d in decisions for rule in d.rules_triggered)
    by_source = Counter(d.decision_source for d in decisions)
    
    # ML Stats
    ml_decisions = [d for d in decisions if d.is_ml_predicted]
    ml_count = len(ml_decisions)
    ml_strategies = Counter(d.predicted_strategy for d in ml_decisions)
    ml_bands = Counter(d.confidence_band for d in ml_decisions)

    actionable = [d for d in decisions if d.estimated_savings > 0]
    actionable.sort(key=lambda d: d.estimated_savings, reverse=True)

    return {
        "total_decisions": len(decisions),
        "total_estimated_savings": total_savings,
        "by_action": dict(by_action),
        "by_priority": dict(by_priority),
        "by_rule": dict(by_rule),
        "by_source": dict(by_source),
        "ml_stats": {
            "prediction_count": ml_count,
            "strategies": dict(ml_strategies),
            "confidence_bands": dict(ml_bands)
        },
        "actionable_count": len(actionable),
        "top_opportunities": actionable[:10],
    }
