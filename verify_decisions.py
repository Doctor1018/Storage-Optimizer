"""Verify Phase 3 decision engine results."""
from core.scanner import scan_directory
from core.profiler import enrich_profile
from core.feature_engineer import build_duplicate_map, extract_all_features, summarize_signals
from core.decision_engine import DecisionEngine, summarize_decisions

print("Scanning and profiling...")
profiles = [enrich_profile(p) for p in scan_directory("Experiment_File _System")]

print("Extracting features...")
dup_map = build_duplicate_map(profiles)
features = extract_all_features(profiles, dup_map)

print("Running decision engine...")
engine = DecisionEngine()
decisions = engine.evaluate_batch(features)
summary = summarize_decisions(decisions)

print(f"\n{'='*70}")
print("PHASE 3 DECISION ENGINE VERIFICATION")
print(f"{'='*70}")
print(f"Total decisions:          {summary['total_decisions']}")
print(f"Actionable files:         {summary['actionable_count']}")
print(f"Total estimated savings:  {summary['total_estimated_savings']:,} bytes")

print(f"\nAction Distribution:")
for action, count in sorted(summary['by_action'].items()):
    print(f"  {action:25s}: {count}")

print(f"\nPriority Distribution:")
for pri, count in sorted(summary['by_priority'].items()):
    print(f"  {pri:10s}: {count}")

print(f"\nRules Triggered:")
for rule, count in sorted(summary['by_rule'].items()):
    print(f"  {rule:30s}: {count}")

print(f"\n{'='*70}")
print(f"{'File':35s} | {'Action':22s} | {'Priority':8s} | {'Conf':5s} | Reasoning")
print(f"{'-'*35}-+-{'-'*22}-+-{'-'*8}-+-{'-'*5}-+-{'-'*40}")
for d in sorted(decisions, key=lambda x: -x.estimated_savings)[:20]:
    print(f"{d.name:35s} | {d.action:22s} | {d.priority:8s} | {d.confidence:.0%}  | {d.reasoning[:50]}")

print(f"\n[OK] Phase 3 verification complete.")
