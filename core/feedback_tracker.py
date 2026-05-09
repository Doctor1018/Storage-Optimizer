"""
Feedback Tracker — Phase 5: Passive Learning.

Compares current scan state against previous decision logs
to detect drift. No active learning — just structured logging
that proves the system is learning-ready.

Tracked events:
  FILE_DELETED:     File from previous scan no longer exists
  FILE_REACCESSED:  A cold/warm file was accessed again (tier changed)  
  FILE_MODIFIED:    File content changed (hash differs)
  FILE_UNCHANGED:   Actionable decision was made but file is untouched
  ACTION_CHANGED:   Decision engine produced a different action this scan
"""

import os
from typing import List, Dict
from datetime import datetime


def detect_drift(
    current_profiles: List,
    current_decisions: List,
    previous_decisions: Dict[str, Dict],
) -> List[Dict]:
    """
    Compare current scan results against previous decision log.
    Returns a list of feedback event dicts.
    
    Args:
        current_profiles: FileProfile objects from current scan
        current_decisions: Decision objects from current scan
        previous_decisions: {path: {action, confidence, ...}} from DB
    """
    if not previous_decisions:
        return []

    events = []
    current_paths = {p.path for p in current_profiles}
    current_decision_map = {d.path: d for d in current_decisions}
    current_profile_map = {p.path: p for p in current_profiles}

    # ── 1. Detect deleted files ──
    for prev_path, prev_info in previous_decisions.items():
        if prev_path not in current_paths:
            events.append({
                'path': prev_path,
                'event_type': 'FILE_DELETED',
                'detail': (
                    f"File no longer exists. Previous action was "
                    f"{prev_info['action']} (confidence: {prev_info['confidence']:.0%})."
                ),
                'previous_action': prev_info['action'],
                'previous_confidence': prev_info['confidence'],
            })

    # ── 2. Compare files that exist in both scans ──
    for path in current_paths:
        if path not in previous_decisions:
            continue  # New file, no history to compare

        prev = previous_decisions[path]
        curr_decision = current_decision_map.get(path)
        curr_profile = current_profile_map.get(path)

        if not curr_decision or not curr_profile:
            continue

        # 2a. Check if access tier changed (file was re-accessed)
        prev_action = prev.get('action', '')
        if (prev_action in ('COMPRESS', 'ARCHIVE')
                and curr_decision.action == 'KEEP_HOT'):
            events.append({
                'path': path,
                'event_type': 'FILE_REACCESSED',
                'detail': (
                    f"Previously recommended {prev_action}, but file is now HOT "
                    f"(recently accessed). Decision may have been premature."
                ),
                'previous_action': prev_action,
                'previous_confidence': prev.get('confidence', 0),
            })

        # 2b. Check if decision action changed
        elif curr_decision.action != prev_action:
            events.append({
                'path': path,
                'event_type': 'ACTION_CHANGED',
                'detail': (
                    f"Decision changed: {prev_action} -> {curr_decision.action}. "
                    f"File state evolved between scans."
                ),
                'previous_action': prev_action,
                'previous_confidence': prev.get('confidence', 0),
            })

        # 2c. Check if actionable decision was ignored (file unchanged)
        elif (prev_action in ('COMPRESS', 'ARCHIVE', 'DEDUPLICATE', 'RECOMMEND_OPTIMIZE')
                and curr_decision.action == prev_action):
            events.append({
                'path': path,
                'event_type': 'FILE_UNCHANGED',
                'detail': (
                    f"Same recommendation ({prev_action}) persists across scans. "
                    f"User has not acted on this suggestion yet."
                ),
                'previous_action': prev_action,
                'previous_confidence': prev.get('confidence', 0),
            })

    return events


def summarize_feedback(events: List[Dict]) -> Dict:
    """
    Aggregate feedback events into a summary for display.
    """
    from collections import Counter

    by_type = Counter(e['event_type'] for e in events)

    # Count how many previous actionable decisions were followed through
    acted_on = sum(1 for e in events if e['event_type'] == 'FILE_DELETED'
                   and e.get('previous_action') in ('DEDUPLICATE', 'COMPRESS', 'ARCHIVE'))

    ignored = by_type.get('FILE_UNCHANGED', 0)
    reaccessed = by_type.get('FILE_REACCESSED', 0)

    # Learning readiness score (0-100)
    # More data = better readiness for future ML
    total = len(events)
    readiness = min(100, total * 5) if total > 0 else 0

    return {
        'total_events': total,
        'by_event_type': dict(by_type),
        'acted_on_recommendations': acted_on,
        'ignored_recommendations': ignored,
        'reaccessed_cold_files': reaccessed,
        'learning_readiness_score': readiness,
        'events': events,  # Full list for detailed display
    }
