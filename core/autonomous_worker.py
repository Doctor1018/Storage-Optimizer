import time
import json
import traceback
from core.executor import ActionExecutor
from storage.database import DatabaseManager

class AutonomousDaemon:
    """
    Autonomous Optimization Polling Daemon (Phase 8).
    Runs continuously in a separate thread/process to physically execute
    pending user accepted actions or high-confidence recommendations.
    """

    def __init__(self, db_path: str, poll_interval: int = 3):
        self.db_path = db_path
        self.poll_interval = poll_interval
        self.is_running = False

    def start(self):
        """Start the daemon thread loop."""
        self.is_running = True
        print(f"[Autopilot] Daemon initiated. Monitoring SQLite DB: '{self.db_path}'")
        
        # Connect to unified storage database
        db = DatabaseManager(self.db_path)
        
        # Ensure autopilot_enabled metadata row exists
        if db.get_metadata("autopilot_enabled") is None:
            db.set_metadata("autopilot_enabled", "false")

        while self.is_running:
            try:
                # Retrieve the active autopilot state
                autopilot_enabled = db.get_metadata("autopilot_enabled") == "true"
                
                if autopilot_enabled:
                    # Autonomous Mode: auto-execute all pending actions with confidence >= 0.8
                    decisions = db.get_pending_autopilot_decisions(min_confidence=0.8)
                    if decisions:
                        print(f"[Autopilot] Autopilot is ACTIVE. {len(decisions)} pending operations discovered.")
                        for d in decisions:
                            if not self.is_running:
                                break
                            self._process_decision(db, d, autopilot_mode=True)
                else:
                    # Passive/Cooperative Mode: Only process decisions explicitly accepted by user in dashboard
                    decisions = db.get_pending_accepted_decisions()
                    if decisions:
                        print(f"[Autopilot] Cooperative Mode active. {len(decisions)} user-accepted operations in queue.")
                        for d in decisions:
                            if not self.is_running:
                                break
                            self._process_decision(db, d, autopilot_mode=False)

            except Exception as e:
                print(f"[Autopilot] Exception in worker daemon loop: {str(e)}")
                traceback.print_exc()

            time.sleep(self.poll_interval)

    def stop(self):
        """Gracefully stop the daemon thread loop."""
        print("[Autopilot] Requesting background daemon shutdown...")
        self.is_running = False

    def _process_decision(self, db, decision: dict, autopilot_mode: bool):
        d_id = decision['id']
        filepath = decision['filename']
        action = decision['action']
        
        print(f"[Autopilot] Processing decision {d_id} ({action}) on file: {filepath}")
        
        # In autopilot, we auto-transition the feedback value to 'accepted'
        if autopilot_mode:
            db.update_decision_feedback(d_id, 'accepted')
            
        # Update SQLite status to running
        db.update_decision_execution_status(d_id, 'running')
        
        try:
            # Physical Execution Layer
            rollback_data = ActionExecutor.execute_decision(d_id, db)
            
            # Save rollback details and update status to success
            rollback_json = json.dumps(rollback_data)
            db.update_decision_execution_status(d_id, 'success', rollback_data=rollback_json)
            
            # Log success event in feedback telemetry
            savings_bytes = decision.get('estimated_savings', 0)
            db.log_feedback_event(
                path=filepath,
                event_type="AUTO_OPTIMIZE_SUCCESS",
                detail=f"Successfully executed '{action}' on target disk file. Saved {savings_bytes} bytes.",
                previous_action=action,
                previous_confidence=decision['confidence']
            )
            print(f"[Autopilot] Successful optimization on file: {filepath}")
            
        except Exception as err:
            err_msg = str(err)
            # Update status to failed
            db.update_decision_execution_status(d_id, 'failed', error_message=err_msg)
            
            # Log error telemetry
            db.log_feedback_event(
                path=filepath,
                event_type="AUTO_OPTIMIZE_FAILED",
                detail=f"Physical optimization failed: {err_msg}",
                previous_action=action,
                previous_confidence=decision['confidence']
            )
            print(f"[Autopilot] [CRITICAL] Physical optimization failed: {err_msg}")
