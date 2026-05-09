"""
SQLite database manager for storing and querying file profiles.
"""

import sqlite3
import os
import json
from typing import List, Dict, Optional
from datetime import datetime

from storage.models import FileProfile, VideoMetadata, BenchmarkResult, TrainingRow
import config


class DatabaseManager:
    """Manages SQLite database for file profiles."""

    def __init__(self, db_path: Optional[str] = None):
        """Initialize with database path. Creates DB file if it doesn't exist."""
        if db_path is None:
            # Store DB in the project directory
            project_dir = os.path.dirname(os.path.abspath(__file__))
            project_dir = os.path.dirname(project_dir)  # go up from storage/
            db_path = os.path.join(project_dir, config.DB_FILENAME)
        
        self.db_path = db_path
        self.conn = None

    def connect(self):
        """Open a connection to the database."""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")

    def close(self):
        """Close the database connection."""
        if self.conn:
            self.conn.close()
            self.conn = None

    def __enter__(self):
        self.connect()
        self.init_db()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def init_db(self):
        """Create the file_profiles table if it doesn't exist."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS file_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                extension TEXT,
                mime_type TEXT,
                size INTEGER,
                created_time TEXT,
                modified_time TEXT,
                accessed_time TEXT,
                access_tier TEXT,
                entropy_score REAL,
                blake3_hash TEXT,
                file_category TEXT,
                is_video INTEGER DEFAULT 0,
                already_compressed INTEGER DEFAULT 0,
                -- Video metadata (NULL for non-videos)
                video_codec TEXT,
                video_resolution TEXT,
                video_width INTEGER,
                video_height INTEGER,
                video_bitrate INTEGER,
                video_duration REAL,
                video_is_raw INTEGER DEFAULT 0,
                -- Scan metadata
                scan_timestamp TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_blake3_hash ON file_profiles(blake3_hash)
        """)
        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_file_category ON file_profiles(file_category)
        """)
        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_access_tier ON file_profiles(access_tier)
        """)

        # ── Phase 5: Feedback Awareness & Phase 3 ML logging tables ──
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS decision_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL,
                name TEXT NOT NULL,
                action TEXT NOT NULL,
                confidence REAL,
                confidence_band TEXT,
                decision_source TEXT,
                is_ml_predicted INTEGER DEFAULT 0,
                predicted_strategy TEXT,
                decision_trace TEXT,
                model_version TEXT,
                priority TEXT,
                estimated_savings INTEGER DEFAULT 0,
                rules_triggered TEXT,
                scan_timestamp TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Add columns for existing databases retroactively
        for col, col_type in [
            ("confidence_band", "TEXT"),
            ("decision_source", "TEXT"),
            ("is_ml_predicted", "INTEGER DEFAULT 0"),
            ("predicted_strategy", "TEXT"),
            ("decision_trace", "TEXT"),
            ("model_version", "TEXT"),
        ]:
            try:
                self.conn.execute(f"ALTER TABLE decision_log ADD COLUMN {col} {col_type}")
            except sqlite3.OperationalError:
                pass

        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_decision_path ON decision_log(path)
        """)
        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_decision_scan ON decision_log(scan_timestamp)
        """)

        # ── ML Run History Telemetry ──
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS run_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                rules_applied INTEGER,
                ml_used INTEGER,
                low_conf_fallback INTEGER,
                avg_confidence REAL
            )
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL,
                event_type TEXT NOT NULL,
                detail TEXT,
                previous_action TEXT,
                previous_confidence REAL,
                detected_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_feedback_path ON feedback_events(path)
        """)

        # ── Phase 1 ML: Benchmark & Training tables ──
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS compression_benchmarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL,
                strategy TEXT NOT NULL,
                original_size INTEGER,
                compressed_size INTEGER,
                compression_ratio REAL,
                compression_time_ms REAL,
                decompression_time_ms REAL,
                space_saved_bytes INTEGER,
                benchmarked_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(path, strategy)
            )
        """)
        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_benchmark_path
            ON compression_benchmarks(path)
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS training_dataset (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_type TEXT,
                size_bytes INTEGER,
                entropy_score REAL,
                access_frequency TEXT,
                already_compressed INTEGER,
                video_bitrate INTEGER DEFAULT 0,
                video_codec TEXT DEFAULT '',
                compressibility_delta REAL DEFAULT 1.0,
                best_strategy TEXT,
                best_score REAL,
                data_source TEXT DEFAULT 'real',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_training_source
            ON training_dataset(data_source)
        """)
        self.conn.commit()

    def clear_profiles(self):
        """Clear all existing profiles (for fresh scans)."""
        self.conn.execute("DELETE FROM file_profiles")
        self.conn.commit()

    def insert_profile(self, profile: FileProfile):
        """Insert or replace a file profile."""
        video = profile.video_metadata
        self.conn.execute("""
            INSERT OR REPLACE INTO file_profiles (
                path, name, extension, mime_type, size,
                created_time, modified_time, accessed_time,
                access_tier, entropy_score, blake3_hash,
                file_category, is_video, already_compressed,
                video_codec, video_resolution, video_width, video_height,
                video_bitrate, video_duration, video_is_raw
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            profile.path,
            profile.name,
            profile.extension,
            profile.mime_type,
            profile.size,
            profile.created_time.isoformat() if profile.created_time else None,
            profile.modified_time.isoformat() if profile.modified_time else None,
            profile.accessed_time.isoformat() if profile.accessed_time else None,
            profile.access_tier,
            profile.entropy_score,
            profile.blake3_hash,
            profile.file_category,
            1 if profile.is_video else 0,
            1 if profile.already_compressed else 0,
            video.codec if video else None,
            video.resolution if video else None,
            video.width if video else None,
            video.height if video else None,
            video.bitrate if video else None,
            video.duration if video else None,
            1 if video and video.is_raw else 0,
        ))
        self.conn.commit()

    def insert_profiles_batch(self, profiles: List[FileProfile]):
        """Insert multiple profiles in a single transaction."""
        for profile in profiles:
            video = profile.video_metadata
            self.conn.execute("""
                INSERT OR REPLACE INTO file_profiles (
                    path, name, extension, mime_type, size,
                    created_time, modified_time, accessed_time,
                    access_tier, entropy_score, blake3_hash,
                    file_category, is_video, already_compressed,
                    video_codec, video_resolution, video_width, video_height,
                    video_bitrate, video_duration, video_is_raw
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                profile.path,
                profile.name,
                profile.extension,
                profile.mime_type,
                profile.size,
                profile.created_time.isoformat() if profile.created_time else None,
                profile.modified_time.isoformat() if profile.modified_time else None,
                profile.accessed_time.isoformat() if profile.accessed_time else None,
                profile.access_tier,
                profile.entropy_score,
                profile.blake3_hash,
                profile.file_category,
                1 if profile.is_video else 0,
                1 if profile.already_compressed else 0,
                video.codec if video else None,
                video.resolution if video else None,
                video.width if video else None,
                video.height if video else None,
                video.bitrate if video else None,
                video.duration if video else None,
                1 if video and video.is_raw else 0,
            ))
        self.conn.commit()

    # ── Phase 5: Decision Logging ──

    def log_decisions(self, decisions, scan_timestamp: str = None):
        """Log a batch of Decision objects to the decision_log table."""
        if scan_timestamp is None:
            scan_timestamp = datetime.now().isoformat()
        for d in decisions:
            rules_str = ",".join(d.rules_triggered) if d.rules_triggered else ""
            self.conn.execute("""
                INSERT INTO decision_log
                (path, name, action, confidence, confidence_band, decision_source, is_ml_predicted, predicted_strategy,
                 decision_trace, model_version, priority, estimated_savings, rules_triggered, scan_timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                d.path, d.name, d.action, d.confidence,
                d.confidence_band, d.decision_source, 1 if d.is_ml_predicted else 0, d.predicted_strategy,
                json.dumps(d.decision_trace) if d.decision_trace else None,
                config.MODEL_VERSION, d.priority, d.estimated_savings, rules_str,
                scan_timestamp,
            ))
        self.conn.commit()

    def log_run_history(self, summary: dict, scan_timestamp: str = None):
        """Persist system ML health counters per run."""
        if scan_timestamp is None:
            scan_timestamp = datetime.now().isoformat()
        
        by_source = summary.get("by_source", {})
        rules_applied = by_source.get("RULE", 0)
        ml_used = by_source.get("ML", 0)
        
        # Calculate fallbacks and avg_confidence from ml stats
        ml_stats = summary.get("ml_stats", {})
        bands = ml_stats.get("confidence_bands", {})
        low_conf_fallback = bands.get("LOW", 0)
        
        avg_confidence = ml_stats.get("avg_confidence", 0.0)

        self.conn.execute("""
            INSERT INTO run_history
            (scan_timestamp, rules_applied, ml_used, low_conf_fallback, avg_confidence)
            VALUES (?, ?, ?, ?, ?)
        """, (scan_timestamp, rules_applied, ml_used, low_conf_fallback, avg_confidence))
        self.conn.commit()

    def get_previous_decisions(self) -> Dict[str, Dict]:
        """
        Get the most recent decision for each file path.
        Returns {path: {action, confidence, priority, scan_timestamp}}.
        """
        cursor = self.conn.execute("""
            SELECT d.path, d.action, d.confidence, d.priority,
                   d.estimated_savings, d.rules_triggered, d.scan_timestamp
            FROM decision_log d
            INNER JOIN (
                SELECT path, MAX(scan_timestamp) as max_ts
                FROM decision_log
                GROUP BY path
            ) latest ON d.path = latest.path AND d.scan_timestamp = latest.max_ts
        """)
        result = {}
        for row in cursor.fetchall():
            result[row['path']] = {
                'action': row['action'],
                'confidence': row['confidence'],
                'priority': row['priority'],
                'estimated_savings': row['estimated_savings'],
                'rules_triggered': row['rules_triggered'],
                'scan_timestamp': row['scan_timestamp'],
            }
        return result

    def log_feedback_event(self, path: str, event_type: str, detail: str,
                           previous_action: str = "", previous_confidence: float = 0.0):
        """Log a single feedback event."""
        self.conn.execute("""
            INSERT INTO feedback_events
            (path, event_type, detail, previous_action, previous_confidence)
            VALUES (?, ?, ?, ?, ?)
        """, (path, event_type, detail, previous_action, previous_confidence))
        self.conn.commit()

    def log_feedback_events_batch(self, events: list):
        """Log multiple feedback events. Each event is a dict with keys:
           path, event_type, detail, previous_action, previous_confidence."""
        for e in events:
            self.conn.execute("""
                INSERT INTO feedback_events
                (path, event_type, detail, previous_action, previous_confidence)
                VALUES (?, ?, ?, ?, ?)
            """, (
                e['path'], e['event_type'], e['detail'],
                e.get('previous_action', ''), e.get('previous_confidence', 0.0),
            ))
        self.conn.commit()

    def get_feedback_summary(self) -> Dict:
        """Get aggregated feedback event counts."""
        cursor = self.conn.execute("""
            SELECT event_type, COUNT(*) as count
            FROM feedback_events
            GROUP BY event_type
        """)
        by_type = {row['event_type']: row['count'] for row in cursor.fetchall()}

        total_row = self.conn.execute(
            "SELECT COUNT(*) as total FROM feedback_events"
        ).fetchone()

        decision_count = self.conn.execute(
            "SELECT COUNT(DISTINCT scan_timestamp) as scans FROM decision_log"
        ).fetchone()

        return {
            'total_events': total_row['total'],
            'by_event_type': by_type,
            'total_scans': decision_count['scans'],
        }

    def get_decision_count(self) -> int:
        """Check if any previous decisions exist."""
        row = self.conn.execute("SELECT COUNT(*) as cnt FROM decision_log").fetchone()
        return row['cnt']

    def get_all_profiles(self) -> List[FileProfile]:
        """Retrieve all file profiles from the database."""
        cursor = self.conn.execute("SELECT * FROM file_profiles ORDER BY size DESC")
        return [self._row_to_profile(row) for row in cursor.fetchall()]

    def get_duplicates(self) -> Dict[str, List[FileProfile]]:
        """Find groups of files with identical BLAKE3 hashes."""
        cursor = self.conn.execute("""
            SELECT blake3_hash, COUNT(*) as cnt
            FROM file_profiles
            WHERE blake3_hash IS NOT NULL AND blake3_hash != ''
            GROUP BY blake3_hash
            HAVING cnt > 1
            ORDER BY cnt DESC
        """)
        
        duplicates = {}
        for row in cursor.fetchall():
            hash_val = row['blake3_hash']
            file_cursor = self.conn.execute(
                "SELECT * FROM file_profiles WHERE blake3_hash = ? ORDER BY size DESC",
                (hash_val,)
            )
            duplicates[hash_val] = [self._row_to_profile(r) for r in file_cursor.fetchall()]
        
        return duplicates

    def get_summary_stats(self) -> Dict:
        """Get aggregated statistics for the drive summary."""
        stats = {}

        # Total files and size
        row = self.conn.execute(
            "SELECT COUNT(*) as total_files, COALESCE(SUM(size), 0) as total_size FROM file_profiles"
        ).fetchone()
        stats['total_files'] = row['total_files']
        stats['total_size'] = row['total_size']

        # By category
        cursor = self.conn.execute("""
            SELECT file_category, COUNT(*) as count, COALESCE(SUM(size), 0) as total_size
            FROM file_profiles GROUP BY file_category ORDER BY total_size DESC
        """)
        stats['by_category'] = [dict(row) for row in cursor.fetchall()]

        # By access tier
        cursor = self.conn.execute("""
            SELECT access_tier, COUNT(*) as count, COALESCE(SUM(size), 0) as total_size
            FROM file_profiles GROUP BY access_tier
        """)
        stats['by_access_tier'] = [dict(row) for row in cursor.fetchall()]

        # Compressibility distribution
        cursor = self.conn.execute("""
            SELECT 
                CASE 
                    WHEN entropy_score < 0 THEN 'Unknown'
                    WHEN entropy_score < 0.5 THEN 'High'
                    WHEN entropy_score < 0.85 THEN 'Medium'
                    ELSE 'Low'
                END as compressibility,
                COUNT(*) as count,
                COALESCE(SUM(size), 0) as total_size
            FROM file_profiles
            GROUP BY compressibility
        """)
        stats['by_compressibility'] = [dict(row) for row in cursor.fetchall()]

        # Duplicate stats
        dup_row = self.conn.execute("""
            SELECT COUNT(*) as dup_groups, 
                   COALESCE(SUM(dup_count - 1), 0) as wasted_copies
            FROM (
                SELECT blake3_hash, COUNT(*) as dup_count
                FROM file_profiles
                WHERE blake3_hash IS NOT NULL AND blake3_hash != ''
                GROUP BY blake3_hash
                HAVING dup_count > 1
            )
        """).fetchone()
        stats['duplicate_groups'] = dup_row['dup_groups']
        stats['wasted_copies'] = dup_row['wasted_copies']

        # Wasted space from duplicates
        waste_row = self.conn.execute("""
            SELECT COALESCE(SUM(wasted_size), 0) as total_wasted
            FROM (
                SELECT blake3_hash, SUM(size) - MIN(size) as wasted_size
                FROM file_profiles
                WHERE blake3_hash IS NOT NULL AND blake3_hash != ''
                GROUP BY blake3_hash
                HAVING COUNT(*) > 1
            )
        """).fetchone()
        stats['duplicate_wasted_bytes'] = waste_row['total_wasted']

        # Video stats
        cursor = self.conn.execute("""
            SELECT COUNT(*) as count, COALESCE(SUM(size), 0) as total_size
            FROM file_profiles WHERE is_video = 1
        """)
        video_row = cursor.fetchone()
        stats['video_count'] = video_row['count']
        stats['video_total_size'] = video_row['total_size']

        return stats

    def _row_to_profile(self, row) -> FileProfile:
        """Convert a database row to a FileProfile object."""
        video_meta = None
        if row['is_video'] and row['video_codec']:
            video_meta = VideoMetadata(
                codec=row['video_codec'] or "",
                resolution=row['video_resolution'] or "",
                width=row['video_width'] or 0,
                height=row['video_height'] or 0,
                bitrate=row['video_bitrate'] or 0,
                duration=row['video_duration'] or 0.0,
                is_raw=bool(row['video_is_raw']),
            )

        return FileProfile(
            path=row['path'],
            name=row['name'],
            extension=row['extension'] or "",
            mime_type=row['mime_type'] or "",
            size=row['size'] or 0,
            created_time=datetime.fromisoformat(row['created_time']) if row['created_time'] else None,
            modified_time=datetime.fromisoformat(row['modified_time']) if row['modified_time'] else None,
            accessed_time=datetime.fromisoformat(row['accessed_time']) if row['accessed_time'] else None,
            access_tier=row['access_tier'] or "COLD",
            entropy_score=row['entropy_score'] if row['entropy_score'] is not None else -1.0,
            blake3_hash=row['blake3_hash'] or "",
            file_category=row['file_category'] or "Other",
            is_video=bool(row['is_video']),
            already_compressed=bool(row['already_compressed']),
            video_metadata=video_meta,
        )

    # ── Phase 1 ML: Benchmark Methods ──

    def insert_benchmark_results_batch(self, results: List[BenchmarkResult]):
        """Insert benchmark results (upsert on path+strategy)."""
        for r in results:
            self.conn.execute("""
                INSERT OR REPLACE INTO compression_benchmarks
                (path, strategy, original_size, compressed_size,
                 compression_ratio, compression_time_ms,
                 decompression_time_ms, space_saved_bytes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                r.path, r.strategy, r.original_size, r.compressed_size,
                r.compression_ratio, r.compression_time_ms,
                r.decompression_time_ms, r.space_saved_bytes,
            ))
        self.conn.commit()

    def get_all_benchmarks(self) -> List[BenchmarkResult]:
        """Retrieve all benchmark results."""
        cursor = self.conn.execute("""
            SELECT path, strategy, original_size, compressed_size,
                   compression_ratio, compression_time_ms,
                   decompression_time_ms, space_saved_bytes
            FROM compression_benchmarks
            ORDER BY path, strategy
        """)
        return [
            BenchmarkResult(
                path=row['path'],
                strategy=row['strategy'],
                original_size=row['original_size'] or 0,
                compressed_size=row['compressed_size'] or 0,
                compression_ratio=row['compression_ratio'] or 1.0,
                compression_time_ms=row['compression_time_ms'] or 0.0,
                decompression_time_ms=row['decompression_time_ms'] or 0.0,
                space_saved_bytes=row['space_saved_bytes'] or 0,
            )
            for row in cursor.fetchall()
        ]

    def get_benchmarks_for_file(self, path: str) -> List[BenchmarkResult]:
        """Get benchmark results for a specific file."""
        cursor = self.conn.execute("""
            SELECT path, strategy, original_size, compressed_size,
                   compression_ratio, compression_time_ms,
                   decompression_time_ms, space_saved_bytes
            FROM compression_benchmarks WHERE path = ?
        """, (path,))
        return [
            BenchmarkResult(
                path=row['path'],
                strategy=row['strategy'],
                original_size=row['original_size'] or 0,
                compressed_size=row['compressed_size'] or 0,
                compression_ratio=row['compression_ratio'] or 1.0,
                compression_time_ms=row['compression_time_ms'] or 0.0,
                decompression_time_ms=row['decompression_time_ms'] or 0.0,
                space_saved_bytes=row['space_saved_bytes'] or 0,
            )
            for row in cursor.fetchall()
        ]

    def get_benchmark_count(self) -> int:
        """Get total number of benchmark results."""
        row = self.conn.execute(
            "SELECT COUNT(*) as cnt FROM compression_benchmarks"
        ).fetchone()
        return row['cnt']

    def clear_benchmarks(self):
        """Clear all benchmark results."""
        self.conn.execute("DELETE FROM compression_benchmarks")
        self.conn.commit()

    # ── Phase 1 ML: Training Dataset Methods ──

    def insert_training_rows_batch(self, rows: List[TrainingRow]):
        """Insert training dataset rows."""
        for r in rows:
            self.conn.execute("""
                INSERT INTO training_dataset
                (file_type, size_bytes, entropy_score, access_frequency,
                 already_compressed, video_bitrate, video_codec,
                 compressibility_delta, best_strategy, best_score, data_source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                r.file_type, r.size_bytes, r.entropy_score,
                r.access_frequency, 1 if r.already_compressed else 0,
                r.video_bitrate, r.video_codec,
                r.compressibility_delta, r.best_strategy,
                r.best_score, r.data_source,
            ))
        self.conn.commit()

    def get_training_dataset(self) -> List[TrainingRow]:
        """Retrieve the complete training dataset."""
        cursor = self.conn.execute("""
            SELECT file_type, size_bytes, entropy_score, access_frequency,
                   already_compressed, video_bitrate, video_codec,
                   compressibility_delta, best_strategy, best_score, data_source
            FROM training_dataset
            ORDER BY id
        """)
        return [
            TrainingRow(
                file_type=row['file_type'] or 'Other',
                size_bytes=row['size_bytes'] or 0,
                entropy_score=row['entropy_score'] or 0.0,
                access_frequency=row['access_frequency'] or 'COLD',
                already_compressed=bool(row['already_compressed']),
                video_bitrate=row['video_bitrate'] or 0,
                video_codec=row['video_codec'] or '',
                compressibility_delta=row['compressibility_delta'] or 1.0,
                best_strategy=row['best_strategy'] or 'no_compression',
                best_score=row['best_score'] or 0.0,
                data_source=row['data_source'] or 'real',
            )
            for row in cursor.fetchall()
        ]

    def clear_training_dataset(self):
        """Clear the training dataset."""
        self.conn.execute("DELETE FROM training_dataset")
        self.conn.commit()

