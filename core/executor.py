import os
import sys
import shutil
import zipfile
import gzip
import json
import subprocess
import datetime
import traceback
from typing import Dict, Any, Optional
from core.profiler import compute_hash

class ActionExecutor:
    """
    Physical Execution Layer (Phase 8).
    Executes storage optimization recommendations on disk with transaction-safety,
    double-entry BLAKE3 hash checks, and automatic recovery backouts.
    """

    @staticmethod
    def execute_decision(decision_id: int, db_manager) -> Dict[str, Any]:
        """
        Execute a specific decision from the database physically on disk.
        Returns a dictionary of rollback data on success, or raises an exception on failure.
        """
        # 1. Fetch decision details from the database
        cursor = db_manager.conn.execute("""
            SELECT id, filename, action, estimated_savings, confidence
            FROM decisions
            WHERE id = ?
        """, (decision_id,))
        row = cursor.fetchone()
        if not row:
            raise ValueError(f"Decision ID {decision_id} not found in database.")

        filepath = row['filename']
        action = row['action']

        # 2. Check if file physically exists
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Target file does not exist on disk: {filepath}")

        # 3. Double-entry validation: Calculate pre-execution BLAKE3 hash
        pre_hash = compute_hash(filepath)
        if not pre_hash:
            raise ValueError(f"Failed to calculate cryptographic hash for target file: {filepath}")

        print(f"[Executor] Starting '{action}' on: {filepath}")
        print(f"[Executor] Pre-execution BLAKE3: {pre_hash}")

        # Store backup copy/state internally before operations to perform auto-rollback on crash
        backup_path = filepath + ".execution_backup"
        shutil.copy2(filepath, backup_path)
        
        rollback_data = None
        try:
            if action == 'compress':
                rollback_data = ActionExecutor._execute_compress(filepath, pre_hash)
            elif action == 'archive-to-cold':
                rollback_data = ActionExecutor._execute_archive(filepath, pre_hash)
            elif action == 'transcode':
                rollback_data = ActionExecutor._execute_transcode(filepath, pre_hash)
            elif action in ('deduplicate-chunks', 'deduplicate-semantically'):
                # Retrieve the duplicate hash from DB or file profile
                cursor_profile = db_manager.conn.execute("""
                    SELECT blake3_hash FROM files WHERE filename = ?
                """, (filepath,))
                profile_row = cursor_profile.fetchone()
                target_hash = profile_row['blake3_hash'] if profile_row else pre_hash
                rollback_data = ActionExecutor._execute_deduplicate(filepath, target_hash, db_manager)
            elif action == 'skip':
                print(f"[Executor] Skipping file as recommended: {filepath}")
                rollback_data = {"method": "skip", "path": filepath}
            else:
                raise ValueError(f"Unsupported physical optimization action: {action}")

            # 4. Success post-checks: Clean up temporary execution backup
            if os.path.exists(backup_path):
                os.remove(backup_path)

            print(f"[Executor] Successful execution of '{action}' on: {filepath}")
            return rollback_data

        except Exception as e:
            # 5. Immediate physical rollback in case of runtime crash
            print(f"[Executor] [CRITICAL] Exception during '{action}': {str(e)}")
            print(f"[Executor] Performing immediate recovery backout on: {filepath}")
            try:
                if os.path.exists(backup_path):
                    if os.path.exists(filepath):
                        # If a stub or link was created, delete it to restore the backup safely
                        if os.path.isdir(filepath):
                            shutil.rmtree(filepath)
                        else:
                            os.remove(filepath)
                    shutil.move(backup_path, filepath)
                    print(f"[Executor] Restored original file successfully.")
            except Exception as rollback_err:
                print(f"[Executor] [FATAL] Rollback failed: {str(rollback_err)}")
            
            # Re-raise the exception to be captured by the caller daemon
            raise e

    @staticmethod
    def _execute_compress(filepath: str, pre_hash: str) -> Dict[str, Any]:
        """
        Compress file transparently. Uses NTFS native compact tool,
        and falls back to gzip/stub compression on FAT32/exFAT.
        """
        original_size = os.path.getsize(filepath)
        
        # Try Windows NTFS system compaction
        print(f"[Executor] Attempting NTFS transparent compaction for: {filepath}")
        res = subprocess.run(["compact", "/c", filepath], capture_output=True, text=True)
        
        # Verify success of compaction
        if res.returncode == 0 and "0 files" not in res.stdout and "not compressed" not in res.stdout:
            print(f"[Executor] NTFS compaction succeeded.")
            # Double check hash is still valid (NTFS compaction is transparent, so hash must be identical)
            post_hash = compute_hash(filepath)
            if post_hash != pre_hash:
                raise ValueError("NTFS compaction corrupted the file contents (hash mismatch)!")
            return {
                "method": "ntfs_compact",
                "path": filepath,
                "pre_hash": pre_hash,
                "original_size": original_size
            }
        
        # Fallback to custom gzip stashing pointer for non-NTFS drives
        print(f"[Executor] NTFS compaction unsupported. Falling back to gzip stashing stub.")
        
        parent_dir = os.path.dirname(filepath)
        gz_dir = os.path.join(parent_dir, ".compressed_files")
        os.makedirs(gz_dir, exist_ok=True)
        # Hide the compressed folder on Windows
        subprocess.run(["attrib", "+h", gz_dir], capture_output=True)
        
        gz_filename = f"{os.path.basename(filepath)}_{pre_hash[:16]}.gz"
        gz_path = os.path.join(gz_dir, gz_filename)
        
        # Compress the file contents
        with open(filepath, 'rb') as f_in:
            with gzip.open(gz_path, 'wb', compresslevel=6) as f_out:
                shutil.copyfileobj(f_in, f_out)
        
        # Validate compressed file size
        if os.path.getsize(gz_path) == 0:
            if os.path.exists(gz_path):
                os.remove(gz_path)
            raise ValueError("Compressed gzip file was empty.")
            
        # Replace the original file with a JSON stub
        pointer_data = {
            "status": "COMPRESSED_STUB",
            "original_name": os.path.basename(filepath),
            "original_size": original_size,
            "blake3_hash": pre_hash,
            "compressed_path": os.path.join(".compressed_files", gz_filename),
            "compressed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Remove original file to replace it with the stub
        os.remove(filepath)
        with open(filepath, 'w', encoding='utf-8') as sf:
            json.dump(pointer_data, sf, indent=4)
            
        return {
            "method": "gzip_stub",
            "path": filepath,
            "compressed_path": gz_path,
            "pre_hash": pre_hash,
            "original_size": original_size
        }

    @staticmethod
    def _execute_archive(filepath: str, pre_hash: str) -> Dict[str, Any]:
        """
        Compress file into zip format in a hidden archive directory
        and place a lightweight pointer stub in the original file path.
        """
        original_size = os.path.getsize(filepath)
        parent_dir = os.path.dirname(filepath)
        archive_dir = os.path.join(parent_dir, ".cold_archive")
        os.makedirs(archive_dir, exist_ok=True)
        subprocess.run(["attrib", "+h", archive_dir], capture_output=True)
        
        zip_filename = f"{os.path.basename(filepath)}_{pre_hash[:16]}.zip"
        zip_path = os.path.join(archive_dir, zip_filename)
        
        # Create the zip container
        with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(filepath, os.path.basename(filepath))
            
        # Verify ZIP integrity
        with zipfile.ZipFile(zip_path, 'r') as zipf:
            if zipf.testzip() is not None:
                if os.path.exists(zip_path):
                    os.remove(zip_path)
                raise ValueError("ZIP archive corrupted during verification.")
                
        # Re-verify original file hash matches pre-hash before replacing
        current_hash = compute_hash(filepath)
        if current_hash != pre_hash:
            if os.path.exists(zip_path):
                os.remove(zip_path)
            raise ValueError("File contents changed during compression process!")

        # Create pointer stub
        pointer_data = {
            "status": "COLD_ARCHIVE",
            "original_name": os.path.basename(filepath),
            "original_size": original_size,
            "blake3_hash": pre_hash,
            "archive_path": os.path.join(".cold_archive", zip_filename),
            "archived_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Replace original file with JSON pointer
        os.remove(filepath)
        with open(filepath, 'w', encoding='utf-8') as pf:
            json.dump(pointer_data, pf, indent=4)
            
        return {
            "method": "archive_to_cold",
            "path": filepath,
            "zip_path": zip_path,
            "pre_hash": pre_hash,
            "original_size": original_size
        }

    @staticmethod
    def _execute_transcode(filepath: str, pre_hash: str) -> Dict[str, Any]:
        """
        Transcode high-bitrate video to HEVC/H.265 via ffmpeg.
        Backs up original in a hidden folder, swapping in transcoded version if smaller.
        """
        if not shutil.which("ffmpeg"):
            raise FileNotFoundError("ffmpeg command-line utility is not installed or not in PATH.")
            
        original_size = os.path.getsize(filepath)
        temp_out = filepath + ".transcoded.mp4"
        
        # FFmpeg HEVC command
        print(f"[Executor] Transcoding video to HEVC: {filepath}")
        cmd = [
            "ffmpeg", "-y", "-i", filepath,
            "-c:v", "libx265", "-crf", "28", "-preset", "fast",
            "-c:a", "aac", "-b:a", "128k",
            temp_out
        ]
        
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            if os.path.exists(temp_out):
                os.remove(temp_out)
            raise ValueError(f"ffmpeg transcode failed with error: {res.stderr}")
            
        # Verify sizes
        temp_size = os.path.getsize(temp_out)
        print(f"[Executor] Transcode size: {temp_size} bytes (Original: {original_size} bytes)")
        
        if temp_size >= original_size:
            # Transcoding failed to save space
            if os.path.exists(temp_out):
                os.remove(temp_out)
            raise ValueError("Transcoding did not yield space savings. Aborted to save performance.")
            
        # Stash original raw video in zip inside hidden folder for rollback
        parent_dir = os.path.dirname(filepath)
        archive_dir = os.path.join(parent_dir, ".cold_archive")
        os.makedirs(archive_dir, exist_ok=True)
        subprocess.run(["attrib", "+h", archive_dir], capture_output=True)
        
        stash_filename = f"{os.path.basename(filepath)}_original_{pre_hash[:16]}.zip"
        stash_path = os.path.join(archive_dir, stash_filename)
        
        with zipfile.ZipFile(stash_path, 'w', compression=zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(filepath, os.path.basename(filepath))
            
        # Swap files
        os.remove(filepath)
        shutil.move(temp_out, filepath)
        
        # Retrieve post-hash
        post_hash = compute_hash(filepath)
        
        return {
            "method": "transcode",
            "path": filepath,
            "stash_path": stash_path,
            "pre_hash": pre_hash,
            "post_hash": post_hash,
            "original_size": original_size
        }

    @staticmethod
    def _execute_deduplicate(filepath: str, target_hash: str, db_manager) -> Dict[str, Any]:
        """
        Query database for duplicate file records sharing the same hash,
        verify identity on disk, and hardlink target file to the anchor copy.
        """
        # Find another file with the same BLAKE3 hash that is physically present
        cursor = db_manager.conn.execute("""
            SELECT filename FROM files 
            WHERE blake3_hash = ? AND filename != ?
        """, (target_hash, filepath))
        
        anchor_row = cursor.fetchone()
        if not anchor_row:
            raise FileNotFoundError(f"No valid identical anchor copy found in database for hash {target_hash}.")
            
        anchor_path = anchor_row['filename']
        if not os.path.exists(anchor_path):
            raise FileNotFoundError(f"Anchor copy exists in database but missing on disk: {anchor_path}")
            
        # Physical sanity checks: Ensure both files actually share the same hash right now
        target_current_hash = compute_hash(filepath)
        anchor_current_hash = compute_hash(anchor_path)
        
        if target_current_hash != target_hash or anchor_current_hash != target_hash:
            raise ValueError("Cryptographic verification failed: Files changed on disk and no longer match duplicate signatures.")
            
        # Delete target duplicate copy
        original_size = os.path.getsize(filepath)
        os.remove(filepath)
        
        # Link anchor to target path
        try:
            os.link(anchor_path, filepath)
            print(f"[Executor] Created physical hardlink from: {anchor_path} -> {filepath}")
        except Exception as link_err:
            # If cross-volume/cross-filesystem, fallback to symlink (which can fail on Windows without admin,
            # so we try and if it fails, restore backup)
            try:
                os.symlink(anchor_path, filepath)
                print(f"[Executor] Created symlink from: {anchor_path} -> {filepath}")
            except Exception as sym_err:
                raise IOError(f"Failed to create link between duplicate files: {str(link_err)} / {str(sym_err)}")
                
        return {
            "method": "hardlink",
            "path": filepath,
            "anchor_path": anchor_path,
            "pre_hash": target_hash,
            "original_size": original_size
        }
