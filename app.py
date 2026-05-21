import os
import sys
# Programmatic environment variable injection to bypass TensorFlow import errors on Windows
os.environ["USE_TF"] = "0"

import streamlit as st
import json
from datetime import datetime
import numpy as np
import pandas as pd

# Add current folder to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from storage.database import DatabaseManager
from ml.classifier import retrain_model_from_db
from core.ai_worker import compute_semantic_duplicates

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIGURATION & THEME STYLING
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Smart Storage Optimizer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Glassmorphism Dark Theme Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

/* Apply font across Streamlit elements */
html, body, [class*="css"], .stMarkdown {
    font-family: 'Outfit', 'Inter', sans-serif;
}

/* Glassmorphism card */
.premium-card {
    background: rgba(22, 27, 34, 0.7);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(0, 242, 254, 0.18);
    border-radius: 12px;
    padding: 22px;
    margin-bottom: 20px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
    transition: all 0.3s ease-in-out;
}

.premium-card:hover {
    border-color: rgba(0, 242, 254, 0.4);
    box-shadow: 0 8px 32px 0 rgba(0, 242, 254, 0.12);
    transform: translateY(-2px);
}

/* Metric glow effects */
.metric-container {
    padding: 15px;
    border-radius: 10px;
    background: rgba(14, 17, 23, 0.5);
    border: 1px solid rgba(255, 255, 255, 0.05);
    text-align: center;
}

.metric-glowing-teal {
    font-size: 2.1rem;
    font-weight: 700;
    color: #00f2fe;
    text-shadow: 0 0 10px rgba(0, 242, 254, 0.35);
    margin: 5px 0;
}

.metric-glowing-purple {
    font-size: 2.1rem;
    font-weight: 700;
    color: #b224ef;
    text-shadow: 0 0 10px rgba(178, 36, 239, 0.35);
    margin: 5px 0;
}

.metric-glowing-gold {
    font-size: 2.1rem;
    font-weight: 700;
    color: #ffd700;
    text-shadow: 0 0 10px rgba(255, 215, 0, 0.35);
    margin: 5px 0;
}

.metric-glowing-green {
    font-size: 2.1rem;
    font-weight: 700;
    color: #00e676;
    text-shadow: 0 0 10px rgba(0, 230, 118, 0.35);
    margin: 5px 0;
}

.metric-label {
    font-size: 0.85rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    font-weight: 600;
}

/* Progress indicator styles */
.progress-container {
    width: 100%;
    background-color: #21262d;
    border-radius: 8px;
    margin: 6px 0 15px 0;
    overflow: hidden;
}

.progress-bar-teal {
    height: 8px;
    background: linear-gradient(90deg, #00f2fe 0%, #4facfe 100%);
    border-radius: 8px;
}

.progress-bar-purple {
    height: 8px;
    background: linear-gradient(90deg, #b224ef 0%, #7579ff 100%);
    border-radius: 8px;
}

.progress-bar-gold {
    height: 8px;
    background: linear-gradient(90deg, #ffd700 0%, #f77062 100%);
    border-radius: 8px;
}

/* Priority side borders */
.priority-border-high {
    border-left: 5px solid #ff5252 !important;
    background: rgba(255, 82, 82, 0.05) !important;
}

.priority-border-medium {
    border-left: 5px solid #00f2fe !important;
    background: rgba(0, 242, 254, 0.04) !important;
}

.priority-border-low {
    border-left: 5px solid #8b949e !important;
    background: rgba(139, 148, 158, 0.04) !important;
}

/* Typography styles */
.gradient-text {
    background: linear-gradient(90deg, #00f2fe 0%, #b224ef 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# UTILITY HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def format_bytes(n: int) -> str:
    """Format bytes into human-readable format."""
    if n < 1024:
        return f"{n} B"
    elif n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    elif n < 1024 * 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    else:
        return f"{n / (1024 * 1024 * 1024):.2f} GB"

def load_db_connection() -> DatabaseManager:
    """Safely connect to the SQLite database."""
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "storage_profiles.db")
    db = DatabaseManager(db_path)
    db.connect()
    db.init_db()  # ensures tables exist
    return db

# Initialize connection
try:
    db = load_db_connection()
except Exception as e:
    st.error(f"Failed to connect to storage database: {e}")
    st.stop()

# Initialize background autopilot daemon thread asynchronously
import threading
from core.autonomous_worker import AutonomousDaemon

if "daemon_started" not in st.session_state:
    try:
        # Create a background worker that polls the DB every 2 seconds
        daemon = AutonomousDaemon(db.db_path, poll_interval=2)
        t = threading.Thread(target=daemon.start, daemon=True)
        t.start()
        st.session_state["daemon_started"] = True
        print("[App] Background Autopilot Daemon Thread Started.")
    except Exception as daemon_err:
        print(f"[App] Failed to start background daemon: {daemon_err}")

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR CONTROL PANEL
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/nolan/128/database.png", width=70)
    st.markdown('<h2 class="gradient-text">Storage Control Center</h2>', unsafe_allow_html=True)
    st.markdown("Passive learning-ready external drive deduplication & compression engine.")
    
    st.markdown("---")
    
    # Fast metrics
    total_files_row = db.conn.execute("SELECT COUNT(*) as cnt FROM files").fetchone()
    total_files = total_files_row['cnt'] if total_files_row else 0
    st.metric("Scanned Files Index", f"{total_files:,}")
    
    # Active drive details
    st.markdown("### Drive Metadata")
    st.info(f"**Database Path:**\n`{os.path.basename(db.db_path)}`")
    
    st.markdown("---")
    st.markdown("Developed by the Advanced Agentic Coding team.")

# ─────────────────────────────────────────────────────────────────────────────
# APPLICATION LAYOUT
# ─────────────────────────────────────────────────────────────────────────────

# Header
col_header_1, col_header_2 = st.columns([8, 2])
with col_header_1:
    st.markdown('<h1>Unified Storage <span class="gradient-text">Optimizer Dashboard</span></h1>', unsafe_allow_html=True)
    st.markdown("#### Real-time decision logs, Content-Defined Chunking, and AI Semantic deduplication analyzer.")
with col_header_2:
    st.write("")
    if st.button("🔄 Refresh View", use_container_width=True):
        st.rerun()

# Tabs
tab_overview, tab_genealogy, tab_semantic, tab_decisions, tab_autopilot, tab_retraining = st.tabs([
    "📊 Storage Overview", 
    "🌳 File Genealogy (CDC)", 
    "🧠 Semantic Duplicates (AI)", 
    "📋 Interactive Decision Log", 
    "🤖 Autopilot Command Center",
    "⚙️ Retraining & Drift"
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: STORAGE OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────

with tab_overview:
    if total_files == 0:
        st.warning("No scanned file profiles found in database. Run a CLI scan first to populate your drive features!")
        st.code("python main.py <target_directory>")
    else:
        stats = db.get_summary_stats()
        
        # Calculate accepted space savings from decisions
        accepted_savings_row = db.conn.execute(
            "SELECT SUM(estimated_savings) as savings FROM decisions WHERE user_feedback = 'accepted'"
        ).fetchone()
        accepted_savings = accepted_savings_row['savings'] or 0
        
        # Display custom premium widgets
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        
        with col_m1:
            st.markdown(f"""
            <div class="premium-card metric-container">
                <div class="metric-label">Logical Size</div>
                <div class="metric-glowing-teal">{format_bytes(stats['total_size'])}</div>
                <div style="font-size:0.8rem; color:#8b949e;">{stats['total_files']:,} scanned files</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col_m2:
            st.markdown(f"""
            <div class="premium-card metric-container">
                <div class="metric-label">Duplicate Waste</div>
                <div class="metric-glowing-gold">{format_bytes(stats['duplicate_wasted_bytes'])}</div>
                <div style="font-size:0.8rem; color:#ffd700;">{stats['duplicate_groups']:,} exact hash groups</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col_m3:
            st.markdown(f"""
            <div class="premium-card metric-container">
                <div class="metric-label">Space Saved</div>
                <div class="metric-glowing-green">{format_bytes(accepted_savings)}</div>
                <div style="font-size:0.8rem; color:#00e676;">from accepted feedback</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col_m4:
            # Physical size is Logical - Duplicate Waste - Accepted Savings
            physical_size = max(0, stats['total_size'] - stats['duplicate_wasted_bytes'] - accepted_savings)
            st.markdown(f"""
            <div class="premium-card metric-container">
                <div class="metric-label">Optimized Size</div>
                <div class="metric-glowing-purple">{format_bytes(physical_size)}</div>
                <div style="font-size:0.8rem; color:#b224ef;">estimated physical footprint</div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")
        st.markdown("### Drive Analytics")
        
        col_g1, col_g2 = st.columns(2)
        
        with col_g1:
            st.markdown('<div class="premium-card">', unsafe_allow_html=True)
            st.markdown("#### File Category Distribution")
            
            categories = stats.get('by_category', [])
            if categories:
                max_cat_size = max(cat['total_size'] for cat in categories) if categories else 1
                for cat in categories:
                    cat_name = cat['file_category']
                    cat_size = cat['total_size']
                    cat_count = cat['count']
                    pct = (cat_size / max_cat_size) * 100
                    
                    st.markdown(f"""
                    <div style="display:flex; justify-content:space-between; font-size:0.9rem; margin-bottom:2px;">
                        <span>📁 <b>{cat_name}</b> ({cat_count} files)</span>
                        <span>{format_bytes(cat_size)}</span>
                    </div>
                    <div class="progress-container">
                        <div class="progress-bar-teal" style="width: {pct}%;"></div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.write("No category profiles loaded.")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_g2:
            st.markdown('<div class="premium-card">', unsafe_allow_html=True)
            st.markdown("#### Access Tier Distribution")
            
            tiers = stats.get('by_access_tier', [])
            if tiers:
                max_tier_size = max(tier['total_size'] for tier in tiers) if tiers else 1
                for tier in tiers:
                    tier_name = tier['access_tier']
                    tier_size = tier['total_size']
                    tier_count = tier['count']
                    pct = (tier_size / max_tier_size) * 100
                    
                    color_class = "progress-bar-purple" if tier_name == "COLD" else ("progress-bar-teal" if tier_name == "WARM" else "progress-bar-gold")
                    emoji = "❄️" if tier_name == "COLD" else ("🌤️" if tier_name == "WARM" else "🔥")
                    
                    st.markdown(f"""
                    <div style="display:flex; justify-content:space-between; font-size:0.9rem; margin-bottom:2px;">
                        <span>{emoji} <b>{tier_name} Tier</b> ({tier_count} files)</span>
                        <span>{format_bytes(tier_size)}</span>
                    </div>
                    <div class="progress-container">
                        <div class="{color_class}" style="width: {pct}%;"></div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.write("No access tier profiles loaded.")
            st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: FILE GENEALOGY (CDC)
# ─────────────────────────────────────────────────────────────────────────────

with tab_genealogy:
    st.markdown("### Content-Defined Chunking genealogy Tree")
    st.markdown("Lineage associations representing raw similarities between files based on duplicate block-sharing metrics.")
    
    genealogy_rows = db.get_genealogy_lineage()
    
    if not genealogy_rows:
        st.info("No parent-child near-duplicate lineages logged in SQLite database yet. Perform a deep folder scan to extract CDC genealogy.")
    else:
        st.write(f"Found **{len(genealogy_rows)}** file lineages:")
        
        for g in genealogy_rows:
            similarity = 100.0 * (1.0 - g['delta_percentage'])
            st.markdown(f"""
            <div class="premium-card" style="margin-bottom: 12px; padding: 15px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div style="font-weight:600; font-size:1.05rem; color:#00f2fe;">Lineage Link ({similarity:.1f}% Shared Content)</div>
                    <div style="font-size:0.85rem; color:#8b949e; background:rgba(0,242,254,0.1); padding:4px 8px; border-radius:4px;">CDC Near-Duplicate</div>
                </div>
                <div style="margin-top:10px; display:grid; grid-template-columns: 1fr 50px 1fr; gap:10px; align-items:center;">
                    <div>
                        <div style="font-size:0.8rem; color:#8b949e; text-transform:uppercase;">Parent Anchor</div>
                        <div style="font-weight:500; font-size:0.95rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">{os.path.basename(g['parent_path'])}</div>
                        <div style="font-size:0.85rem; color:#8b949e;">{format_bytes(g['parent_size'])}</div>
                    </div>
                    <div style="text-align:center; font-size:1.5rem; color:#b224ef;">➔</div>
                    <div>
                        <div style="font-size:0.8rem; color:#8b949e; text-transform:uppercase;">Child Revision</div>
                        <div style="font-weight:500; font-size:0.95rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">{os.path.basename(g['child_path'])}</div>
                        <div style="font-size:0.85rem; color:#8b949e;">{format_bytes(g['child_size'])}</div>
                    </div>
                </div>
                <div class="progress-container" style="margin: 10px 0 0 0;">
                    <div class="progress-bar-purple" style="width: {similarity}%;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: SEMANTIC DUPLICATES (AI)
# ─────────────────────────────────────────────────────────────────────────────

with tab_semantic:
    st.markdown("### Conceptual AI Duplicate Analyzer")
    st.markdown("This tab executes a vector self-join on embedded sentence-transformer features within the FAISS index to find conceptually similar text documents.")
    
    threshold = st.slider("Similarity Threshold Distance (Lower distance is closer match)", min_value=0.05, max_value=2.0, value=0.5, step=0.05)
    
    faiss_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "semantic_index.faiss")
    
    # Run the self-join L2 search
    semantic_dups = []
    if os.path.exists(faiss_path):
        with st.spinner("Executing FAISS vector index L2 self-join..."):
            try:
                semantic_dups = compute_semantic_duplicates(faiss_path, threshold)
            except Exception as e:
                st.error(f"Error reading FAISS index: {e}")
    
    if not os.path.exists(faiss_path) or len(semantic_dups) == 0:
        st.info("No AI conceptual duplicate vectors match the current threshold or FAISS index is empty.")
    else:
        st.write(f"Detected **{len(semantic_dups)}** conceptual duplicates pairs:")
        
        for file_id_1, file_id_2, dist in semantic_dups:
            # Query db for file names and paths
            row_1 = db.conn.execute("SELECT id, filename, size, file_category FROM files WHERE id = ?", (file_id_1,)).fetchone()
            row_2 = db.conn.execute("SELECT id, filename, size, file_category FROM files WHERE id = ?", (file_id_2,)).fetchone()
            
            if not row_1 or not row_2:
                continue
                
            col_d1, col_d2 = st.columns(2)
            
            with col_d1:
                st.markdown(f"""
                <div class="premium-card" style="padding:15px; margin-bottom:10px;">
                    <div style="font-size:0.75rem; color:#8b949e; text-transform:uppercase;">Document File A</div>
                    <div style="font-weight:600; font-size:0.95rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">{os.path.basename(row_1['filename'])}</div>
                    <div style="font-size:0.85rem; color:#8b949e; margin-top:5px;">Size: {format_bytes(row_1['size'])}</div>
                    <div style="font-size:0.8rem; color:#8b949e; margin-top:3px; word-break:break-all;">Path: {row_1['filename']}</div>
                </div>
                """, unsafe_allow_html=True)
                
            with col_d2:
                st.markdown(f"""
                <div class="premium-card" style="padding:15px; margin-bottom:10px;">
                    <div style="font-size:0.75rem; color:#8b949e; text-transform:uppercase;">Document File B</div>
                    <div style="font-weight:600; font-size:0.95rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">{os.path.basename(row_2['filename'])}</div>
                    <div style="font-size:0.85rem; color:#8b949e; margin-top:5px;">Size: {format_bytes(row_2['size'])}</div>
                    <div style="font-size:0.8rem; color:#8b949e; margin-top:3px; word-break:break-all;">Path: {row_2['filename']}</div>
                </div>
                """, unsafe_allow_html=True)
                
            # Compare button and delete actions
            col_actions_1, col_actions_2, col_actions_3 = st.columns([4, 4, 2])
            with col_actions_1:
                st.markdown(f"**Conceptual L2 Distance:** `{dist:.4f}`")
            with col_actions_2:
                # Add action to keep File A and delete File B
                if st.button(f"🗑️ Delete Copy B ({os.path.basename(row_2['filename'])})", key=f"del_b_{file_id_1}_{file_id_2}"):
                    db.conn.execute("DELETE FROM files WHERE id = ?", (row_2['id'],))
                    db.conn.commit()
                    db.log_feedback_event(
                        path=row_2['filename'],
                        event_type="FILE_DELETED",
                        detail=f"Semantic duplicate deleted in favor of {row_1['filename']} (L2: {dist:.4f})"
                    )
                    st.toast(f"Deleted semantic duplicate copy: {os.path.basename(row_2['filename'])}")
                    st.rerun()
            with col_actions_3:
                # Keep both
                if st.button("✅ Resolve: Keep Both", key=f"keep_{file_id_1}_{file_id_2}"):
                    st.toast("Marked pair as verified and resolved.")

            st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4: INTERACTIVE DECISION LOG
# ─────────────────────────────────────────────────────────────────────────────

with tab_decisions:
    st.markdown("### Interactive Decision Log Feed")
    st.markdown("Evaluate optimizations recommended by the hybrid Machine Learning model & bypass rules. Accept or reject decisions to shape storage footprints.")
    
    # Sub-tabs for pending, accepted, and rejected decisions
    sub_pending, sub_accepted, sub_rejected = st.tabs([
        "⏳ Pending Actionable Recommendations", 
        "✅ Accepted Decisions", 
        "❌ Rejected Recommendations"
    ])
    
    decisions = db.get_interactive_decisions()
    
    # Filter helper
    pending_decisions = [d for d in decisions if d['user_feedback'] == 'pending']
    accepted_decisions = [d for d in decisions if d['user_feedback'] == 'accepted']
    rejected_decisions = [d for d in decisions if d['user_feedback'] == 'rejected']
    
    # ── Sub-tab 1: Pending Actionable ──
    with sub_pending:
        if not pending_decisions:
            st.success("No pending recommendations found. Run a new CLI scan or refresh to reload!")
        else:
            st.write(f"Showing **{len(pending_decisions)}** actionable optimization decisions:")
            
            for d in pending_decisions:
                priority = d['priority'] or 'LOW'
                p_border = "priority-border-high" if priority == 'HIGH' else ("priority-border-medium" if priority == 'MEDIUM' else "priority-border-low")
                
                st.markdown(f"""
                <div class="premium-card {p_border}">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-weight:700; font-size:1.15rem; color:#e6edf3;">{os.path.basename(d['filename'])}</span>
                        <span style="font-size:0.8rem; background:rgba(0,242,254,0.1); padding:4px 8px; border-radius:4px; font-weight:600; color:#00f2fe;">{priority} Priority</span>
                    </div>
                    <div style="font-size:0.85rem; color:#8b949e; margin-top:3px; word-break:break-all;"><b>Path:</b> {d['filename']}</div>
                    
                    <div style="margin-top:12px; display:grid; grid-template-columns: repeat(3, 1fr); gap:15px; border-top:1px solid rgba(255,255,255,0.05); padding-top:10px;">
                        <div>
                            <div style="font-size:0.8rem; color:#8b949e; text-transform:uppercase;">Proposed Action</div>
                            <div style="font-weight:600; font-size:1.1rem; color:#b224ef;">{d['action']}</div>
                        </div>
                        <div>
                            <div style="font-size:0.8rem; color:#8b949e; text-transform:uppercase;">ML Confidence</div>
                            <div style="font-weight:600; font-size:1.1rem; color:#ffd700;">{d['confidence'] * 100:.1f}%</div>
                        </div>
                        <div>
                            <div style="font-size:0.8rem; color:#8b949e; text-transform:uppercase;">Est. Space Savings</div>
                            <div style="font-weight:600; font-size:1.1rem; color:#00e676;">{format_bytes(d['estimated_savings'])}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                col_btn_1, col_btn_2, _ = st.columns([2, 2, 8])
                
                with col_btn_1:
                    if st.button("👍 Accept Option", key=f"acc_{d['id']}", use_container_width=True):
                        # Update feedback to 'accepted'
                        db.update_decision_feedback(d['id'], 'accepted')
                        # Log acceptance event
                        db.log_feedback_event(
                            path=d['filename'],
                            event_type="USER_ACCEPT",
                            detail=f"User accepted recommendation: {d['action']} (confidence: {d['confidence']:.0%})",
                            previous_action=d['action'],
                            previous_confidence=d['confidence']
                        )
                        st.toast(f"Accepted recommendation for: {os.path.basename(d['filename'])}")
                        st.rerun()
                        
                with col_btn_2:
                    if st.button("👎 Reject Action", key=f"rej_{d['id']}", use_container_width=True):
                        # Update feedback to 'rejected'
                        db.update_decision_feedback(d['id'], 'rejected')
                        # Log rejection event
                        db.log_feedback_event(
                            path=d['filename'],
                            event_type="USER_REJECT",
                            detail=f"User rejected recommendation: {d['action']} (confidence: {d['confidence']:.0%})",
                            previous_action=d['action'],
                            previous_confidence=d['confidence']
                        )
                        st.toast(f"Rejected recommendation for: {os.path.basename(d['filename'])}")
                        st.rerun()
                        
                st.markdown("<br>", unsafe_allow_html=True)

    # ── Sub-tab 2: Accepted ──
    with sub_accepted:
        if not accepted_decisions:
            st.info("No decisions accepted yet. Click 'Accept Option' on pending optimizations to see them here!")
        else:
            st.write(f"Showing **{len(accepted_decisions)}** accepted decisions:")
            for d in accepted_decisions:
                st.markdown(f"""
                <div class="premium-card priority-border-low" style="background:rgba(0, 230, 118, 0.05) !important; border-color: rgba(0, 230, 118, 0.3) !important;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-weight:600; font-size:1.05rem;">{os.path.basename(d['filename'])}</span>
                        <span style="color:#00e676; font-weight:600; font-size:0.85rem;">✓ Accepted Recommendation</span>
                    </div>
                    <div style="font-size:0.8rem; color:#8b949e; margin-top:2px;">{d['filename']}</div>
                    <div style="margin-top:8px; font-size:0.9rem;">
                        Optimized using <b>{d['action']}</b>, saving approximately <b>{format_bytes(d['estimated_savings'])}</b>.
                    </div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("Undo Acceptance", key=f"undo_acc_{d['id']}"):
                    db.update_decision_feedback(d['id'], 'pending')
                    st.toast("Reverted decision back to pending.")
                    st.rerun()

    # ── Sub-tab 3: Rejected ──
    with sub_rejected:
        if not rejected_decisions:
            st.info("No decisions rejected yet.")
        else:
            st.write(f"Showing **{len(rejected_decisions)}** rejected recommendations:")
            for d in rejected_decisions:
                st.markdown(f"""
                <div class="premium-card priority-border-low" style="background:rgba(255, 82, 82, 0.05) !important; border-color: rgba(255, 82, 82, 0.3) !important;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-weight:600; font-size:1.05rem;">{os.path.basename(d['filename'])}</span>
                        <span style="color:#ff5252; font-weight:600; font-size:0.85rem;">⛔ Rejected Recommendation</span>
                    </div>
                    <div style="font-size:0.8rem; color:#8b949e; margin-top:2px;">{d['filename']}</div>
                    <div style="margin-top:8px; font-size:0.9rem;">
                        Ignored optimization suggestion <b>{d['action']}</b>.
                    </div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("Restore to Pending", key=f"undo_rej_{d['id']}"):
                    db.update_decision_feedback(d['id'], 'pending')
                    st.toast("Restored decision back to pending.")
                    st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5: RETRAINING & DRIFT TELEMETRY
# ─────────────────────────────────────────────────────────────────────────────

with tab_retraining:
    st.markdown("### Model Retraining Pipeline & Telemetry")
    st.markdown("Monitors system drift telemetry and triggers calibrated Random Forest classifier retraining directly using newly collected drive benchmarks.")
    
    col_t1, col_t2 = st.columns(2)
    
    with col_t1:
        st.markdown('<div class="premium-card" style="height:100%;">', unsafe_allow_html=True)
        st.markdown("#### Retrain Random Forest Model")
        st.markdown("If you benchmarked new external drives using the CLI, re-fit the Random Forest model to calibrately select optimization strategies on this specific media class.")
        
        # Benchmarks count
        benchmarks_cnt_row = db.conn.execute("SELECT COUNT(*) as cnt FROM compression_benchmarks").fetchone()
        benchmarks_cnt = benchmarks_cnt_row['cnt'] if benchmarks_cnt_row else 0
        
        st.write(f"Available DB benchmarks rows: **{benchmarks_cnt}**")
        st.write("Retraining triggers when the benchmark set grows by 500+ records, but you can override and retrain manually now.")
        
        if st.button("🚀 Trigger Model Retraining", use_container_width=True):
            if benchmarks_cnt == 0:
                st.warning("No benchmarks loaded in SQLite yet. Cannot retrain. Execute manual benchmarks using: python main.py <target_directory> --benchmark")
            else:
                with st.spinner("Triggering Classifier retrain pipeline (prepare dataset, train Calibrated RandomForestClassifier, evaluate F1 splits)..."):
                    try:
                        # Close connection during retrain to avoid busy database lock
                        db.close()
                        model_path, results = retrain_model_from_db(os.path.join(os.path.dirname(os.path.abspath(__file__)), "storage_profiles.db"))
                        db.connect() # reconnect
                        
                        st.success(f"Model successfully saved to: {os.path.basename(model_path)}")
                        st.balloons()
                        
                        # Show stats
                        st.write(f"**Re-fit Accuracy:** `{results['accuracy']:.2%}`")
                        
                        st.write("**Feature Importance Matrix:**")
                        imp_df = pd.DataFrame(
                            list(results['feature_importance'].items()), 
                            columns=["Feature", "Importance"]
                        ).sort_values(by="Importance", ascending=False)
                        st.bar_chart(imp_df.set_index("Feature"))
                        
                        st.write("**Strategy Per-Class F1 Scores:**")
                        st.json(results['per_class_f1'])
                    except Exception as e:
                        db.connect() # safety reconnect
                        st.error(f"Failed model retraining: {e}")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col_t2:
        st.markdown('<div class="premium-card" style="height:100%;">', unsafe_allow_html=True)
        st.markdown("#### Drift & Passive Feedback Events")
        st.markdown("Historical state changes captured between successive scans (passive learning inputs).")
        
        events = db.get_feedback_events()
        
        if not events:
            st.info("No drift events or feedback logs stored yet. Scanning the drive multiple times after resolving duplicates creates drift telemetry.")
        else:
            st.write(f"Logged **{len(events)}** drift and feedback events:")
            for e in events[:10]: # show last 10
                emoji_event = "❄️" if "COLD" in e['event_type'] else ("🗑️" if "DELETE" in e['event_type'] else "⚡")
                
                st.markdown(f"""
                <div style="background:rgba(255,255,255,0.03); border-radius:6px; padding:10px; margin-bottom:8px; border:1px solid rgba(255,255,255,0.05);">
                    <div style="display:flex; justify-content:space-between; font-size:0.8rem; color:#8b949e;">
                        <span>{emoji_event} <b>{e['event_type']}</b></span>
                        <span>{e['detected_at']}</span>
                    </div>
                    <div style="font-size:0.85rem; margin-top:4px;">{e['detail']}</div>
                </div>
                """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    # Past run history metrics
    st.markdown("---")
    st.markdown("#### Classifier Telemetry History")
    run_hist = db.get_run_history()
    
    if run_hist:
        df_hist = pd.DataFrame(run_hist)
        df_hist['scan_timestamp'] = pd.to_datetime(df_hist['scan_timestamp'])
        
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("**ML Decision Confidence Trend Over Scans**")
            st.line_chart(df_hist.set_index("scan_timestamp")["avg_confidence"])
        with col_c2:
            st.markdown("**Rule Bypass vs ML Prediction Ratio**")
            st.line_chart(df_hist.set_index("scan_timestamp")[["rules_applied", "ml_used"]])
    else:
        st.info("Telemetry histories will populate as multiple CLI scans are conducted.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5: AUTOPILOT COMMAND CENTER
# ─────────────────────────────────────────────────────────────────────────────
with tab_autopilot:
    st.markdown("### 🤖 Autonomous Autopilot & Rollback Command Center")
    st.markdown("Monitor or toggle the closed-loop optimization worker. Revert physical file operations instantly with absolute transactional integrity.")

    # 1. Autopilot control switch
    autopilot_enabled = db.get_metadata("autopilot_enabled") == "true"
    
    st.markdown('<div class="premium-card">', unsafe_allow_html=True)
    col_ap_switch, col_ap_status = st.columns([7, 3])
    with col_ap_switch:
        st.markdown("#### Autopilot Mode Switch")
        st.markdown("When enabled, the system automatically runs background optimizations on all recommendations exceeding **80% confidence** (no manual approval required).")
        
        new_status = st.toggle(
            "Toggle Autopilot Mode", 
            value=autopilot_enabled, 
            key="autopilot_toggle_widget",
            help="Click to enable or disable fully autonomous closed-loop optimization daemon."
        )
        if new_status != autopilot_enabled:
            db.set_metadata("autopilot_enabled", "true" if new_status else "false")
            st.toast("Autopilot Mode Updated!", icon="🤖")
            st.rerun()
            
    with col_ap_status:
        if new_status:
            st.markdown("""
            <div style="background:rgba(0, 242, 254, 0.1); border:1px solid #00f2fe; padding:15px; border-radius:8px; text-align:center; height:100%;">
                <span style="font-size:2rem; color:#00f2fe;">🤖</span>
                <h4 style="margin:5px 0; color:#00f2fe;">AUTOPILOT: ON</h4>
                <p style="font-size:0.8rem; opacity:0.8; margin:0;">System is continuously optimizing drive space autonomously</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:rgba(255, 255, 255, 0.05); border:1px solid rgba(255,255,255,0.1); padding:15px; border-radius:8px; text-align:center; height:100%;">
                <span style="font-size:2rem; opacity:0.5;">🤝</span>
                <h4 style="margin:5px 0; opacity:0.8;">COOPERATIVE MODE</h4>
                <p style="font-size:0.8rem; opacity:0.6; margin:0;">Waiting for explicit user 'Accept' actions in Decision Log</p>
            </div>
            """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # 2. Performance and Execution Queue
    st.markdown("---")
    st.markdown("#### Active Execution Queue")
    
    # Query database for executing / running files
    queue_cursor = db.conn.execute("""
        SELECT id, filename, action, estimated_savings, confidence, execution_status
        FROM decisions
        WHERE execution_status IN ('running', 'pending') AND user_feedback = 'accepted'
        ORDER BY timestamp DESC
    """)
    queue_rows = queue_cursor.fetchall()
    
    if not queue_rows:
        st.info("No active operations in progress. Accept recommendations in the **Interactive Decision Log** or enable **Autopilot** to populate the queue.")
    else:
        st.write(f"Executing **{len(queue_rows)}** operations in queue:")
        for q in queue_rows:
            status_color = "#00f2fe" if q['execution_status'] == 'running' else "#a8b2c1"
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.02); border-radius:6px; padding:10px; margin-bottom:8px; border:1px solid rgba(255,255,255,0.05); display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <span style="background:rgba(255,255,255,0.08); padding:2px 6px; border-radius:4px; font-size:0.75rem; font-weight:600; text-transform:uppercase; margin-right:8px;">{q['action']}</span>
                    <span style="font-size:0.85rem; font-family:monospace;">{os.path.basename(q['filename'])}</span>
                </div>
                <div>
                    <span style="color:{status_color}; font-size:0.8rem; font-weight:600; text-transform:uppercase; margin-right:12px;">● {q['execution_status']}</span>
                    <span style="font-size:0.8rem; opacity:0.8;">Est. Savings: {format_bytes(q['estimated_savings'])}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # 3. Rollback Center Grid
    st.markdown("---")
    st.markdown("#### Physical Rollback & Recovery Grid")
    st.markdown("Every completed physical optimization is transaction-logged below. You can revert any decision at any time to restore the original file.")
    
    # Query database for successfully executed decisions
    completed_cursor = db.conn.execute("""
        SELECT id, filename, action, estimated_savings, confidence, execution_status, executed_at, error_message
        FROM decisions
        WHERE execution_status IN ('success', 'failed', 'rolled_back')
        ORDER BY executed_at DESC
    """)
    completed_rows = completed_cursor.fetchall()
    
    if not completed_rows:
        st.info("No completed optimizations recorded yet. Run the CLI optimizer or accept decisions to begin.")
    else:
        for r in completed_rows:
            r_id = r['id']
            filename = os.path.basename(r['filename'])
            action = r['action']
            savings = r['estimated_savings']
            status = r['execution_status']
            time_exec = r['executed_at'] or "Unknown"
            err_msg = r['error_message'] or ""
            
            card_border = "rgba(0, 242, 254, 0.2)" if status == 'success' else ("rgba(255, 75, 75, 0.2)" if status == 'failed' else "rgba(255,255,255,0.05)")
            card_background = "rgba(0, 242, 254, 0.02)" if status == 'success' else ("rgba(255, 75, 75, 0.02)" if status == 'failed' else "rgba(255,255,255,0.01)")
            status_text = "SUCCESS" if status == 'success' else ("FAILED" if status == 'failed' else "ROLLED BACK")
            status_color = "#00f2fe" if status == 'success' else ("#ff4b4b" if status == 'failed' else "#a8b2c1")
            
            st.markdown(f"""
            <div style="background:{card_background}; border-radius:8px; padding:12px; margin-bottom:10px; border:1px solid {card_border};">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <span style="font-weight:700; color:{status_color}; font-size:0.8rem; letter-spacing:0.05em; margin-right:10px;">{status_text}</span>
                        <span style="font-family:monospace; font-size:0.9rem; font-weight:600;">{filename}</span>
                    </div>
                    <span style="font-size:0.8rem; color:#8b949e;">{time_exec}</span>
                </div>
                <div style="margin-top:6px; display:flex; justify-content:space-between; align-items:center;">
                    <div style="font-size:0.8rem; opacity:0.8;">
                        Action: <b>{action}</b> | Saved: <b>{format_bytes(savings)}</b>
                        {f' | <span style="color:#ff4b4b;">Error: {err_msg}</span>' if err_msg else ''}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            col_actions_left, col_actions_right = st.columns([8, 2])
            with col_actions_left:
                st.caption(f"Full Path: `{r['filename']}`")
            with col_actions_right:
                if status == 'success':
                    if st.button("⏪ Rollback", key=f"rollback_btn_{r_id}", use_container_width=True):
                        with st.spinner(f"Reverting {filename} to original bytes..."):
                            try:
                                from core.rollback_engine import RollbackEngine
                                success = RollbackEngine.rollback_decision(r_id, db)
                                if success:
                                    st.toast(f"Successfully rolled back {filename}!", icon="⏪")
                                    st.success(f"Restored: {filename}")
                                    st.rerun()
                                else:
                                    st.error("Rollback process failed.")
                            except Exception as roll_err:
                                st.error(f"Rollback error: {roll_err}")
                elif status == 'rolled_back':
                    st.caption("Reverted")
                else:
                    if st.button("🔄 Reset", key=f"reset_btn_{r_id}", use_container_width=True):
                        db.reset_decision_to_pending(r_id)
                        st.toast("Reset to pending status.", icon="🔄")
                        st.rerun()
