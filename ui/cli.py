"""
Rich CLI output — displays a beautiful drive summary after scanning.
Uses ASCII-safe characters for Windows cp1252 compatibility.
"""

import sys
import os
import io
from typing import List, Dict
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

from storage.models import FileProfile, FeatureVector, Decision, Insight

# Force UTF-8 output on Windows to support Rich formatting
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

console = Console(force_terminal=True)


def _format_size(size_bytes: int) -> str:
    """Format byte count as human-readable size."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"


def _format_duration(seconds: float) -> str:
    """Format seconds as human-readable duration."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}m {secs}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}h {mins}m"


def _tier_color(tier: str) -> str:
    """Get color for access tier."""
    return {"HOT": "red", "WARM": "yellow", "COLD": "cyan"}.get(tier, "white")


def _compressibility_color(level: str) -> str:
    """Get color for compressibility level."""
    return {"High": "green", "Medium": "yellow", "Low": "red", "Unknown": "dim"}.get(level, "white")


def _signal_color(signal: str) -> str:
    """Get color for feature vector signals."""
    colors = {
        "HIGH": "green", "MEDIUM": "yellow", "LOW": "red", "NONE": "dim",
        "HOT": "red", "WARM": "yellow", "COLD": "cyan",
        "TINY": "dim", "SMALL": "white", "LARGE": "yellow", "HUGE": "red bold",
    }
    return colors.get(signal, "white")


def _category_icon(category: str) -> str:
    """Get ASCII-safe icon for file category."""
    icons = {
        "Video": "[VID]", "Image": "[IMG]", "Audio": "[AUD]",
        "Archive": "[ARC]", "Document": "[DOC]", "Code": "[COD]", "Other": "[---]",
    }
    return icons.get(category, "[---]")


def display_header(target_path: str, scan_time: float):
    """Display the scan header."""
    console.print()
    console.print(Panel.fit(
        "[bold cyan]AI-Driven Smart Storage Optimization Engine[/]\n"
        "[dim]Phase 1: Data Ingestion & Observation[/]\n\n"
        f"[bold]Target:[/] {target_path}\n"
        f"[bold]Scan Time:[/] {scan_time:.1f}s",
        title="[*] Storage Intelligence",
        border_style="cyan",
    ))


def display_drive_summary(stats: Dict):
    """Display total files, total size, and category breakdown."""
    console.print()
    console.print("[bold cyan]--- DRIVE SUMMARY ---[/]")
    console.print(f"  Total Files:  [bold]{stats['total_files']:,}[/]")
    console.print(f"  Total Size:   [bold]{_format_size(stats['total_size'])}[/]")

    if stats.get('by_category'):
        console.print()
        table = Table(
            title="File Type Distribution",
            box=box.ROUNDED,
            show_lines=False,
            title_style="bold",
        )
        table.add_column("Category", style="bold")
        table.add_column("Count", justify="right")
        table.add_column("Size", justify="right", style="cyan")
        table.add_column("% of Total", justify="right")

        for cat in stats['by_category']:
            pct = (cat['total_size'] / stats['total_size'] * 100) if stats['total_size'] > 0 else 0
            icon = _category_icon(cat['file_category'])
            table.add_row(
                f"{icon} {cat['file_category']}",
                str(cat['count']),
                _format_size(cat['total_size']),
                f"{pct:.1f}%",
            )
        console.print(table)


def display_access_tiers(stats: Dict):
    """Display HOT / WARM / COLD distribution."""
    if not stats.get('by_access_tier'):
        return

    console.print()
    console.print("[bold cyan]--- ACCESS TIER DISTRIBUTION ---[/]")

    table = Table(box=box.SIMPLE_HEAVY, show_lines=False)
    table.add_column("Tier", style="bold")
    table.add_column("Files", justify="right")
    table.add_column("Size", justify="right")

    for tier in stats['by_access_tier']:
        tier_name = tier['access_tier']
        color = _tier_color(tier_name)
        label = {"HOT": "[!] HOT", "WARM": "[~] WARM", "COLD": "[*] COLD"}.get(tier_name, tier_name)
        table.add_row(
            f"[{color}]{label}[/]",
            str(tier['count']),
            _format_size(tier['total_size']),
        )
    console.print(table)


def display_compressibility(stats: Dict):
    """Display compressibility distribution based on entropy."""
    if not stats.get('by_compressibility'):
        return

    console.print()
    console.print("[bold cyan]--- COMPRESSIBILITY MAP ---[/]")

    table = Table(box=box.SIMPLE_HEAVY, show_lines=False)
    table.add_column("Level", style="bold")
    table.add_column("Files", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("Meaning", style="dim")

    meanings = {
        "High": "Many patterns - great compression gains",
        "Medium": "Some patterns - moderate gains",
        "Low": "Random/compressed - skip compression",
        "Unknown": "Could not analyze",
    }

    for comp in stats['by_compressibility']:
        level = comp['compressibility']
        color = _compressibility_color(level)
        table.add_row(
            f"[{color}]{level}[/]",
            str(comp['count']),
            _format_size(comp['total_size']),
            meanings.get(level, ""),
        )
    console.print(table)


def display_duplicates(duplicates: Dict[str, List[FileProfile]]):
    """Display duplicate file groups."""
    console.print()
    console.print("[bold cyan]--- DUPLICATE CANDIDATES ---[/]")

    if not duplicates:
        console.print("  [green][ok] No exact duplicates found![/]")
        return

    total_wasted = 0
    for hash_val, profiles in duplicates.items():
        sizes = [p.size for p in profiles]
        wasted = sum(sizes) - min(sizes)
        total_wasted += wasted

        console.print(f"\n  [bold yellow]Duplicate Group[/] ({len(profiles)} copies, wasted: {_format_size(wasted)})")
        for p in profiles:
            console.print(f"    [dim]*[/] {p.path}  [{p.size_human}]")

    console.print(f"\n  [bold red]Total wasted by duplicates: {_format_size(total_wasted)}[/]")


def display_video_inventory(profiles: List[FileProfile]):
    """Display video-specific inventory and statistics."""
    videos = [p for p in profiles if p.is_video]

    console.print()
    console.print("[bold cyan]--- VIDEO INVENTORY ---[/]")

    if not videos:
        console.print("  [dim]No video files found.[/]")
        return

    total_video_size = sum(v.size for v in videos)
    console.print(f"  Videos Found: [bold]{len(videos)}[/]")
    console.print(f"  Total Size:   [bold]{_format_size(total_video_size)}[/]")

    # Codec distribution
    codec_counts = {}
    for v in videos:
        if v.video_metadata:
            codec = v.video_metadata.codec
        else:
            codec = "unknown"
        codec_counts[codec] = codec_counts.get(codec, 0) + 1

    if codec_counts:
        console.print()
        table = Table(title="Codec Distribution", box=box.ROUNDED, show_lines=False)
        table.add_column("Codec", style="bold")
        table.add_column("Count", justify="right")
        for codec, count in sorted(codec_counts.items(), key=lambda x: -x[1]):
            table.add_row(codec, str(count))
        console.print(table)

    # Resolution distribution
    res_counts = {}
    for v in videos:
        if v.video_metadata and v.video_metadata.resolution != "unknown":
            res = v.video_metadata.resolution
        else:
            res = "unknown"
        res_counts[res] = res_counts.get(res, 0) + 1

    if res_counts:
        console.print()
        table = Table(title="Resolution Distribution", box=box.ROUNDED, show_lines=False)
        table.add_column("Resolution", style="bold")
        table.add_column("Count", justify="right")
        for res, count in sorted(res_counts.items(), key=lambda x: -x[1]):
            table.add_row(res, str(count))
        console.print(table)

    # Access tier for videos
    tier_counts = {"HOT": 0, "WARM": 0, "COLD": 0}
    for v in videos:
        tier_counts[v.access_tier] = tier_counts.get(v.access_tier, 0) + 1

    console.print()
    console.print("  Video Activity:")
    for tier, count in tier_counts.items():
        if count > 0:
            color = _tier_color(tier)
            console.print(f"    [{color}]{tier}[/]: {count} videos")


def display_storage_insight(stats: Dict, profiles: List[FileProfile]):
    """Display estimated recoverable space summary."""
    console.print()

    # Calculate potential savings
    dup_savings = stats.get('duplicate_wasted_bytes', 0)

    # Estimate compression savings for highly compressible files
    compressible_size = 0
    for p in profiles:
        if p.entropy_score >= 0 and p.entropy_score < 0.5 and not p.already_compressed:
            # Estimate ~50% compression for high-compressibility files
            compressible_size += int(p.size * 0.5)

    total_potential = dup_savings + compressible_size

    panel_text = (
        f"[bold]Duplicate Removal Savings:[/]  {_format_size(dup_savings)}\n"
        f"[bold]Compression Potential:[/]       {_format_size(compressible_size)}\n"
        f"[bold]-----------------------------[/]\n"
        f"[bold green]Total Recoverable (est.):[/]    {_format_size(total_potential)}"
    )

    if stats['total_size'] > 0:
        pct = total_potential / stats['total_size'] * 100
        panel_text += f"\n[dim]That's approximately {pct:.1f}% of your total storage[/]"

    console.print(Panel(
        panel_text,
        title="[+] Storage Insight",
        border_style="green",
        padding=(1, 2),
    ))


def display_feature_vectors(features: List[FeatureVector], signal_summary: Dict):
    """Display Phase 2 feature vector extraction results."""
    console.print()
    console.print("[bold cyan]--- FEATURE VECTORS (Phase 2) ---[/]")

    # Signal distribution summary
    console.print()
    console.print("  [bold]Signal Distribution:[/]")
    console.print(f"    Compressible files:     [green]{signal_summary.get('compressible_files', 0)}[/]")
    console.print(f"    Duplicate files:        [yellow]{signal_summary.get('duplicates', 0)}[/]")
    console.print(f"    Videos w/ redundancy:   [yellow]{signal_summary.get('videos_with_redundancy', 0)}[/]")

    # Size category distribution
    size_dist = signal_summary.get('by_size_category', {})
    if size_dist:
        console.print()
        table = Table(
            title="Size Category Distribution",
            box=box.ROUNDED,
            show_lines=False,
            title_style="bold",
        )
        table.add_column("Size Category", style="bold")
        table.add_column("Count", justify="right")
        for cat in ["TINY", "SMALL", "MEDIUM", "LARGE", "HUGE"]:
            count = size_dist.get(cat, 0)
            if count > 0:
                color = _signal_color(cat)
                table.add_row(f"[{color}]{cat}[/]", str(count))
        console.print(table)

    # Per-file feature table (top 20 by size)
    console.print()
    sorted_features = sorted(features, key=lambda f: f.size_bytes, reverse=True)
    show_count = min(20, len(sorted_features))

    table = Table(
        title=f"Feature Vectors (Top {show_count} by Size)",
        box=box.ROUNDED,
        show_lines=False,
        title_style="bold",
    )
    table.add_column("File", style="bold", max_width=30, no_wrap=True)
    table.add_column("Type", justify="center")
    table.add_column("Size", justify="center")
    table.add_column("Compress", justify="center")
    table.add_column("Access", justify="center")
    table.add_column("Dup?", justify="center")
    table.add_column("Vid Redund", justify="center")

    for fv in sorted_features[:show_count]:
        dup_str = f"[yellow]{fv.duplicate_count}x[/]" if fv.is_duplicate else "[dim]--[/]"
        vid_str = f"[{_signal_color(fv.video_redundancy)}]{fv.video_redundancy}[/]" if fv.video_redundancy != "NONE" else "[dim]--[/]"

        table.add_row(
            fv.name,
            fv.file_type,
            f"[{_signal_color(fv.size_category)}]{fv.size_category}[/]",
            f"[{_signal_color(fv.compressibility)}]{fv.compressibility}[/]",
            f"[{_signal_color(fv.access_frequency)}]{fv.access_frequency}[/]",
            dup_str,
            vid_str,
        )

    console.print(table)


def _action_color(action: str) -> str:
    """Get color for decision action."""
    return {
        "COMPRESS": "green", "ARCHIVE": "blue", "DEDUPLICATE": "yellow",
        "KEEP_HOT": "dim", "RECOMMEND_OPTIMIZE": "magenta",
    }.get(action, "white")


def _priority_color(priority: str) -> str:
    """Get color for priority level."""
    return {"HIGH": "red bold", "MEDIUM": "yellow", "LOW": "dim"}.get(priority, "white")


def display_decisions(decisions: List[Decision], decision_summary: Dict):
    """Display Phase 3 decision engine results."""
    console.print()
    console.print("[bold cyan]--- DECISION ENGINE (Phase 3) ---[/]")

    # Action distribution
    console.print()
    by_action = decision_summary.get('by_action', {})
    table = Table(
        title="Action Distribution",
        box=box.ROUNDED,
        show_lines=False,
        title_style="bold",
    )
    table.add_column("Action", style="bold")
    table.add_column("Files", justify="right")
    table.add_column("Meaning", style="dim")

    action_meanings = {
        "DEDUPLICATE": "Remove redundant copies",
        "COMPRESS": "Apply compression to save space",
        "ARCHIVE": "Move to cold archive storage",
        "RECOMMEND_OPTIMIZE": "Suggest video re-encoding",
        "KEEP_HOT": "No action needed",
    }
    for action in ["DEDUPLICATE", "COMPRESS", "ARCHIVE", "RECOMMEND_OPTIMIZE", "KEEP_HOT"]:
        count = by_action.get(action, 0)
        if count > 0:
            color = _action_color(action)
            table.add_row(
                f"[{color}]{action}[/]",
                str(count),
                action_meanings.get(action, ""),
            )
    console.print(table)

    # Total savings panel
    total_savings = decision_summary.get('total_estimated_savings', 0)
    actionable = decision_summary.get('actionable_count', 0)
    console.print()
    console.print(Panel(
        f"[bold]Actionable Files:[/]         {actionable}\n"
        f"[bold green]Total Estimated Savings:[/]  {_format_size(total_savings)}",
        title="[+] Decision Summary",
        border_style="magenta",
        padding=(1, 2),
    ))

    # Top opportunities
    top_opps = decision_summary.get('top_opportunities', [])
    if top_opps:
        console.print()
        table = Table(
            title="Top Savings Opportunities",
            box=box.ROUNDED,
            show_lines=False,
            title_style="bold",
        )
        table.add_column("File", style="bold", max_width=35, no_wrap=True)
        table.add_column("Action", justify="center")
        table.add_column("Priority", justify="center")
        table.add_column("Savings", justify="right", style="green")
        table.add_column("Confidence", justify="center")
        table.add_column("Reasoning", max_width=45, no_wrap=True)

        for d in top_opps:
            a_color = _action_color(d.action)
            p_color = _priority_color(d.priority)
            conf_str = f"{d.confidence:.0%}"
            table.add_row(
                d.name,
                f"[{a_color}]{d.action}[/]",
                f"[{p_color}]{d.priority}[/]",
                d.savings_human,
                conf_str,
                d.reasoning[:45] + "..." if len(d.reasoning) > 45 else d.reasoning,
            )
        console.print(table)


def display_insights(insights: List[Insight]):
    """Display Phase 4 explainable insight cards."""
    console.print()
    console.print("[bold cyan]--- AI INSIGHTS (Phase 4) ---[/]")

    # Only show actionable insights as cards
    actionable = [i for i in insights if i.estimated_savings > 0]
    actionable.sort(key=lambda x: x.estimated_savings, reverse=True)

    if not actionable:
        console.print("  [green][ok] All files are in optimal state. No actions needed.[/]")
    else:
        # Group by priority
        for priority in ["HIGH", "MEDIUM", "LOW"]:
            group = [i for i in actionable if i.priority == priority]
            if not group:
                continue

            p_color = _priority_color(priority)
            console.print(f"\n  [{p_color}]-- {priority} PRIORITY --[/]")

            for insight in group[:5]:  # Top 5 per priority
                savings_str = _format_size(insight.estimated_savings)
                border = {"HIGH": "red", "MEDIUM": "yellow", "LOW": "dim"}.get(priority, "white")

                # Evidence as bullet string
                evidence_lines = "\n".join(f"    * {e}" for e in insight.evidence[:4])

                card_text = (
                    f"[bold]{insight.icon} {insight.headline}[/]\n\n"
                    f"{insight.detail}\n\n"
                    f"[dim]Evidence:[/]\n{evidence_lines}\n\n"
                    f"[bold green]Recommendation:[/] {insight.recommendation}\n"
                    f"[dim]Confidence: {insight.confidence:.0%} | Savings: {savings_str} | Rule: {', '.join(insight.rules_triggered)}[/]"
                )

                console.print(Panel(
                    card_text,
                    title=f"{insight.name}",
                    border_style=border,
                    padding=(1, 2),
                    width=min(100, console.width - 4),
                ))

    # Summary line
    total_actionable = len(actionable)
    skipped = len(insights) - total_actionable
    console.print(f"\n  [dim]{total_actionable} actionable insights shown, {skipped} files in optimal state (skipped)[/]")


def display_feedback(feedback_summary: Dict):
    """Display Phase 5 feedback awareness results."""
    console.print()
    console.print("[bold cyan]--- FEEDBACK AWARENESS (Phase 5) ---[/]")

    total = feedback_summary.get('total_events', 0)
    by_type = feedback_summary.get('by_event_type', {})
    readiness = feedback_summary.get('learning_readiness_score', 0)
    acted = feedback_summary.get('acted_on_recommendations', 0)
    ignored = feedback_summary.get('ignored_recommendations', 0)
    reaccessed = feedback_summary.get('reaccessed_cold_files', 0)

    if total == 0:
        console.print("  [dim]First scan -- no previous decisions to compare against.[/]")
        console.print("  [dim]Run a second scan to enable drift detection.[/]")
        return

    # Event distribution
    console.print()
    table = Table(
        title="Drift Events Detected",
        box=box.ROUNDED,
        show_lines=False,
        title_style="bold",
    )
    table.add_column("Event", style="bold")
    table.add_column("Count", justify="right")
    table.add_column("Meaning", style="dim")

    event_meanings = {
        "FILE_DELETED": "User acted on recommendation",
        "FILE_REACCESSED": "Cold file was used again (decision may need review)",
        "FILE_UNCHANGED": "Recommendation not yet acted upon",
        "FILE_MODIFIED": "File content changed since last scan",
        "ACTION_CHANGED": "Decision engine produced different action",
    }
    event_colors = {
        "FILE_DELETED": "green",
        "FILE_REACCESSED": "yellow",
        "FILE_UNCHANGED": "dim",
        "FILE_MODIFIED": "blue",
        "ACTION_CHANGED": "magenta",
    }

    for event_type in ["FILE_DELETED", "FILE_REACCESSED", "ACTION_CHANGED", "FILE_UNCHANGED", "FILE_MODIFIED"]:
        count = by_type.get(event_type, 0)
        if count > 0:
            color = event_colors.get(event_type, "white")
            table.add_row(
                f"[{color}]{event_type}[/]",
                str(count),
                event_meanings.get(event_type, ""),
            )
    console.print(table)

    # Summary panel
    readiness_color = "green" if readiness >= 60 else ("yellow" if readiness >= 30 else "red")
    readiness_bar = "[" + "#" * (readiness // 5) + "-" * (20 - readiness // 5) + "]"

    console.print()
    console.print(Panel(
        f"[bold]Acted on recommendations:[/]   {acted}\n"
        f"[bold]Ignored recommendations:[/]    {ignored}\n"
        f"[bold yellow]Re-accessed cold files:[/]     {reaccessed}\n"
        f"\n"
        f"[bold]Learning Readiness:[/]  [{readiness_color}]{readiness_bar} {readiness}%[/]\n"
        f"[dim]Score increases with more scan-over-scan feedback data.[/]\n"
        f"[dim]At 100%, the system has sufficient data for ML model training.[/]",
        title="[+] Feedback Summary",
        border_style="cyan",
        padding=(1, 2),
    ))

    # Show notable events (up to 5)
    events = feedback_summary.get('events', [])
    notable = [e for e in events if e['event_type'] in ('FILE_DELETED', 'FILE_REACCESSED', 'ACTION_CHANGED')]
    if notable:
        console.print()
        table = Table(
            title="Notable Drift Events",
            box=box.ROUNDED,
            show_lines=False,
            title_style="bold",
        )
        table.add_column("File", style="bold", max_width=30, no_wrap=True)
        table.add_column("Event", justify="center")
        table.add_column("Detail", max_width=50, no_wrap=True)

        for e in notable[:8]:
            color = event_colors.get(e['event_type'], 'white')
            name = os.path.basename(e['path'])
            table.add_row(
                name,
                f"[{color}]{e['event_type']}[/]",
                e['detail'][:50] + "..." if len(e['detail']) > 50 else e['detail'],
            )
        console.print(table)


def display_full_report(
    target_path: str,
    scan_time: float,
    stats: Dict,
    duplicates: Dict[str, List[FileProfile]],
    profiles: List[FileProfile],
    features: List[FeatureVector] = None,
    signal_summary: Dict = None,
    decisions: List[Decision] = None,
    decision_summary: Dict = None,
    insights: List[Insight] = None,
    feedback_summary: Dict = None,
):
    """Display the complete report (Phase 1-5)."""
    display_header(target_path, scan_time)
    display_drive_summary(stats)
    display_access_tiers(stats)
    display_compressibility(stats)
    display_duplicates(duplicates)
    display_video_inventory(profiles)
    display_storage_insight(stats, profiles)

    # Phase 2: Feature Vectors
    if features and signal_summary:
        display_feature_vectors(features, signal_summary)

    # Phase 3: Decisions
    if decisions and decision_summary:
        display_decisions(decisions, decision_summary)

    # Phase 4: Explainable Insights
    if insights:
        display_insights(insights)

    # Phase 5: Feedback Awareness
    if feedback_summary is not None:
        display_feedback(feedback_summary)

    console.print()
    console.print("[dim]Scan complete. All operations were read-only -- no files were modified.[/]")
    console.print()
