"""
AI-Driven Smart Storage Optimization Engine
Phase 1-5 + ML Data Pipeline: Ingestion, Features, Decisions,
Explainability, Feedback & Compression Benchmarking (Read-Only)

Usage:
    python main.py <target_directory>
    python main.py "D:\MyExternalDrive"
    python main.py ./test_data --report report.json
    python main.py ./test_data --benchmark
    python main.py ./test_data --build-dataset
    python main.py ./test_data --train-model
"""

import sys
import os
import time
import argparse

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

from core.scanner import scan_directory
from core.profiler import enrich_profile
from core.video_analyzer import enrich_video_profile
from core.feature_engineer import build_duplicate_map, extract_all_features, summarize_signals
from core.decision_engine import DecisionEngine, summarize_decisions
from core.explainer import generate_all_insights, generate_report, export_report_json
from core.feedback_tracker import detect_drift, summarize_feedback
from core.compression_benchmarker import benchmark_file, check_dependencies
from ml.dataset_builder import build_full_dataset, export_dataset_csv, summarize_dataset
from ml.synthetic_generator import generate_training_corpus
from ml.classifier import prepare_dataset, train_model, evaluate_model
from ml.model_store import save_model, load_model
from storage.database import DatabaseManager
from ui.cli import display_full_report

console = Console()


def run_scan(
    target_path: str,
    db_path: str = None,
    report_path: str = None,
    benchmark: bool = False,
    build_dataset: bool = False,
    train_classifier: bool = False,
):
    """
    Execute the full Phase 1-5 + ML pipeline:
    1. Scan directory -> discover files, collect metadata
    2. Profile files -> compute entropy, BLAKE3 hash
    3. Analyze videos -> extract codec/resolution/bitrate
    4. Store in SQLite -> persist all profiles
    5. Feature extraction -> convert raw data to decision signals
    6. Decision engine -> evaluate rules and recommend actions
    7. Insight generation -> explainable output with audit trails
    8. Feedback awareness -> log decisions, detect drift between scans
    9. [ML] Compression benchmarks -> test strategies on file samples
    10. [ML] Dataset building -> label + synthetic + augmented -> CSV
    11. Display report -> rich CLI summary with all phases
    """
    target_path = os.path.abspath(target_path)

    if not os.path.isdir(target_path):
        console.print(f"[bold red]Error:[/] '{target_path}' is not a valid directory.")
        sys.exit(1)

    console.print()
    console.print("[bold cyan]AI-Driven Smart Storage Optimization Engine[/]")
    mode_label = "Phase 1-5"
    if benchmark:
        mode_label += " + ML Benchmarks"
    if build_dataset:
        mode_label += " + Dataset Builder"
    console.print(f"[dim]{mode_label}: Ingestion, Features, Decisions, Explainability & Feedback (Read-Only)[/]")
    console.print(f"[bold]Scanning:[/] {target_path}")
    console.print()

    start_time = time.time()

    # ─── Stage 1: Discovery ───
    # First, count files for progress bar
    console.print("[dim]Discovering files...[/]")
    all_profiles = []
    for profile in scan_directory(target_path):
        all_profiles.append(profile)

    total_files = len(all_profiles)
    console.print(f"[green]✓[/] Found [bold]{total_files:,}[/] files")

    if total_files == 0:
        console.print("[yellow]No files found. Nothing to analyze.[/]")
        return

    # ─── Stage 2: Profiling (Entropy + Hash) ───
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("({task.completed}/{task.total})"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Profiling files", total=total_files)

        for i, profile in enumerate(all_profiles):
            # Compute entropy and hash
            enrich_profile(profile)

            # If it's a video, extract video metadata
            if profile.is_video:
                enrich_video_profile(profile)

            progress.update(task, advance=1)
            all_profiles[i] = profile

    # ─── Stage 3: Store in Database ───
    console.print("[dim]Saving profiles to database...[/]")
    with DatabaseManager(db_path) as db:
        db.clear_profiles()  # fresh scan
        db.insert_profiles_batch(all_profiles)

        # ─── Stage 4: Generate Report Data ───
        stats = db.get_summary_stats()
        duplicates = db.get_duplicates()

        # ─── Stage 5: Feature Extraction (Phase 2) ───
        console.print("[dim]Extracting feature vectors...[/]")
        dup_map = build_duplicate_map(all_profiles)
        features = extract_all_features(all_profiles, dup_map)
        signal_summary = summarize_signals(features)
        console.print(f"[green][ok][/] Extracted [bold]{len(features)}[/] feature vectors")

        # ─── Stage 6: Decision Engine (Phase 3) ───
        console.print("[dim]Loading ML Compression Classifier...[/]")
        try:
            ml_bundle = load_model()
            console.print("[green][ok][/] ML Model injected successfully")
        except Exception as e:
            ml_bundle = None
            console.print(f"[yellow]Warning:[/] Failed to load ML model ({str(e)}). Using default rules.")

        console.print("[dim]Running decision engine...[/]")
        engine = DecisionEngine(ml_bundle=ml_bundle)
        decisions = engine.evaluate_batch(features)
        decision_summary = summarize_decisions(decisions)
        
        # Display ML stats quickly
        ml_stats = decision_summary.get("ml_stats", {})
        by_source = decision_summary.get("by_source", {})
        
        console.print(f"  [cyan]Decision Sources:[/] Rules applied: {by_source.get('RULE', 0)} | ML used: {by_source.get('ML', 0)}")
        
        if ml_stats and ml_stats.get("prediction_count", 0) > 0:
            console.print(f"  [cyan]ML Strategies:[/]")
            for strat, count in ml_stats["strategies"].items():
                console.print(f"    - {strat}: {count}")

        # Persist ML usage stats to database run_history table
        db.log_run_history(decision_summary)

        actionable = decision_summary['actionable_count']
        console.print(f"[green][ok][/] Evaluated [bold]{len(decisions)}[/] files, [bold]{actionable}[/] actionable")

        # ─── Stage 7: Insight Generation (Phase 4) ───
        console.print("[dim]Generating explainable insights...[/]")
        insights = generate_all_insights(decisions, features)
        console.print(f"[green][ok][/] Generated [bold]{len(insights)}[/] insight cards")

        # ─── Stage 8: Feedback Awareness (Phase 5) ───
        feedback_summary = None
        prev_count = db.get_decision_count()

        if prev_count > 0:
            console.print("[dim]Detecting drift from previous scan...[/]")
            previous_decisions = db.get_previous_decisions()
            drift_events = detect_drift(all_profiles, decisions, previous_decisions)
            if drift_events:
                db.log_feedback_events_batch(drift_events)
            feedback_summary = summarize_feedback(drift_events)
            console.print(f"[green][ok][/] Detected [bold]{len(drift_events)}[/] drift events")
        else:
            console.print("[dim]First scan -- feedback tracking begins now.[/]")
            feedback_summary = {'total_events': 0, 'by_event_type': {},
                               'learning_readiness_score': 0, 'events': [],
                               'acted_on_recommendations': 0,
                               'ignored_recommendations': 0,
                               'reaccessed_cold_files': 0}

        # Log current decisions for future comparison
        console.print("[dim]Logging decisions for future feedback...[/]")
        db.log_decisions(decisions)
        db.populate_interactive_decisions(decisions)
        console.print(f"[green][ok][/] Logged [bold]{len(decisions)}[/] decisions to interactive dashboard and history")

        # ─── Stage 9: ML Compression Benchmarks (optional) ───
        benchmark_results = []
        if benchmark:
            deps = check_dependencies()
            missing = [k for k, v in deps.items() if not v]
            if missing:
                console.print(f"[yellow]Warning:[/] Missing libraries: {', '.join(missing)}")
                console.print("[dim]Install with: pip install lz4 zstandard[/]")
            else:
                console.print()
                console.print("[bold magenta]── ML: Compression Benchmarking ──[/]")
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[bold magenta]{task.description}"),
                    BarColumn(bar_width=40),
                    TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                    TextColumn("({task.completed}/{task.total})"),
                    TimeElapsedColumn(),
                    console=console,
                ) as progress:
                    task = progress.add_task("Benchmarking files", total=total_files)

                    for profile in all_profiles:
                        results = benchmark_file(profile)
                        if results:
                            benchmark_results.extend(results)
                            db.insert_benchmark_results_batch(results)
                        progress.update(task, advance=1)

                bench_files = len(set(r.path for r in benchmark_results))
                console.print(
                    f"[green][ok][/] Benchmarked [bold]{bench_files}[/] files, "
                    f"[bold]{len(benchmark_results)}[/] strategy results stored"
                )

        # ─── Stage 10: ML Dataset Building (optional) ───
        if build_dataset:
            console.print()
            console.print("[bold magenta]── ML: Building Training Dataset ──[/]")

            # Load benchmarks from DB if not just generated
            if not benchmark_results:
                benchmark_results = db.get_all_benchmarks()

            if not benchmark_results:
                console.print(
                    "[yellow]No benchmark data found. Run with --benchmark first.[/]"
                )
            else:
                console.print("[dim]Scoring strategies and labeling data...[/]")
                dataset = build_full_dataset(benchmark_results, all_profiles)
                summary = summarize_dataset(dataset)

                # Store in DB
                db.clear_training_dataset()
                db.insert_training_rows_batch(dataset)

                # Export CSV
                csv_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "training_dataset.csv",
                )
                export_dataset_csv(dataset, csv_path)

                console.print(f"[green][ok][/] Dataset: [bold]{summary['total_rows']}[/] rows")
                console.print(
                    f"  Real: {summary['ratios']['real_pct']}% | "
                    f"Synthetic: {summary['ratios']['synthetic_pct']}% | "
                    f"Augmented: {summary['ratios']['augmented_pct']}%"
                )
                console.print(f"  Strategies: {summary['by_strategy']}")
                console.print(f"[green][ok][/] Exported to: [bold]{csv_path}[/]")

        # ─── Stage 11: ML Classifier Training (optional) ───
        if train_classifier:
            console.print()
            console.print("[bold magenta]── ML: Training Compression Classifier ──[/]")

            # Generate dataset combining real benchmarks (if any) and large synthetic corpus
            console.print("[dim]Loading training data (real + synthetic)...[/]")
            benchmark_results = db.get_all_benchmarks()
            corpus = []
            if benchmark_results:
                from ml.dataset_builder import build_full_dataset
                real_corpus = build_full_dataset(benchmark_results, all_profiles)
                corpus.extend(real_corpus)
                console.print(f"  Loaded [bold]{len(real_corpus)}[/] real/augmented rows from DB")

            synthetic_corpus = generate_training_corpus(target_rows=2000)
            corpus.extend(synthetic_corpus)
            console.print(f"[green][ok][/] Using [bold]{len(corpus)}[/] total training rows")

            # Prepare, train, evaluate
            console.print("[dim]Training RandomForest classifier...[/]")
            data = prepare_dataset(corpus)
            model = train_model(data["X_train"], data["y_train"])
            results = evaluate_model(
                model, data["X_test"], data["y_test"],
                data["label_encoder"], data["feature_names"],
            )

            console.print(f"[green][ok][/] Accuracy: [bold]{results['accuracy']:.2%}[/]")
            console.print(f"  Per-class F1: {results['per_class_f1']}")

            # Feature importance
            console.print("[dim]Top features:[/]")
            for feat, imp in list(results["feature_importance"].items())[:5]:
                bar = "#" * int(imp * 40)
                console.print(f"  {feat:30s}: {imp:.4f}  {bar}")

            # Save model
            model_path = save_model(
                model=model, encoders=data["encoders"],
                label_encoder=data["label_encoder"],
                feature_names=data["feature_names"],
                metrics={"accuracy": results["accuracy"],
                         "per_class_f1": results["per_class_f1"]},
            )
            console.print(f"[green][ok][/] Model saved to: [bold]{model_path}[/]")

    scan_time = time.time() - start_time

    # ─── Stage 11: Display ───
    display_full_report(
        target_path=target_path,
        scan_time=scan_time,
        stats=stats,
        duplicates=duplicates,
        profiles=all_profiles,
        features=features,
        signal_summary=signal_summary,
        decisions=decisions,
        decision_summary=decision_summary,
        insights=insights,
        feedback_summary=feedback_summary,
    )

    # ─── Optional: Export JSON Report ───
    if report_path:
        report = generate_report(insights, target_path, scan_time, decision_summary)
        export_report_json(report, report_path)
        console.print(f"\n[green][ok][/] Report exported to: [bold]{report_path}[/]")


def main():
    """Parse CLI arguments and run the scan."""
    parser = argparse.ArgumentParser(
        description="AI-Driven Smart Storage Optimization Engine -- Phase 1-5 + ML & Autopilot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py ./test_data
    python main.py "D:\\MyExternalDrive"
    python main.py --execute-pending
    python main.py --autopilot --poll-interval 2
    python main.py --rollback 12
        """,
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Path to the directory to scan (e.g. D:\\MyDrive, ./folder)",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Custom path for the SQLite database file (default: project directory)",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Export full insights report as JSON (e.g. --report insights.json)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run compression benchmarks (LZ4, zstd) on all files",
    )
    parser.add_argument(
        "--build-dataset",
        action="store_true",
        help="Build ML training dataset from benchmark results",
    )
    parser.add_argument(
        "--train-model",
        action="store_true",
        help="Train compression strategy classifier (Phase 2 ML)",
    )
    parser.add_argument(
        "--execute-pending",
        action="store_true",
        help="Physically execute all pending accepted optimization actions from the database",
    )
    parser.add_argument(
        "--autopilot",
        action="store_true",
        help="Start the background autonomous optimization worker daemon",
    )
    parser.add_argument(
        "--rollback",
        type=int,
        default=None,
        metavar="DECISION_ID",
        help="Roll back a previously completed physical optimization decision by its SQLite ID",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=3,
        help="Daemon database polling interval in seconds (default: 3)",
    )

    args = parser.parse_args()

    # Determine DB path
    db_path = args.db
    if not db_path:
        db_path = os.path.join(os.getcwd(), "storage_profiles.db")

    # 1. Check for rollback request
    if args.rollback is not None:
        from storage.database import DatabaseManager
        from core.rollback_engine import RollbackEngine
        db = DatabaseManager(db_path)
        try:
            print(f"[CLI] Initiating rollback for decision ID {args.rollback}...")
            success = RollbackEngine.rollback_decision(args.rollback, db)
            if success:
                print(f"[CLI] Successfully reverted decision ID {args.rollback}.")
            else:
                print(f"[CLI] Failed to roll back decision ID {args.rollback}.")
        except Exception as e:
            print(f"[CLI] [ERROR] Rollback failed: {str(e)}")
        finally:
            db.close()
        return

    # 2. Check for execute pending request
    if args.execute_pending:
        from storage.database import DatabaseManager
        from core.executor import ActionExecutor
        db = DatabaseManager(db_path)
        try:
            pending = db.get_pending_accepted_decisions()
            if not pending:
                print("[CLI] No pending accepted decisions to execute.")
                return
            print(f"[CLI] Discovered {len(pending)} pending accepted decisions to execute.")
            for d in pending:
                d_id = d['id']
                filepath = d['filename']
                db.update_decision_execution_status(d_id, 'running')
                try:
                    rollback_data = ActionExecutor.execute_decision(d_id, db)
                    import json
                    db.update_decision_execution_status(d_id, 'success', rollback_data=json.dumps(rollback_data))
                    print(f"[CLI] Success: Decision {d_id} successfully executed.")
                except Exception as err:
                    db.update_decision_execution_status(d_id, 'failed', error_message=str(err))
                    print(f"[CLI] Failed: Decision {d_id} execution crashed: {str(err)}")
        finally:
            db.close()
        return

    # 3. Check for autopilot background daemon launch
    if args.autopilot:
        from storage.database import DatabaseManager
        from core.autonomous_worker import AutonomousDaemon
        # Auto-enable autopilot mode in DB metadata
        db = DatabaseManager(db_path)
        db.set_metadata("autopilot_enabled", "true")
        db.close()
        
        daemon = AutonomousDaemon(db_path, poll_interval=args.poll_interval)
        try:
            daemon.start()
        except KeyboardInterrupt:
            daemon.stop()
        return

    # 4. Standard scan sequence (requires positional target directory)
    if not args.target:
        parser.print_help()
        sys.exit(1)

    run_scan(
        args.target,
        args.db,
        args.report,
        benchmark=args.benchmark,
        build_dataset=args.build_dataset,
        train_classifier=args.train_model,
    )


if __name__ == "__main__":
    main()
