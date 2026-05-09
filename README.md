# AI-Driven Smart Storage Optimization Engine

An intelligent, multi-phase storage optimization system designed for external drives. This engine scans, profiles, and analyzes files to recommend data-saving actions (such as deduplication, compression, and transcoding) using a hybrid approach of rule-based logic and Machine Learning models.

## Features

- **Deep File Profiling**: Computes file entropy to determine compressibility and uses BLAKE3 hashing to detect exact duplicates.
- **Video Analysis**: Extracts video metadata (codec, resolution, bitrate) to identify bloated or raw video files suitable for transcoding.
- **Feature Engineering**: Converts raw file metadata into structured decision signals (e.g., access tier, compressibility score, duplicate flags).
- **Decision Engine (Rule-based & ML)**: Evaluates file features and outputs recommended actions. Uses a trained Machine Learning Classifier (RandomForest) to predict the optimal compression strategy, falling back to heuristics if the model is unavailable.
- **Explainability & Insights**: Generates human-readable insight cards explaining *why* a decision was made.
- **Feedback & Drift Detection**: Logs decisions and detects if a file's state has drifted between scans, learning from past recommendations.
- **ML Data Pipeline**: 
  - **Benchmarking**: Tests LZ4 and Zstandard compression strategies on file samples to measure space saved vs. time taken.
  - **Dataset Building**: Generates synthetic data, augments real benchmark data, and labels the optimal strategy.
  - **Classifier Training**: Trains a Random Forest model to predict the best strategy (`fast_compression`, `balanced_compression`, `max_compression`) based on file features.

## Project Structure

- `core/`: Core engine components.
  - `scanner.py`: Discovers files and basic metadata.
  - `profiler.py`: Entropy and hash computation.
  - `video_analyzer.py`: Video metadata extraction.
  - `feature_engineer.py`: Generates decision signals.
  - `decision_engine.py`: Makes storage optimization recommendations.
  - `explainer.py`: Generates insights and reports.
  - `feedback_tracker.py`: Tracks historical decisions and detects drift.
  - `compression_benchmarker.py`: Runs real compression benchmarks.
- `ml/`: Machine Learning pipeline.
  - `dataset_builder.py`: Constructs the labeled dataset.
  - `synthetic_generator.py`: Generates synthetic training data.
  - `classifier.py`: Prepares data, trains, and evaluates the ML model.
  - `model_store.py`: Loads and saves the trained ML model (`trained_model.pkl`).
- `storage/`: Database management (`database.py` utilizing SQLite).
- `ui/`: CLI interfaces and rich reporting.
- `main.py`: The main entry point orchestrating all phases.
- `config.py`: Centralized configuration (thresholds, rules, ML settings).
- `verify_*.py`: Suite of verification scripts to test individual modules.

## Installation

Ensure you have Python 3.8+ installed.

1. Clone or download the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: For benchmarking, ensure `lz4` and `zstandard` are installed)*

## Usage

The main interface is through `main.py`.

### 1. Basic Scan & Report (Phase 1-5)
Scans the directory, profiles files, makes decisions, and displays a summary.
```bash
python main.py "D:\MyExternalDrive"
```

### 2. Export Insights to JSON
Saves the detailed decision report to a file.
```bash
python main.py ./test_data --report insights.json
```

### 3. Run Compression Benchmarks
Tests different compression algorithms on your files to gather real-world performance data.
```bash
python main.py ./test_data --benchmark
```

### 4. Build ML Training Dataset
Creates a training dataset combining real benchmarks and synthetic data.
```bash
python main.py ./test_data --benchmark --build-dataset
```

### 5. Train the ML Classifier
Trains the compression strategy classifier using the generated dataset.
```bash
python main.py ./test_data --train-model
```

## How It Works

1. **Ingestion**: Discovers files and extracts metadata.
2. **Profiling**: Reads file chunks to compute entropy and hashes.
3. **Features**: Transforms metadata into actionable signals.
4. **Decisions**: Applies the trained ML model or rules to recommend actions.
5. **Insights**: Generates an explainable report.
6. **ML Upgrades**: Uses the `--benchmark`, `--build-dataset`, and `--train-model` flags to continuously improve the ML decision engine based on actual drive data.
