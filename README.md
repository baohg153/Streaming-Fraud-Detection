# Streaming-Fraud-Detection

## How to Run

### Prerequisites

- Python 3.11 with pip and venv support
- GNU Make
- Git

### 1. Clone the repository

```bash
git clone https://github.com/baohg153/Streaming-Fraud-Detection.git
cd Streaming-Fraud-Detection
```

### 2. Set up the environment

```bash
make setup
```

This creates a local virtual environment in `.env/` and installs the
dependencies from `requirements.txt`. Manual activation is not required.

### 3. Run the pipeline

```bash
make run
```

The pipeline loads the saved model and preprocessor, then replays
`raw_data/stream_sessions.csv` one session at a time.

Expected terminal output:

```text
[SCORED] session_001 | risk_score=0.023000 |
[SCORED] session_002 | risk_score=0.872000 | WARNING
[REJECTED] session_003 | Missing event_ts
...
```

Each entry reports the **session ID** and either a **risk score** or a **rejection reason**. Scores above 0.5 are flagged with `WARNING`.

Malformed sessions are logged and skipped. Processing continues with
the next session. A summary of scored and rejected sessions is printed
when the replay finishes. Results are saved in 2 output files in `outputs/`.

### Output files

- `outputs/scored_sessions.jsonl`: session IDs and risk scores.
- `outputs/rejected_sessions.jsonl`: rejected records and error details.

Output files are overwritten on each run.