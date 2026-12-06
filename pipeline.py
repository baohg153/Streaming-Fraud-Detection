import argparse
import csv
import json
import math
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
from preprocessing import DataPreprocessing


def write_jsonl(file, record):
    """Write a record and flush it to the file immediately."""
    file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    file.flush()


def score_session(session, preprocessor, model):
    """Validate a session, transform its features, and return its risk score."""
    session_id = session.get("session_id")

    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("Missing session_id")

    session_df = pd.DataFrame([session])

    # Reuse the fitted preprocessor without refitting.
    features = preprocessor.transform(session_df)

    # For a model loaded with lgb.Booster, predict returns the class 1 score.
    risk_score = float(model.predict(features)[0])

    if not math.isfinite(risk_score) or not 0 <= risk_score <= 1:
        raise ValueError(f"Invalid risk score: {risk_score}")

    return {
        "session_id": session_id,
        "risk_score": risk_score,
    }


def run_pipeline(args):
    input_path = Path(args.input)
    output_path = Path(args.output)
    rejected_path = Path(args.rejected)

    # Prevent overwriting inputs or writing both output types to the same file.
    paths = [
        input_path.resolve(),
        output_path.resolve(),
        rejected_path.resolve(),
        Path(args.model).resolve(),
        Path(args.preprocessor).resolve(),
    ]
    if len(set(paths)) != len(paths):
        raise ValueError("Input, output, and artifact paths must be different")

    # Load artifacts once at startup.
    # If loading fails, stop the program and report the error.
    model = lgb.Booster(model_file=args.model)
    preprocessor = joblib.load(args.preprocessor)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)

    successful = 0
    rejected = 0
    started_at = time.perf_counter()

    # Overwrite outputs on each run instead of appending to previous results.
    with (
        input_path.open("r", encoding="utf-8-sig", newline="") as source,
        output_path.open("w", encoding="utf-8") as output,
        rejected_path.open("w", encoding="utf-8") as errors,
    ):
        reader = csv.DictReader(source)

        required_columns = {"session_id"}
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("CSV is missing session_id column")

        for record_number, session in enumerate(reader, start=1):
            try:
                # DictReader uses the None key for extra fields in a record.
                if None in session:
                    raise ValueError("CSV record has extra fields")

                if any(
                    value is None
                    for key, value in session.items()
                    if key != "event_ts"
                ):
                    raise ValueError("CSV record has missing fields")

                result = score_session(session, preprocessor, model)

            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                # Catch session data errors only.
                # Model or system errors outside these types stop the program.
                write_jsonl(errors, {
                    "record_number": record_number,
                    "session_id": session.get("session_id"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "record": session,
                })

                rejected += 1
                print(
                    f"[REJECTED] {session.get('session_id')} | {exc}",
                    flush=True,
                )

            else:
                # Write outside try so storage errors are not treated as bad records.
                write_jsonl(output, result)

                successful += 1

                warning = "WARNING" if result["risk_score"] > 0.5 else ""
                print(
                    f"[SCORED] {result['session_id']} | "
                    f"risk_score={result['risk_score']:.6f} | {warning}",
                    flush=True,
                )

            # Simulate continuously arriving sessions.
            time.sleep(args.interval)

    elapsed = time.perf_counter() - started_at

    print(
        f"\nCompleted | Scored: {successful} | "
        f"Rejected: {rejected} | Elapsed: {elapsed:.2f}s"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Replay and score sessions")

    parser.add_argument(
        "--input", default="raw_data/stream_sessions.csv"
    )
    parser.add_argument(
        "--model", default="artifacts/lightgbm_model.txt"
    )
    parser.add_argument(
        "--preprocessor", default="artifacts/preprocessor.joblib"
    )
    parser.add_argument(
        "--output", default="outputs/scored_sessions.jsonl"
    )
    parser.add_argument(
        "--rejected", default="outputs/rejected_sessions.jsonl"
    )
    parser.add_argument(
        "--interval", type=float, default=0.01,
        help="Delay between sessions in seconds",
    )

    args = parser.parse_args()

    if not math.isfinite(args.interval) or args.interval < 0:
        parser.error("--interval must be a finite number >= 0")

    return args


if __name__ == "__main__":
    run_pipeline(parse_args())
