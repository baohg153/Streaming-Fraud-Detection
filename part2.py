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
    """Ghi một record và đẩy ngay dữ liệu ra file."""
    file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    file.flush()


def score_session(session, preprocessor, model):
    """Kiểm tra một session, transform và trả risk score."""
    session_id = session.get("session_id")

    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("Missing session_id")

    timestamp = session.get("event_ts")

    if not isinstance(timestamp, str) or not timestamp.strip():
        raise ValueError("Missing event_ts")

    # Kiểm tra timestamp hợp lệ.
    parsed_timestamp = pd.to_datetime(timestamp, utc=True, errors="raise")

    if pd.isna(parsed_timestamp):
        raise ValueError("Invalid event_ts")

    session_df = pd.DataFrame([session])

    # Dùng preprocessing đã fit, không fit lại.
    features = preprocessor.transform(session_df)

    # Với model được load bằng lgb.Booster, predict trả score class 1.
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

    # Tránh vô tình ghi đè input hoặc ghi chung hai loại output.
    paths = [
        input_path.resolve(),
        output_path.resolve(),
        rejected_path.resolve(),
        Path(args.model).resolve(),
        Path(args.preprocessor).resolve(),
    ]
    if len(set(paths)) != len(paths):
        raise ValueError("Input, output, and artifact paths must be different")

    # Load một lần khi khởi động.
    # Nếu artifact lỗi, chương trình dừng và báo lỗi rõ ràng.
    model = lgb.Booster(model_file=args.model)
    preprocessor = joblib.load(args.preprocessor)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)

    successful = 0
    rejected = 0
    started_at = time.perf_counter()

    # Mỗi lần chạy tạo lại output, không append kết quả của lần chạy trước.
    with (
        input_path.open("r", encoding="utf-8-sig", newline="") as source,
        output_path.open("w", encoding="utf-8") as output,
        rejected_path.open("w", encoding="utf-8") as errors,
    ):
        reader = csv.DictReader(source)

        required_columns = {"session_id", "event_ts"}
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("CSV is missing session_id or event_ts columns")

        for record_number, session in enumerate(reader, start=1):
            try:
                # DictReader dùng key None khi dòng có thừa trường.
                if None in session:
                    raise ValueError("CSV record has extra fields")

                if any(value is None for value in session.values()):
                    raise ValueError("CSV record has missing fields")

                result = score_session(session, preprocessor, model)

            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                # Chỉ bắt lỗi dữ liệu của session.
                # Lỗi model/hệ thống ngoài nhóm này sẽ dừng chương trình.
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
                # Ghi ngoài try để lỗi lưu output không bị coi là record lỗi.
                write_jsonl(output, result)

                successful += 1

                warning = "WARNING" if result["risk_score"] > 0.5 else ""
                print(
                    f"[SCORED] {result['session_id']} | "
                    f"risk_score={result['risk_score']:.6f} | {warning}",
                    flush=True,
                )

            # Mô phỏng session đến liên tục.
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