import pandas as pd
import json
from sklearn.preprocessing import OneHotEncoder
import numpy as np
import re

# Column sensor payload ----
class SensorVectorizer:
    def fit(self, payloads):
        records = [json.loads(p) for p in payloads]

        self.sensors_ = sorted({
            sensor for record in records for sensor in record
        })

        if not self.sensors_:
            raise ValueError("No sensors found in training data")

        self.feature_names_ = [
            f"{sensor}_{field}"
            for sensor in self.sensors_
            for field in ("present", "mean", "var", "n")
        ]

        return self

    def transform(self, payloads):
        records = [json.loads(p) for p in payloads]
        return self._extract(records).tolist()

    def fit_transform(self, payloads):
        return self.fit(payloads).transform(payloads)

    def _extract(self, records):
        vectors = []

        for record in records:
            vector = []

            for sensor in self.sensors_:
                present = sensor in record
                values = record[sensor] if present else {}

                vector.extend([
                    int(present),
                    values.get("mean", np.nan),
                    values.get("var", np.nan),
                    values.get("n", np.nan) if present else 0,
                ])

            vectors.append(vector)

        return np.asarray(vectors, dtype=float).reshape(
            len(records), len(self.feature_names_)
        )

# Column "Granted permission" ----
def parse_permissions(value):
    if not isinstance(value, str):
        return []

    return sorted({
        permission.strip().lower()
        for permission in value.split(";")
        if permission.strip()
    })

# Column "Client UA" -----
def extract_ua_features(client_ua):
    """Extract six features from a client_ua string."""
    text = client_ua.lower().strip() if isinstance(client_ua, str) else ""

    version = re.search(r"\bgcapp\s*[/\-]?\s*v?(\d+)\.(\d+)\.(\d+)\b", text)
    os_match = re.search(r"\bos_[a-z]+\b", text)
    channel = re.search(r"\b(stable|beta)\b", text)

    return {
        "ua_version_major": int(version.group(1)) if version else None,
        "ua_version_minor": int(version.group(2)) if version else None,
        "ua_version_patch": int(version.group(3)) if version else None,
        "ua_os": os_match.group() if os_match else None,
        "ua_channel": channel.group(1) if channel else None,
        "ua_parse_ok": int(
            version is not None
            and os_match is not None
            and channel is not None
        ),
    }

def encode_client_ua(client_ua_list):
    """Vector: [major, minor, patch, parse_ok]."""
    vectors = []

    for text in client_ua_list:
        features = extract_ua_features(text)

        vectors.append([
            features[key] if features[key] is not None else float("nan")
            for key in (
                "ua_version_major",
                "ua_version_minor",
                "ua_version_patch",
            )
        ] + [features["ua_parse_ok"]])

    return vectors

class DataPreprocessing:
    CATEGORICAL_COLUMNS = [
        "connection_type",
        "os_family",
        "app_build_channel",
    ]

    SPECIAL_COLUMNS = {
        "event_ts",
        "sensor_payload",
        "granted_permissions",
        "client_ua",
        *CATEGORICAL_COLUMNS,
    }

    def __init__(self, exclude_columns=None):
        self.exclude_columns = {
            "session_id", "account_id", "label",
        } | set(exclude_columns or [])

    def _normalize_categories(self, df):
        return (
            df[self.CATEGORICAL_COLUMNS]
            .astype("string")
            .apply(lambda col: col.str.strip().str.lower())
            .fillna("__missing__")
        )

    @staticmethod
    def _extract_timestamp_hours(timestamps):
        """Extract decimal UTC hours; missing or invalid timestamps become NaN."""
        parsed = pd.to_datetime(
            timestamps, utc=True, format="mixed", errors="coerce"
        )
        decimal_hours = (
            parsed.dt.hour
            + parsed.dt.minute / 60
            + parsed.dt.second / 3600
        )
        return decimal_hours.to_numpy(dtype=float).reshape(-1, 1)

    @staticmethod
    def _parse_payload(payload):
        """Raise an error for invalid JSON so the calling pipeline can handle it."""
        record = json.loads(payload) if isinstance(payload, str) else payload

        if not isinstance(record, dict):
            raise ValueError("sensor_payload must be a JSON object")

        if any(not isinstance(value, dict) for value in record.values()):
            raise ValueError("Each sensor's data must be an object")

        return record

    def fit(self, train_df):
        self.numeric_columns_ = [
            col for col in train_df.columns
            if col not in self.SPECIAL_COLUMNS
            and col not in self.exclude_columns
        ]

        train_df[self.numeric_columns_].apply(
            pd.to_numeric, errors="raise"
        )

        records = [
            self._parse_payload(p)
            for p in train_df["sensor_payload"]
        ]

        self.sensors_ = sorted({
            sensor for record in records for sensor in record
        })

        self.permissions_ = sorted({
            permission
            for value in train_df["granted_permissions"]
            for permission in parse_permissions(value)
        })

        self.category_encoder_ = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )

        self.category_encoder_.fit(
            self._normalize_categories(train_df)
        )

        self.feature_names_ = (
            self.numeric_columns_
            + ["hour_utc"]
            + [
                f"sensor_{sensor}_{field}"
                for sensor in self.sensors_
                for field in ("present", "mean", "var", "n")
            ]
            + [
                f"permission_{permission}"
                for permission in self.permissions_
            ]
            + [
                "ua_version_major",
                "ua_version_minor",
                "ua_version_patch",
                "ua_parse_ok",
            ]
            + self.category_encoder_.get_feature_names_out(
                self.CATEGORICAL_COLUMNS
            ).tolist()
        )

        return self

    def transform(self, df):
        if not hasattr(self, "feature_names_"):
            raise RuntimeError("Call fit() before transform()")

        required = (set(self.numeric_columns_) | self.SPECIAL_COLUMNS) - {"event_ts"}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(f"Lack of columns: {sorted(missing)}")

        # Preserve the column order learned from the training data.
        numeric = (
            df[self.numeric_columns_]
            .apply(pd.to_numeric, errors="raise")
            .to_numpy(dtype=float, na_value=np.nan)
        )

        timestamps = df.get("event_ts", pd.Series(np.nan, index=df.index))
        timestamp_hours = self._extract_timestamp_hours(timestamps)

        special_vectors = []

        for payload, permissions, client_ua in df[
            ["sensor_payload", "granted_permissions", "client_ua"]
        ].itertuples(index=False, name=None):
            record = self._parse_payload(payload)
            vector = []

            # Sensor: [present, mean, var, n].
            for sensor in self.sensors_:
                present = sensor in record
                values = record[sensor] if present else {}

                vector.extend([
                    int(present),
                    values.get("mean", np.nan),
                    values.get("var", np.nan),
                    values.get("n", np.nan) if present else 0,
                ])

            # Permissions: multi-hot.
            permission_set = set(parse_permissions(permissions))
            vector.extend(
                int(permission in permission_set)
                for permission in self.permissions_
            )

            # Client UA.
            ua = extract_ua_features(client_ua)

            vector.extend([
                ua["ua_version_major"],
                ua["ua_version_minor"],
                ua["ua_version_patch"],
                ua["ua_parse_ok"],
            ])

            special_vectors.append(vector)

        special_width = (
            4 * len(self.sensors_)
            + len(self.permissions_)
            + 4  # Client UA
        )

        special = np.asarray(
            special_vectors, dtype=float
        ).reshape(len(df), special_width)

        categorical = self.category_encoder_.transform(
            self._normalize_categories(df)
        )

        return np.concatenate(
            [numeric, timestamp_hours, special, categorical],
            axis=1,
        )

    def fit_transform(self, train_df):
        return self.fit(train_df).transform(train_df)
