# Streaming-Fraud-Detection

## How to Run

### Prerequisites

- Python 3.11 with pip and venv support
- GNU Make
- Git

Install these prerequisites before running the commands below. 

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
[REJECTED] session_003 | sensor_payload must be a JSON object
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

## The model

This section explains:
- How I processed the raw columns and why.
- Why I chose LightGBM.
- How I evaluated the model.
- What performance I expect on unseen data and what I am least confident about.

### How I processed the raw columns

I converted the raw data into numerical features that the model can use.

I excluded `session_id` and `account_id` from the model's input features. I used `account_id` to split the dataset, and `label` as the prediction target.

The remaining input columns consist of:
- Three categorical columns: `connection_type`, `os_family`, and `app_build_channel`.
- Four structured text columns: `event_ts`, `sensor_payload`, `granted_permissions`, and `client_ua`.
- 15 numerical columns.

#### 1. Categorical columns

I applied one-hot encoding to `connection_type`, `os_family`, and `app_build_channel`.

This represents the categories without imposing a numerical order on them. For example, there is no meaningful order among `os_a`, `os_b`, and `os_c`.

**For implementation,** I used scikit-learn's `OneHotEncoder`, fitted it on the training set, and reused the fitted encoder for validation and stream inference. I set `handle_unknown="ignore"` to handle categories that were not present in the training set.

#### 2. Column `event_ts`

I parsed `event_ts`, converted it to UTC, and represented the time of day as `hour_utc`, a floating-point value in the range `[0, 24)`. I calculated it as `hour + minute / 60 + second / 3600`. For example, `2026-10-04T05:30:36Z` becomes `5.51`. Subsecond precision is discarded. Missing or invalid timestamp values produce `NaN` for `hour_utc`.

This feature allows the model to learn patterns associated with the time of day. I omitted the calendar date to avoid relying on the specific dates covered by the dataset.

#### 3. Column `sensor_payload`

The `sensor_payload` column contains a JSON object with three statistics for each reported sensor: `mean`, `var`, and `n`.

I extracted four features for each sensor:

| Feature | Meaning |
|---|---|
| `present` | Whether the sensor is present in the payload: 1 or 0 |
| `mean` | The mean of the sensor readings |
| `var` | The variance of the sensor readings |
| `n` | The number of readings |

For example, the following payload:

```json
{"gyro": {"mean": 1.6, "var": 1.119, "n": 50}}
```

produces these features for `gyro`:

```text
[1, 1.6, 1.119, 50]
```

If a sensor is absent, its features are:

```text
[0, NaN, NaN, 0]
```

The `present` feature distinguishes an absent sensor from a sensor with readings of zero. I retained missing statistics as `NaN` because LightGBM supports missing values directly.

I determined the sensor list from the training set and kept the same feature order during validation and inference.

#### 4. Column `granted_permissions`

For example:

```text
contacts;phone.state;wifi.state
```

I split each string using `;` as the delimiter and converted the resulting permission list into a multi-hot vector. Each position represents a permission: 1 if it is granted and 0 otherwise.

This representation allows a session to have multiple permissions without treating different permission orders as different inputs.

I learned the permission vocabulary from the training set and reused it to generate multi-hot vectors during validation and inference.

#### 5. Column `client_ua`

For example:

```text
gcapp-4.0.8-STABLE os_a
```

is converted into:

```text
[4, 0, 8, 1]
```

The four features are:
- Major version.
- Minor version.
- Patch version.
- A parsing-success indicator: 1 if the version, OS, and release channel were all extracted successfully, and 0 otherwise.

I extracted these fields because the raw strings use different formats to express the same information.

I also compared the extracted OS and release channel with the corresponding columns:
- The extracted OS matched `os_family` in all 15,368 comparable rows.
- The extracted release channel matched `app_build_channel` in all 14,902 comparable rows.

I therefore kept `os_family` and `app_build_channel` and omitted the duplicate OS and channel features from `client_ua`.

Missing version components are represented as `NaN`.

#### 6. Numerical columns

I used the numerical values directly and retained missing values as `NaN`.

I did not apply feature scaling because LightGBM uses tree-based splits and does not require features to be on similar scales.

Finally, I concatenated the extracted features into a single vector for each session. I reused the fitted preprocessing object for validation and stream inference to keep the feature definitions and order consistent.

### Why I chose LightGBM

I chose LightGBM for the following reasons:
- The processed data is tabular, which the tree-based models like LightGBM are good for.
- It can learn nonlinear relationships and interactions between features.
- It handles missing values directly.
- It supports class weighting to address class imbalance.

Only about 4.2% of the sessions are positive. I used `scale_pos_weight` to increase the weight of positive examples in the training loss. I calculated this weight using only the training set.

### How I evaluated the model

I split `sessions_train.csv` into training and validation sets with:
- An approximately 80:20 ratio of sessions.
- Similar positive class proportions of about 4.2%.
- No overlapping accounts between the two sets.

The ratios are approximate because all sessions belonging to an account must remain in the same set.

I chose an account-based split because `stream_sessions.csv` contains accounts that do not appear in the training data. This makes the validation setup closer to the intended inference scenario.

All preprocessing components that learn from data were fitted only on the training set and then applied to the validation set.

I used a classification threshold of 0.5 and evaluated the model using two main metrics:

- **Macro-F1:** This gives equal weight to the F1 scores of both classes. It is more informative than accuracy alone for imbalanced datasets like this dataset.
- **Recall for positive class:** This measures the proportion of suspicious sessions detected. Personally, I think missing a suspicious session can cause worse consequences than raising a false alarm, so I use this metric besides Macro-F1.

The validation results were:
- Macro-F1: `0.9238`
- Recall for positive class: `0.8031`

Detailed results:

```text
              precision    recall  f1-score   support

           0     0.9915    0.9966    0.9940      2921
           1     0.9107    0.8031    0.8536       127

    accuracy                         0.9885      3048
   macro avg     0.9511    0.8999    0.9238      3048
weighted avg     0.9881    0.9885    0.9882      3048

Confusion matrix [[TN, FP], [FN, TP]]:
[[2911   10]
 [  25  102]]
```

### My self-assessment

#### Expected performance on unseen data

I expect similar performance on unseen accounts if their sessions follow a distribution similar to that of the validation data.

The account-based split provides some evidence for this expectation, but it does not guarantee the same performance on future traffic. Changes in application versions, user behavior, or suspicious activity could affect the results.

#### What I am least confident about

I am least confident about how well the model would perform on real production data. Although the validation set contains unseen accounts, it still comes from the same synthetic dataset. Real sessions may be more irregular. They may contain patterns, noise, and suspicious behavior that are not represented in this data. Therefore, the validation results may not reflect the model's performance on real-world data.

## Pipeline

This section explains:
- How the pipeline works and why I chose this design.
- Its limitations and what I would change with more time or at a higher volume.
- How the trained model and preprocessor are loaded for inference.
- How the pipeline handles failures.
- What I would add before using it in production.

### My design

The pipeline runs in a single process and has two stages:

1. **Startup:** Load the trained LightGBM model and fitted preprocessor into memory once.
2. **Session processing:** Read each session from the CSV file, validate it, transform it into features, calculate its risk score, and write the result to the output file and terminal.

If a session is invalid, the pipeline writes the rejected record and its error details to a separate file, then continues with the next session.

A configurable delay between sessions simulates a continuous stream. The pipeline reads and processes records incrementally rather than loading the entire file and predicting all sessions at once.

#### Why I chose this design

- It has few components and dependencies, making it easier to set up, run, and debug.
- It meets the assignment's requirements within the available time.

#### Limitations/Trade-offs

- Sessions are processed sequentially, so a slow session delays the sessions that follow.
- Reading and scoring happen in the same process. The source does not deliver sessions independently while the worker is busy.
- There is no checkpoint mechanism to resume from the last completed session after a restart.

### What I would change with more time or at a higher volume

**With more time:** I would:
- Measure processing throughput and latency, including preprocessing, inference, and output writing.
- Add more failure tests.
- Add checkpointing to resume processing after a restart, while avoiding duplicate results.

**If the volume increased by 100 times:**
- I would first measure whether one worker could still keep up with the arrival rate while meeting the required latency.
- If it could not, I would separate ingestion from scoring using a durable queue and add scoring workers. The queue would buffer incoming sessions, while the workers would process them in parallel. 
- For workers on the same machine, an inter-process lock could protect shared file writes. Across machines, I would use a dedicated output consumer or storage that supports concurrent writes.

### How the model artifacts reach the pipeline

After training, I save:
- The LightGBM model as `artifacts/lightgbm_model.txt`.
- The fitted preprocessor as `artifacts/preprocessor.joblib`.

Both artifacts are included in the repository, so running the pipeline does not require retraining.

At startup, the pipeline loads both artifacts into memory. Each session is transformed using the saved preprocessor before being passed to the model. The preprocessor is not fitted again during inference.

### Failure handling

| Situation | Current behavior |
|---|---|
| A malformed record fails input validation or feature extraction | Reject the session, write the record and error details to the rejection file, and continue with the next session |
| The model or preprocessor cannot be loaded | Stop during startup and report the error |
| An output or rejection record cannot be written | Report the error and stop rather than continue processing without saving results |
| Processing becomes slow | Reading slows down with processing; unread sessions remain in the CSV file |

Malformed records can include invalid JSON, unexpected sensor payload structures, and non-numeric values in numerical fields. Expected missing numerical values are retained as `NaN` rather than automatically rejected. Missing or invalid timestamps also produce `NaN`, and the session is still scored.

### What I would add before production

- **A real ingestion source:** Receive sessions from the application or a messaging system instead of replaying a CSV file.
- **Recovery support:** Save processing progress and coordinate checkpoints with persisted output to avoid missing or duplicating results after a restart.
- **Retries:** Retry temporary failures, such as transient storage errors, with a limited number of attempts.
- **Monitoring:** Track throughput, latency, rejected-record rates, and the proportion of sessions flagged as suspicious.
- **Real-world evaluation:** Validate the model on representative production data and choose an alert threshold based on the costs of missed suspicious sessions and false alarms.
