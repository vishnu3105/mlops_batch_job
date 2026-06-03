# MLOps Batch Job – Rolling Mean Signal Pipeline

A minimal, reproducible MLOps-style batch job that reads OHLCV market data,
computes a rolling mean on `close`, generates a binary trading signal, and
emits structured metrics and detailed logs.

---

## Project structure

```
mlops-batch-job/
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # 10,000-row OHLCV dataset
├── requirements.txt  # Pinned Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample output from a successful run
├── run.log           # Sample log from a successful run
└── README.md         # This file
```

---

## Local run

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py \
  --input   data.csv \
  --config  config.yaml \
  --output  metrics.json \
  --log-file run.log
```

The command is fully parameterised — no hard-coded paths anywhere.

---

## Docker build & run

```bash
# Build the image
docker build -t mlops-task .

# Run the container (prints metrics JSON to stdout, exits 0 on success)
docker run --rm mlops-task
```

To retrieve the output files from the container:

```bash
# Run with a volume mount so metrics.json and run.log land on the host
docker run --rm -v "$(pwd)/output:/app/output" mlops-task \
  python run.py \
  --input   data.csv \
  --config  config.yaml \
  --output  output/metrics.json \
  --log-file output/run.log
```

---

## Configuration reference (`config.yaml`)

| Key       | Type   | Description                                      |
|-----------|--------|--------------------------------------------------|
| `seed`    | int    | NumPy random seed for reproducibility            |
| `window`  | int    | Rolling mean window size (rows)                  |
| `version` | string | Pipeline version tag written to `metrics.json`   |

---

## Processing logic

1. **Config validation** – required keys checked; `numpy.random.seed(seed)` set.
2. **Dataset validation** – missing file, bad CSV, empty file, and missing
   `close` column all raise descriptive errors.
3. **Rolling mean** – `pandas.Series.rolling(window, min_periods=window).mean()`.
   The first `window − 1` rows produce `NaN` and are **excluded** from signal
   computation (warm-up period).
4. **Binary signal** – `signal = 1` if `close > rolling_mean`, else `0`.
5. **Metrics & timing** – wall-clock latency captured via `time.perf_counter()`.

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.5076,
  "latency_ms": 28,
  "seed": 42,
  "status": "success"
}
```

> **Note:** `rows_processed` is 9 996 (= 10 000 − 4 warm-up rows) because
> the first `window − 1 = 4` rows have no valid rolling mean and are
> intentionally excluded to avoid introducing look-ahead bias.

Error output shape:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

---

## Exit codes

| Code | Meaning |
|------|---------|
| `0`  | Success |
| `1`  | Any error (invalid config, bad CSV, unexpected exception) |

---

## Reproducibility guarantee

Pinned dependency versions in `requirements.txt` + fixed `seed` in
`config.yaml` ensure **bit-for-bit identical** `metrics.json` output on
every run against the same `data.csv`.
