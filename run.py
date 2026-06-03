"""
MLOps Batch Job: Rolling Mean Signal Pipeline
Loads config, reads OHLCV CSV, computes rolling mean on close,
generates binary signal, writes metrics.json and run.log.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    """Configure root logger to write to both file and stdout."""
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # File handler – detailed DEBUG level
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler – INFO level
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str) -> dict:
    """Parse YAML config and validate required fields."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if not isinstance(cfg, dict):
        raise ValueError("Config YAML must be a mapping (dict).")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {sorted(missing)}")

    # Type / sanity checks
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"'seed' must be an integer, got: {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError(f"'version' must be a non-empty string, got: {cfg['version']!r}")

    return cfg


# ---------------------------------------------------------------------------
# Dataset loading & validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str) -> pd.DataFrame:
    """Read CSV, validate it is non-empty and contains 'close' column."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty (zero rows).")

    # Normalise column names to lowercase for robustness
    df.columns = [c.strip().lower() for c in df.columns]

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Available columns: {list(df.columns)}"
        )

    # Coerce close to numeric; non-numeric values become NaN
    df["close"] = pd.to_numeric(df["close"], errors="coerce")

    nan_count = df["close"].isna().sum()
    if nan_count > 0:
        raise ValueError(
            f"Column 'close' contains {nan_count} non-numeric / NaN value(s) after parsing."
        )

    return df


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def compute_rolling_mean(series: pd.Series, window: int) -> pd.Series:
    """
    Compute rolling mean with min_periods=window.
    The first (window-1) rows produce NaN and are EXCLUDED from signal
    computation – this keeps the pipeline deterministic and avoids
    look-ahead bias in the warm-up period.
    """
    return series.rolling(window=window, min_periods=window).mean()


def compute_signal(close: pd.Series, rolling_mean: pd.Series) -> pd.Series:
    """
    Binary signal:
      signal = 1  if close > rolling_mean
             = 0  otherwise (including NaN rows which are excluded before this)
    Only rows where rolling_mean is not NaN are considered.
    """
    valid_mask = rolling_mean.notna()
    signal = pd.Series(np.nan, index=close.index, dtype=float)
    signal[valid_mask] = np.where(
        close[valid_mask] > rolling_mean[valid_mask], 1.0, 0.0
    )
    return signal


# ---------------------------------------------------------------------------
# Metrics writer
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, payload: dict) -> None:
    """Serialise metrics dict to JSON file."""
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> int:
    """
    Execute full pipeline.
    Returns exit code: 0 = success, 1 = failure.
    """
    t_start = time.perf_counter()
    logger = setup_logging(args.log_file)

    version = "unknown"  # filled once config is loaded

    logger.info("=" * 60)
    logger.info("MLOps Batch Job – START")
    logger.info(f"  input   : {args.input}")
    logger.info(f"  config  : {args.config}")
    logger.info(f"  output  : {args.output}")
    logger.info(f"  log-file: {args.log_file}")
    logger.info("=" * 60)

    try:
        # ------------------------------------------------------------------ #
        # Step 1 – Load & validate config
        # ------------------------------------------------------------------ #
        logger.info("Step 1/4 – Loading config …")
        cfg = load_config(args.config)
        version = cfg["version"]
        seed = cfg["seed"]
        window = cfg["window"]

        logger.info(f"  version : {version}")
        logger.info(f"  seed    : {seed}")
        logger.info(f"  window  : {window}")

        # Set global random seed for reproducibility
        np.random.seed(seed)
        logger.debug(f"Random seed set to {seed} (numpy).")

        # ------------------------------------------------------------------ #
        # Step 2 – Load & validate dataset
        # ------------------------------------------------------------------ #
        logger.info("Step 2/4 – Loading dataset …")
        df = load_dataset(args.input)
        total_rows = len(df)
        logger.info(f"  Rows loaded : {total_rows:,}")
        logger.debug(f"  Columns     : {list(df.columns)}")

        # ------------------------------------------------------------------ #
        # Step 3 – Rolling mean
        # ------------------------------------------------------------------ #
        logger.info(f"Step 3/4 – Computing rolling mean (window={window}) …")
        df["rolling_mean"] = compute_rolling_mean(df["close"], window)

        warm_up_rows = window - 1
        valid_rows = total_rows - warm_up_rows
        logger.info(
            f"  Warm-up rows excluded (NaN): {warm_up_rows}  |  "
            f"Valid rows for signal: {valid_rows:,}"
        )
        logger.debug(f"  Rolling mean sample (last 5):\n{df['rolling_mean'].tail()}")

        # ------------------------------------------------------------------ #
        # Step 4 – Signal generation + metrics
        # ------------------------------------------------------------------ #
        logger.info("Step 4/4 – Generating binary signal …")
        df["signal"] = compute_signal(df["close"], df["rolling_mean"])

        valid_signal = df["signal"].dropna()
        rows_processed = len(valid_signal)
        signal_rate = float(valid_signal.mean())

        logger.info(f"  Rows with signal : {rows_processed:,}")
        logger.info(f"  Signal rate      : {signal_rate:.6f}")
        logger.debug(f"  Signal value counts:\n{valid_signal.value_counts().to_dict()}")

        # ------------------------------------------------------------------ #
        # Timing
        # ------------------------------------------------------------------ #
        latency_ms = round((time.perf_counter() - t_start) * 1000)

        # ------------------------------------------------------------------ #
        # Write success metrics
        # ------------------------------------------------------------------ #
        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }
        write_metrics(args.output, metrics)

        logger.info("-" * 60)
        logger.info("Metrics summary:")
        for k, v in metrics.items():
            logger.info(f"  {k:<18}: {v}")
        logger.info("-" * 60)
        logger.info(f"Metrics written to: {args.output}")
        logger.info(f"Job END – status=success  latency={latency_ms} ms")

        # Print final JSON to stdout (Docker requirement)
        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:  # noqa: BLE001
        latency_ms = round((time.perf_counter() - t_start) * 1000)
        error_message = str(exc)

        logger.error(f"Job FAILED: {error_message}", exc_info=True)

        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": error_message,
        }
        try:
            write_metrics(args.output, error_metrics)
            logger.error(f"Error metrics written to: {args.output}")
        except Exception as write_exc:  # noqa: BLE001
            logger.error(f"Could not write error metrics: {write_exc}")

        print(json.dumps(error_metrics, indent=2))
        return 1


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps batch job: rolling-mean signal pipeline."
    )
    parser.add_argument("--input", required=True, help="Path to input OHLCV CSV file.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--output", required=True, help="Path for output metrics JSON.")
    parser.add_argument("--log-file", required=True, help="Path for output log file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_pipeline(args))
