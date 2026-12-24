"""Seeded synthetic dataset generator with controlled messy corruptions for evals.

Generates paired clean ground-truth and corrupted Parquet tables plus a JSON manifest
describing every injected corruption class:
- ambiguous DD/MM/YYYY vs MM/DD/YYYY date strings
- sentinel strings and numbers ("N/A", "-", 999, -999)
- mixed dtypes in numeric columns ("1,200", "$45.50", "error")
- duplicate primary keys
- leading/trailing whitespace and mixed-case category literals
- NULL-heavy join/aggregation trap columns
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

DatasetKey = Literal["orders", "events", "measurements"]
DateFormatMode = Literal["DMY", "MDY", "mixed"]

DEFAULT_SEEDS: tuple[int, ...] = (42, 101, 2026)
DEFAULT_OUTPUT_DIR = Path("evals/data")

STRING_SENTINELS: tuple[str, ...] = ("N/A", "-")
NUMERIC_SENTINELS: tuple[float, ...] = (999.0, -999.0)
MIXED_NUMERIC_TOKENS: tuple[str, ...] = ("1,200", "$45.50", "error", "N/A", "-")

DATASET_SPECS: dict[DatasetKey, dict[str, Any]] = {
    "orders": {
        "pk": "order_id",
        "join_key": "customer_id",
        "n_rows": 120,
        "n_duplicates": 8,
        "date_col": "order_date",
        "date_format_mode": "DMY",
    },
    "events": {
        "pk": "event_id",
        "join_key": "account_id",
        "n_rows": 150,
        "n_duplicates": 10,
        "date_col": "signup_date",
        "date_format_mode": "MDY",
    },
    "measurements": {
        "pk": "record_id",
        "join_key": "subject_id",
        "n_rows": 100,
        "n_duplicates": 6,
        "date_col": "measured_date",
        "date_format_mode": "mixed",
    },
}


@dataclass(frozen=True)
class GeneratedDataset:
    """Paths and exact corruption counts for a generated dataset pair."""

    dataset_key: DatasetKey
    seed: int
    primary_key: str
    join_key: str
    date_column: str
    date_format_mode: DateFormatMode
    clean_path: str
    corrupted_path: str
    manifest_path: str
    clean_row_count: int
    corrupted_row_count: int
    duplicate_key_count: int
    injected_counts: dict[str, int]


def _pick_indices(rng: random.Random, population_size: int, count: int, *, exclude: set[int] | None = None) -> list[int]:
    excluded = exclude or set()
    candidates = [i for i in range(population_size) if i not in excluded]
    k = min(count, len(candidates))
    return sorted(rng.sample(candidates, k))


def _mangle_category(value: str, rng: random.Random) -> str:
    style = rng.choice(("lower", "upper", "pad_both", "pad_left_upper", "pad_right_lower"))
    if style == "lower":
        return value.lower()
    if style == "upper":
        return value.upper()
    if style == "pad_both":
        return f"  {value}  "
    if style == "pad_left_upper":
        return f" {value.upper()}"
    return f"{value.lower()} "


def _format_ambiguous_date(
    day: int,
    month: int,
    year: int,
    mode: DateFormatMode,
    rng: random.Random,
) -> str:
    if mode == "DMY":
        return f"{day:02d}/{month:02d}/{year:04d}"
    if mode == "MDY":
        return f"{month:02d}/{day:02d}/{year:04d}"
    # mixed mode intentionally swaps DMY and MDY for ambiguous day <= 12 dates
    if rng.random() < 0.5:
        return f"{day:02d}/{month:02d}/{year:04d}"
    return f"{month:02d}/{day:02d}/{year:04d}"


def _build_dates(n_rows: int, rng: random.Random, np_rng: np.random.Generator) -> list[dt.date]:
    base = dt.date(2025, 1, 1)
    dates: list[dt.date] = []
    # Guarantee a strong fraction of day <= 12 rows so DMY vs MDY ambiguity is unmistakable
    for i in range(n_rows):
        if i % 2 == 0:
            month = rng.randint(1, 12)
            day = rng.randint(1, 12)
            year = rng.choice((2025, 2026))
            dates.append(dt.date(year, month, day))
        else:
            offset = int(np_rng.integers(0, 540))
            dates.append(base + dt.timedelta(days=offset))
    return dates


def _build_clean_orders(n_rows: int, rng: random.Random, np_rng: np.random.Generator) -> pd.DataFrame:
    dates = _build_dates(n_rows, rng, np_rng)
    regions = ["North", "South", "East", "West"]
    categories = ["Electronics", "Apparel", "Home", "Grocery"]
    statuses = ["completed", "refunded", "pending"]
    qty = np_rng.integers(1, 12, size=n_rows)
    unit_price = np.round(np_rng.uniform(12.0, 250.0, size=n_rows), 2)
    discount_pct = np.round(np_rng.choice([0.0, 5.0, 10.0, 15.0, 20.0], size=n_rows), 2)
    amount = np.round(qty * unit_price * (1.0 - discount_pct / 100.0), 2)

    return pd.DataFrame(
        {
            "order_id": np.arange(1, n_rows + 1, dtype=np.int64),
            "customer_id": [f"CUST-{rng.randint(100, 139)}" for _ in range(n_rows)],
            "order_date": [d.isoformat() for d in dates],
            "region": [rng.choice(regions) for _ in range(n_rows)],
            "category": [rng.choice(categories) for _ in range(n_rows)],
            "quantity": qty.astype(np.int64),
            "unit_price": unit_price.astype(np.float64),
            "discount_pct": discount_pct.astype(np.float64),
            "amount": amount.astype(np.float64),
            "status": [rng.choice(statuses) for _ in range(n_rows)],
        }
    )


def _build_clean_events(n_rows: int, rng: random.Random, np_rng: np.random.Generator) -> pd.DataFrame:
    dates = _build_dates(n_rows, rng, np_rng)
    tiers = ["Free", "Pro", "Team", "Enterprise"]
    countries = ["US", "IN", "DE", "GB", "JP"]
    sessions = np_rng.integers(1, 80, size=n_rows)
    revenue = np.round(np_rng.uniform(0.0, 600.0, size=n_rows), 2)
    tenure_days = np_rng.integers(1, 730, size=n_rows)
    is_churned = np_rng.random(size=n_rows) < 0.22

    return pd.DataFrame(
        {
            "event_id": np.arange(1001, 1001 + n_rows, dtype=np.int64),
            "account_id": [f"ACCT-{rng.randint(200, 249)}" for _ in range(n_rows)],
            "signup_date": [d.isoformat() for d in dates],
            "plan_tier": [rng.choice(tiers) for _ in range(n_rows)],
            "country": [rng.choice(countries) for _ in range(n_rows)],
            "sessions": sessions.astype(np.int64),
            "revenue_usd": revenue.astype(np.float64),
            "tenure_days": tenure_days.astype(np.int64),
            "is_churned": is_churned.astype(bool),
        }
    )


def _build_clean_measurements(n_rows: int, rng: random.Random, np_rng: np.random.Generator) -> pd.DataFrame:
    dates = _build_dates(n_rows, rng, np_rng)
    sites = ["Lab-A", "Lab-B", "Lab-C"]
    cohorts = ["Control", "Treatment"]
    metric_a = np.round(np_rng.normal(loc=50.0, scale=12.0, size=n_rows), 3)
    metric_b = np.round(np_rng.normal(loc=100.0, scale=20.0, size=n_rows), 3)
    batch_cost = np.round(np_rng.uniform(25.0, 500.0, size=n_rows), 2)
    passed_qc = np_rng.random(size=n_rows) < 0.85

    return pd.DataFrame(
        {
            "record_id": np.arange(5001, 5001 + n_rows, dtype=np.int64),
            "subject_id": [f"SUBJ-{rng.randint(10, 39)}" for _ in range(n_rows)],
            "measured_date": [d.isoformat() for d in dates],
            "site": [rng.choice(sites) for _ in range(n_rows)],
            "cohort": [rng.choice(cohorts) for _ in range(n_rows)],
            "metric_a": metric_a.astype(np.float64),
            "metric_b": metric_b.astype(np.float64),
            "batch_cost": batch_cost.astype(np.float64),
            "passed_qc": passed_qc.astype(bool),
        }
    )


def build_clean_table(dataset_key: DatasetKey, seed: int) -> pd.DataFrame:
    """Build the clean ground-truth DataFrame for a given dataset_key and seed."""
    spec = DATASET_SPECS[dataset_key]
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    n_rows = int(spec["n_rows"])
    if dataset_key == "orders":
        return _build_clean_orders(n_rows, rng, np_rng)
    if dataset_key == "events":
        return _build_clean_events(n_rows, rng, np_rng)
    if dataset_key == "measurements":
        return _build_clean_measurements(n_rows, rng, np_rng)
    raise ValueError(f"Unsupported dataset_key: {dataset_key}")


def inject_corruptions(
    clean_df: pd.DataFrame,
    dataset_key: DatasetKey,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Inject deterministic messy corruptions into a copy of `clean_df`."""
    spec = DATASET_SPECS[dataset_key]
    rng = random.Random(seed + 10_000)
    df = clean_df.copy(deep=True)
    n_rows = len(df)
    date_col = str(spec["date_col"])
    date_mode: DateFormatMode = spec["date_format_mode"]
    join_key = str(spec["join_key"])
    n_duplicates = int(spec["n_duplicates"])

    counts: dict[str, int] = {
        "ambiguous_dates": 0,
        "string_sentinels": 0,
        "numeric_sentinels": 0,
        "mixed_numeric_strings": 0,
        "whitespace_case_categories": 0,
        "null_join_keys": 0,
        "null_metric_cells": 0,
        "duplicate_keys": 0,
    }

    # 1. Ambiguous DD/MM/YYYY vs MM/DD/YYYY dates (plus a couple of string sentinels)
    parsed_dates = [dt.date.fromisoformat(s) for s in df[date_col].tolist()]
    new_dates: list[str] = []
    for d in parsed_dates:
        new_dates.append(_format_ambiguous_date(d.day, d.month, d.year, date_mode, rng))
        if d.day <= 12 and d.month <= 12:
            counts["ambiguous_dates"] += 1
    for idx in _pick_indices(rng, n_rows, max(4, n_rows // 25)):
        new_dates[idx] = rng.choice(STRING_SENTINELS)
        counts["string_sentinels"] += 1
    df[date_col] = pd.Series(new_dates, dtype="string")

    # 2. Category whitespace/case noise + string sentinels
    if dataset_key == "orders":
        cat_cols = ["region", "category", "status"]
        mixed_num_cols = ["amount", "unit_price"]
        sentinel_num_col = "discount_pct"
        null_metric_col = "quantity"
    elif dataset_key == "events":
        cat_cols = ["plan_tier", "country"]
        mixed_num_cols = ["revenue_usd", "sessions"]
        sentinel_num_col = "tenure_days"
        null_metric_col = "sessions"
    else:
        cat_cols = ["site", "cohort"]
        mixed_num_cols = ["batch_cost", "metric_a"]
        sentinel_num_col = "metric_b"
        null_metric_col = "metric_a"

    for col in cat_cols:
        series = df[col].astype("object").tolist()
        noisy_idx = _pick_indices(rng, n_rows, max(8, n_rows // 5))
        for idx in noisy_idx:
            series[idx] = _mangle_category(str(series[idx]), rng)
            counts["whitespace_case_categories"] += 1
        sent_idx = _pick_indices(rng, n_rows, max(3, n_rows // 30), exclude=set(noisy_idx))
        for idx in sent_idx:
            series[idx] = rng.choice(STRING_SENTINELS)
            counts["string_sentinels"] += 1
        df[col] = pd.Series(series, dtype="string")

    # 3. Numeric sentinels (999 / -999) + NULL-heavy metric trap
    num_sent_series = df[sentinel_num_col].astype("float64").tolist()
    sent_num_idx = _pick_indices(rng, n_rows, max(6, n_rows // 15))
    for idx in sent_num_idx:
        num_sent_series[idx] = rng.choice(NUMERIC_SENTINELS)
        counts["numeric_sentinels"] += 1
    null_num_idx = _pick_indices(rng, n_rows, max(8, n_rows // 10), exclude=set(sent_num_idx))
    for idx in null_num_idx:
        num_sent_series[idx] = float("nan")
        counts["null_metric_cells"] += 1
    df[sentinel_num_col] = pd.Series(num_sent_series, dtype="float64")

    # 4. Mixed dtypes in numeric columns ("1,200", "$45.50", "error", "N/A", "-")
    for col in mixed_num_cols:
        raw_vals = [str(v) for v in df[col].tolist()]
        chosen = _pick_indices(rng, n_rows, max(6, n_rows // 12))
        for pos, idx in enumerate(chosen):
            token = MIXED_NUMERIC_TOKENS[pos % len(MIXED_NUMERIC_TOKENS)]
            raw_vals[idx] = token
            if token in STRING_SENTINELS:
                counts["string_sentinels"] += 1
            else:
                counts["mixed_numeric_strings"] += 1
        if col == null_metric_col:
            extra_nulls = _pick_indices(rng, n_rows, max(4, n_rows // 20), exclude=set(chosen))
            for idx in extra_nulls:
                raw_vals[idx] = None  # type: ignore[assignment]
                counts["null_metric_cells"] += 1
        df[col] = pd.Series(raw_vals, dtype="string")

    # 5. NULL-heavy join/aggregation trap column (~25% missing/sentinel)
    join_vals: list[str | None] = df[join_key].astype("object").tolist()
    join_null_idx = _pick_indices(rng, n_rows, max(12, n_rows // 4))
    for pos, idx in enumerate(join_null_idx):
        if pos % 5 == 0:
            join_vals[idx] = rng.choice(STRING_SENTINELS)
            counts["string_sentinels"] += 1
        else:
            join_vals[idx] = None
            counts["null_join_keys"] += 1
    df[join_key] = pd.Series(join_vals, dtype="string")

    # 6. Duplicate primary keys (mix of exact duplicates and mutated duplicates)
    dup_source_idx = _pick_indices(rng, n_rows, n_duplicates)
    dup_rows = df.iloc[dup_source_idx].copy(deep=True)
    # Slightly perturb half of the duplicate rows so naive drop_duplicates() won't collapse them
    half = max(1, len(dup_rows) // 2)
    dup_rows.iloc[:half, dup_rows.columns.get_loc(cat_cols[0])] = "  DUPLICATE_CONFLICT  "
    df = pd.concat([df, dup_rows], ignore_index=True)
    counts["duplicate_keys"] = len(dup_rows)

    return df, counts


def generate_dataset(
    dataset_key: DatasetKey,
    *,
    seed: int = 42,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> GeneratedDataset:
    """Generate and write clean + corrupted Parquet tables and a JSON manifest."""
    if dataset_key not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset_key '{dataset_key}'. Expected one of {sorted(DATASET_SPECS)}")
    spec = DATASET_SPECS[dataset_key]
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    clean_df = build_clean_table(dataset_key, seed)
    corrupted_df, injected_counts = inject_corruptions(clean_df, dataset_key, seed)

    clean_path = out_root / f"{dataset_key}_seed{seed}_clean.parquet"
    corrupted_path = out_root / f"{dataset_key}_seed{seed}_corrupted.parquet"
    manifest_path = out_root / f"{dataset_key}_seed{seed}_manifest.json"

    clean_df.to_parquet(clean_path, index=False)
    corrupted_df.to_parquet(corrupted_path, index=False)

    result = GeneratedDataset(
        dataset_key=dataset_key,
        seed=seed,
        primary_key=str(spec["pk"]),
        join_key=str(spec["join_key"]),
        date_column=str(spec["date_col"]),
        date_format_mode=spec["date_format_mode"],
        clean_path=str(clean_path),
        corrupted_path=str(corrupted_path),
        manifest_path=str(manifest_path),
        clean_row_count=len(clean_df),
        corrupted_row_count=len(corrupted_df),
        duplicate_key_count=injected_counts["duplicate_keys"],
        injected_counts=injected_counts,
    )
    manifest_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return result


def generate_all(
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> list[GeneratedDataset]:
    """Generate all dataset keys across the requested seeds."""
    results: list[GeneratedDataset] = []
    for dataset_key in DATASET_SPECS:
        for seed in seeds:
            results.append(generate_dataset(dataset_key, seed=seed, output_dir=output_dir))
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate seeded clean + corrupted Parquet eval datasets."
    )
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", *sorted(DATASET_SPECS.keys())],
        help="Dataset key to generate (default: all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Generate a single seed; omit to generate default seeds (42, 101, 2026).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for generated Parquet files and manifests.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    seeds = (args.seed,) if args.seed is not None else DEFAULT_SEEDS
    keys: tuple[DatasetKey, ...] = (
        tuple(DATASET_SPECS.keys()) if args.dataset == "all" else (args.dataset,)  # type: ignore[assignment]
    )
    generated = [
        asdict(generate_dataset(k, seed=s, output_dir=args.output_dir))
        for k in keys
        for s in seeds
    ]
    print(json.dumps(generated, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
