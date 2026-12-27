from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

import pyarrow.dataset as ds

from pysoftk_hpc.storage import (
    compact_shards,
    export_to_sdf,
    export_to_xyz,
    summarize_database,
)
from pysoftk_hpc.workflows import run_from_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pysoftk-hpc",
        description="Exascale Dask-MPI database generation and management for PySoftK 2.0+.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- run ---
    p_run = subparsers.add_parser("run", help="Launch a campaign from a YAML configuration file.")
    p_run.add_argument("-c", "--config", required=True, help="Path to YAML campaign config.")
    p_run.add_argument(
        "--backend",
        choices=["local", "mpi"],
        default=None,
        help="Override execution.backend from config.",
    )
    p_run.add_argument(
        "--n-workers",
        type=int,
        default=None,
        help="Override execution.n_workers (local backend only).",
    )
    p_run.add_argument(
        "--output-dir",
        default=None,
        help="Override output_dir from config.",
    )
    p_run.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing shards and re-run all tasks.",
    )

    # --- status ---
    p_status = subparsers.add_parser("status", help="Inspect shard count, success/failure totals, and size.")
    p_status.add_argument("db_dir", help="Path to Parquet shard directory.")

    # --- compact ---
    p_compact = subparsers.add_parser(
        "compact", help="Merge small checkpoint shards into larger deduplicated shards."
    )
    p_compact.add_argument("input_dir", help="Source directory with raw checkpoint shards.")
    p_compact.add_argument("output_dir", help="Destination directory for compacted shards.")
    p_compact.add_argument(
        "--rows-per-shard",
        type=int,
        default=10_000,
        help="Target rows per output shard (default: 10000).",
    )
    p_compact.add_argument(
        "--compression-level",
        type=int,
        default=5,
        help="Zstd compression level (default: 5).",
    )
    p_compact.add_argument(
        "--no-deduplicate",
        action="store_true",
        help="Keep duplicate mol_id rows instead of collapsing retries.",
    )

    # --- export ---
    p_export = subparsers.add_parser(
        "export", help="Stream filtered molecules from Parquet shards into XYZ/ExtXYZ or SDF."
    )
    p_export.add_argument("db_dir", help="Path to Parquet shard directory.")
    p_export.add_argument("-o", "--out", required=True, help="Output file path (.xyz or .sdf).")
    p_export.add_argument(
        "--format",
        choices=["extxyz", "xyz", "sdf"],
        default="extxyz",
        help="Output geometry format (default: extxyz).",
    )
    p_export.add_argument(
        "--max-energy",
        type=float,
        default=None,
        help="Optional upper bound on energy_ev.",
    )
    p_export.add_argument(
        "--engine",
        default=None,
        help="Optional filter by engine name.",
    )
    p_export.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of structures to export.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        summary = run_from_config(
            config_path=args.config,
            backend_override=args.backend,
            n_workers_override=args.n_workers,
            resume_override=False if args.no_resume else None,
            output_dir_override=args.output_dir,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "status":
        stats = summarize_database(args.db_dir)
        print(json.dumps(stats, indent=2))
        return 0

    if args.command == "compact":
        shards = compact_shards(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            rows_per_shard=args.rows_per_shard,
            compression_level=args.compression_level,
            deduplicate=not args.no_deduplicate,
        )
        print(
            json.dumps(
                {
                    "input_dir": args.input_dir,
                    "output_dir": args.output_dir,
                    "shards_written": len(shards),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "export":
        expr = None
        if args.max_energy is not None:
            expr = ds.field("energy_ev") <= float(args.max_energy)
        if args.engine is not None:
            eng_expr = ds.field("engine") == str(args.engine)
            expr = eng_expr if expr is None else (expr & eng_expr)

        if args.format == "sdf":
            count = export_to_sdf(args.db_dir, args.out, filter_expr=expr, limit=args.limit)
        else:
            count = export_to_xyz(
                args.db_dir,
                args.out,
                filter_expr=expr,
                limit=args.limit,
                extxyz=(args.format == "extxyz"),
            )
        print(json.dumps({"exported": count, "output": args.out, "format": args.format}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
