from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .schema import GEOMETRY_SCHEMA, build_record

DICTIONARY_COLUMNS = ["status", "engine", "pre_relax_engine", "method", "basis", "node"]


def _atomic_write_parquet(table: pa.Table, target_path: Path, compression_level: int = 3) -> None:
    """Write a Parquet file atomically so mid-write Slurm kills never corrupt a shard."""
    tmp_path = target_path.with_suffix(".parquet.tmp")
    pq.write_table(
        table,
        tmp_path,
        compression="zstd",
        compression_level=compression_level,
        use_dictionary=DICTIONARY_COLUMNS,
    )
    os.replace(tmp_path, target_path)


def load_completed_ids(output_dir: str | Path, include_failed: bool = False) -> set[str]:
    """Scan existing shards and return completed mol_ids without reading coordinates."""
    out_dir = Path(output_dir)
    if not out_dir.exists():
        return set()

    done: set[str] = set()
    for shard in sorted(out_dir.glob("shard_*.parquet")):
        table = pq.read_table(shard, columns=["mol_id", "status"])
        for mid, status in zip(table["mol_id"].to_pylist(), table["status"].to_pylist()):
            if mid is not None and (include_failed or status == "ok"):
                done.add(mid)
    return done


class ParquetShardSink:
    """Buffered, restart-safe Parquet shard writer executed on Rank 0."""

    def __init__(
        self,
        output_dir: str | Path,
        shard_size: int = 500,
        compression_level: int = 3,
    ):
        if shard_size < 1:
            raise ValueError("shard_size must be >= 1.")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = int(shard_size)
        self.compression_level = int(compression_level)

        self._buffer: list[dict[str, Any]] = []
        self._shard_idx = self._next_shard_index()
        self.written_rows = 0

    def _next_shard_index(self) -> int:
        existing = sorted(self.output_dir.glob("shard_*.parquet"))
        if not existing:
            return 0
        last_num = int(existing[-1].stem.split("_")[-1])
        return last_num + 1

    def add(self, record: dict[str, Any]) -> Path | None:
        """Append a record and flush automatically when the shard buffer fills."""
        self._buffer.append(build_record(**record))
        if len(self._buffer) >= self.shard_size:
            return self.flush()
        return None

    def flush(self) -> Path | None:
        """Write buffered records to the next numbered Parquet shard."""
        if not self._buffer:
            return None

        shard_path = self.output_dir / f"shard_{self._shard_idx:05d}.parquet"
        table = pa.Table.from_pylist(self._buffer, schema=GEOMETRY_SCHEMA)
        _atomic_write_parquet(table, shard_path, compression_level=self.compression_level)

        self.written_rows += len(self._buffer)
        self._shard_idx += 1
        self._buffer.clear()
        return shard_path

    def __enter__(self) -> "ParquetShardSink":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.flush()


def compact_shards(
    input_dir: str | Path,
    output_dir: str | Path,
    rows_per_shard: int = 10_000,
    compression_level: int = 5,
    deduplicate: bool = True,
) -> list[Path]:
    """Merge small checkpoint shards into larger production shards.

    When `deduplicate=True`, duplicate `mol_id` rows (e.g., from retried failed jobs)
    are collapsed without deserializing coordinates, keeping the latest 'ok' record.
    """
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    if in_dir.resolve() == out_dir.resolve():
        raise ValueError("output_dir must be a different directory than input_dir.")

    shards = sorted(in_dir.glob("shard_*.parquet"))
    if not shards:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    combined = pa.concat_tables([pq.read_table(s, schema=GEOMETRY_SCHEMA) for s in shards])

    if deduplicate and combined.num_rows > 0:
        mol_ids = combined["mol_id"].to_pylist()
        statuses = combined["status"].to_pylist()
        best_idx: dict[str, tuple[int, bool]] = {}
        for idx, (mid, status) in enumerate(zip(mol_ids, statuses)):
            is_ok = status == "ok"
            prev = best_idx.get(mid)
            if prev is None or is_ok or not prev[1]:
                best_idx[mid] = (idx, is_ok)
        keep_indices = sorted(idx for idx, _ in best_idx.values())
        combined = combined.take(keep_indices)

    written: list[Path] = []
    for idx, start in enumerate(range(0, combined.num_rows, rows_per_shard)):
        chunk = combined.slice(start, rows_per_shard)
        target = out_dir / f"shard_{idx:05d}.parquet"
        _atomic_write_parquet(chunk, target, compression_level=compression_level)
        written.append(target)

    return written
