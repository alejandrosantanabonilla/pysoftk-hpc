from __future__ import annotations

from contextlib import nullcontext
from itertools import islice
import os
from pathlib import Path
import platform
import signal
import threading
import time
from typing import Any

from dask.distributed import Client, LocalCluster, as_completed
import yaml

from pysoftk_hpc.inputs import build_tasks_from_config
from pysoftk_hpc.storage import ParquetShardSink, build_record, load_completed_ids
from pysoftk_hpc.workflows.worker import execute_task


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML campaign configuration file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Campaign config not found: '{config_path}'")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML campaign config in '{config_path}'.")
    return data


def _pin_worker_gpu_via_mpi(gpus_per_node: int | None) -> None:
    """Assign 1 GPU per Dask-MPI worker rank on each node without Slurm env vars.

    Rank 0 (scheduler) and Rank 1 (client) are excluded so worker ranks >= 2
    map cleanly onto local GPUs 0..K-1.
    """
    if not gpus_per_node or gpus_per_node < 1:
        return

    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    global_rank = comm.Get_rank()
    is_worker = global_rank >= 2

    role_comm = comm.Split(color=1 if is_worker else 0, key=global_rank)
    node_worker_comm = role_comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        if is_worker:
            local_worker_idx = node_worker_comm.Get_rank()
            existing = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            if existing and existing.lower() != "nodevfiles":
                gpu_pool = [g.strip() for g in existing.split(",") if g.strip()]
            else:
                gpu_pool = [str(i) for i in range(int(gpus_per_node))]
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_pool[local_worker_idx % len(gpu_pool)]
    finally:
        node_worker_comm.Free()
        role_comm.Free()


def init_mpi(
    nthreads: int = 1,
    interface: str | None = None,
    protocol: str | None = None,
    local_directory: str | None = None,
    memory_limit: str | int | float | None = "auto",
    nanny: bool = False,
    dashboard: bool = False,
    dashboard_address: str = ":8787",
    worker_class: str = "distributed.Worker",
    worker_options: dict[str, Any] | None = None,
    gpus_per_node: int | None = None,
) -> None:
    """Initialize Dask-MPI directly via MPI (works locally and across cluster nodes).

    Must be called BEFORE scanning inputs or building task lists.
    Requires at least 3 MPI ranks: Rank 0 = Scheduler, Rank 1 = Client, Ranks >= 2 = Workers.
    """
    try:
        import dask_mpi as dm
    except ImportError as exc:
        raise ImportError(
            "dask-mpi is not installed. Install with `pip install 'pysoftk-hpc[mpi]'`."
        ) from exc

    # Pin 1 GPU per worker rank when using standard distributed.Worker (e.g., GPU4PySCF / OpenMM CUDA).
    # Skip when using dask_cuda.CUDAWorker, which manages GPU assignment itself.
    if gpus_per_node and "CUDAWorker" not in str(worker_class):
        _pin_worker_gpu_via_mpi(gpus_per_node)

    kwargs: dict[str, Any] = {
        "nthreads": int(nthreads),
        "nanny": bool(nanny),
        "dashboard": bool(dashboard),
        "dashboard_address": str(dashboard_address),
        "worker_class": str(worker_class),
    }
    if interface:
        kwargs["interface"] = str(interface)
    if protocol:
        kwargs["protocol"] = str(protocol)
    if local_directory:
        kwargs["local_directory"] = str(local_directory)
    elif os.environ.get("PYSOFTK_HPC_SCRATCH"):
        kwargs["local_directory"] = os.environ["PYSOFTK_HPC_SCRATCH"]
    elif os.environ.get("TMPDIR"):
        kwargs["local_directory"] = os.environ["TMPDIR"]
    if memory_limit is not None:
        kwargs["memory_limit"] = memory_limit
    if worker_options:
        kwargs["worker_options"] = dict(worker_options)

    dm.initialize(**kwargs)


def _worker_crash_record(task: dict[str, Any], exc: BaseException) -> dict[str, Any]:
    """Synthesize a schema-valid failure record when a Dask worker dies unexpectedly."""
    primary_cfg = task.get("primary") or {}
    pre_cfg = task.get("pre_relax") or {}
    return build_record(
        mol_id=str(task.get("mol_id", "unknown")),
        smiles=task.get("smiles"),
        status="failed",
        engine=str(primary_cfg.get("engine", "unknown")),
        pre_relax_engine=str(pre_cfg["engine"]) if pre_cfg.get("engine") else None,
        node=platform.node() or "unknown",
        error=f"DaskWorkerError ({type(exc).__name__}): {exc}",
    )


def run_campaign(
    tasks: list[dict[str, Any]],
    output_dir: str | Path,
    backend: str = "local",
    n_workers: int = 2,
    threads_per_worker: int = 1,
    processes: bool = True,
    max_in_flight: int = 1000,
    shard_size: int = 500,
    compression_level: int = 3,
    resume: bool = True,
    retry_failed: bool = True,
    task_retries: int = 0,
    log_every: int = 100,
    mpi_already_initialized: bool = False,
    mpi_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a streaming, checkpointed database generation campaign on LocalCluster or Dask-MPI."""
    backend_norm = backend.lower().strip()
    if backend_norm not in {"local", "mpi"}:
        raise ValueError(f"Unsupported execution backend '{backend}'. Choose 'local' or 'mpi'.")
    if max_in_flight < 1:
        raise ValueError("max_in_flight must be >= 1.")

    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resume checkpointing (reads only mol_id & status columns)
    done_ids: set[str] = set()
    if resume:
        done_ids = load_completed_ids(out_dir, include_failed=not retry_failed)

    pending = [t for t in tasks if str(t.get("mol_id")) not in done_ids]
    skipped = len(tasks) - len(pending)

    print(
        f"[pysoftk-hpc] Backend={backend_norm} | Total={len(tasks)} | "
        f"Skipped={skipped} | Pending={len(pending)}"
    )

    if not pending:
        return {
            "total_tasks": len(tasks),
            "skipped_completed": skipped,
            "submitted": 0,
            "ok": 0,
            "failed": 0,
            "interrupted": False,
            "wall_s": round(time.perf_counter() - t0, 3),
            "output_dir": str(out_dir),
        }

    if backend_norm == "mpi" and not mpi_already_initialized:
        init_mpi(**(mpi_kwargs or {}))

    stop_event = threading.Event()
    prev_handlers: dict[int, Any] = {}
    is_main_thread = threading.current_thread() is threading.main_thread()

    if is_main_thread:
        def _handle_stop(signum, _frame):
            print(f"[pysoftk-hpc] Signal {signum} received; flushing completed records and exiting...")
            stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                prev_handlers[sig] = signal.signal(sig, _handle_stop)
            except (ValueError, OSError):
                pass

    n_ok = 0
    n_failed = 0
    submitted = 0
    completed = 0

    cluster_ctx = (
        LocalCluster(
            n_workers=int(n_workers),
            threads_per_worker=int(threads_per_worker),
            processes=bool(processes),
            dashboard_address=None,
        )
        if backend_norm == "local"
        else nullcontext(None)
    )

    try:
        with cluster_ctx as cluster:
            client_ctx = Client(cluster) if cluster is not None else Client()
            with client_ctx as client, ParquetShardSink(
                out_dir,
                shard_size=shard_size,
                compression_level=compression_level,
            ) as sink:
                task_iter = iter(pending)
                future_to_task: dict[Any, dict[str, Any]] = {}

                for task in islice(task_iter, int(max_in_flight)):
                    fut = client.submit(
                        execute_task,
                        task,
                        pure=False,
                        retries=int(task_retries),
                    )
                    future_to_task[fut] = task
                    submitted += 1

                ac = as_completed(list(future_to_task))

                for future in ac:
                    task = future_to_task.pop(future)
                    try:
                        record = future.result()
                    except Exception as exc:
                        record = _worker_crash_record(task, exc)
                    finally:
                        future.release()

                    if record.get("status") == "ok":
                        n_ok += 1
                    else:
                        n_failed += 1
                    completed += 1

                    sink.add(record)

                    if log_every > 0 and (completed % log_every == 0 or completed == len(pending)):
                        elapsed = time.perf_counter() - t0
                        rate = completed / elapsed if elapsed > 0 else 0.0
                        print(
                            f"[pysoftk-hpc] Progress: {completed}/{len(pending)} "
                            f"(ok={n_ok}, failed={n_failed}, {rate:.2f} mol/s)"
                        )

                    if stop_event.is_set():
                        if future_to_task:
                            client.cancel(list(future_to_task), force=False)
                        break

                    try:
                        next_task = next(task_iter)
                    except StopIteration:
                        continue

                    next_fut = client.submit(
                        execute_task,
                        next_task,
                        pure=False,
                        retries=int(task_retries),
                    )
                    future_to_task[next_fut] = next_task
                    ac.add(next_fut)
                    submitted += 1
    finally:
        if is_main_thread:
            for sig, handler in prev_handlers.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass

    wall_s = round(time.perf_counter() - t0, 3)
    summary = {
        "total_tasks": len(tasks),
        "skipped_completed": skipped,
        "submitted": submitted,
        "ok": n_ok,
        "failed": n_failed,
        "interrupted": stop_event.is_set(),
        "wall_s": wall_s,
        "output_dir": str(out_dir),
    }
    print(
        f"[pysoftk-hpc] Done in {wall_s:.2f}s | ok={n_ok} | failed={n_failed} | "
        f"skipped={skipped} | output='{out_dir}'"
    )
    return summary


def run_from_config(
    config_path: str | Path,
    backend_override: str | None = None,
    n_workers_override: int | None = None,
    resume_override: bool | None = None,
    output_dir_override: str | Path | None = None,
) -> dict[str, Any]:
    """Load a YAML campaign config, initialize Dask-MPI first if requested, and run."""
    config = load_config(config_path)
    exec_cfg = dict(config.get("execution") or {})

    backend = str(backend_override or exec_cfg.get("backend", "mpi")).lower().strip()
    mpi_already_initialized = False

    # Initialize Dask-MPI BEFORE scanning input files, CSVs, or Parquet shards.
    if backend == "mpi":
        init_mpi(
            nthreads=int(exec_cfg.get("threads_per_worker", 1)),
            interface=exec_cfg.get("interface"),
            protocol=exec_cfg.get("protocol"),
            local_directory=exec_cfg.get("local_directory"),
            memory_limit=exec_cfg.get("memory_limit", "auto"),
            nanny=bool(exec_cfg.get("nanny", False)),
            dashboard=bool(exec_cfg.get("dashboard", False)),
            dashboard_address=str(exec_cfg.get("dashboard_address", ":8787")),
            worker_class=str(exec_cfg.get("worker_class", "distributed.Worker")),
            worker_options=exec_cfg.get("worker_options"),
            gpus_per_node=exec_cfg.get("gpus_per_node"),
        )
        mpi_already_initialized = True

    tasks = build_tasks_from_config(config)
    output_dir = output_dir_override or config.get("output_dir", "./results_db")
    n_workers = int(n_workers_override or exec_cfg.get("n_workers", 2))
    resume = bool(exec_cfg.get("resume", True) if resume_override is None else resume_override)

    return run_campaign(
        tasks=tasks,
        output_dir=output_dir,
        backend=backend,
        n_workers=n_workers,
        threads_per_worker=int(exec_cfg.get("threads_per_worker", 1)),
        processes=bool(exec_cfg.get("processes", True)),
        max_in_flight=int(exec_cfg.get("max_in_flight", 1000)),
        shard_size=int(exec_cfg.get("shard_size", 500)),
        compression_level=int(exec_cfg.get("compression_level", 3)),
        resume=resume,
        retry_failed=bool(exec_cfg.get("retry_failed", True)),
        task_retries=int(exec_cfg.get("task_retries", 0)),
        log_every=int(exec_cfg.get("log_every", 100)),
        mpi_already_initialized=mpi_already_initialized,
    )
