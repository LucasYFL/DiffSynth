#!/usr/bin/env python3
"""Resume a frozen FineBio exact-PTS extraction with parallel clip workers.

This companion intentionally does not replace or modify the extractor pinned by
``EXTRACTION_RUN.json``.  Each worker imports that exact implementation and
calls its ``extract_one`` function for one unique frozen plan row.  After every
row has a valid receipt, the pinned extractor performs its normal canonical,
plan-order verification pass and writes ``FULL_EXTRACTION.json``.

The process pool only materializes and verifies clips.  It never authorizes or
launches training.
"""

from __future__ import annotations

import argparse
import importlib.util
import multiprocessing
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable


CORE_EXTRACTOR_PATH = Path(__file__).with_name(
    "extract_finebio_atomic_phase_wan22_step2_exact_pts.py"
)
PARALLEL_RUN_DIRECTORY = ".parallel_materialization_runs"
MAX_CLIP_WORKERS = 8


def load_core_extractor():
    module_name = "_finebio_step2_exact_pts_pinned_extractor"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, CORE_EXTRACTOR_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import pinned extractor: {CORE_EXTRACTOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


CORE = load_core_extractor()


def clip_worker_count(value: str) -> int:
    try:
        workers = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("workers must be an integer") from error
    if not 1 <= workers <= MAX_CLIP_WORKERS:
        raise argparse.ArgumentTypeError(
            f"workers must be between 1 and {MAX_CLIP_WORKERS}"
        )
    return workers


def validate_bound_extraction_run(
    *,
    output_root: Path,
    profile_sha256: str,
    plan_root: Path,
    plan_path: Path,
    rows_path: Path,
    ffmpeg: Path,
    ffprobe: Path,
) -> tuple[dict[str, Any], Path]:
    run_path = output_root / "EXTRACTION_RUN.json"
    if not run_path.is_file():
        raise FileNotFoundError(
            "Parallel materialization is resume-only and requires the pinned "
            f"extraction run: {run_path}"
        )
    run = CORE.load_json(run_path)
    core_path = CORE_EXTRACTOR_PATH.resolve()
    expected = {
        "schema_version": CORE.EXTRACTION_SCHEMA_VERSION,
        "extraction_policy_version": CORE.EXTRACTION_POLICY_VERSION,
        "profile_id": output_root.name,
        "profile_sha256": profile_sha256,
        "plan_root": str(plan_root),
        "plan_manifest_sha256": CORE.sha256_file(plan_path),
        "plan_jsonl_sha256": CORE.sha256_file(rows_path),
        "extractor_script": str(core_path),
        "extractor_script_sha256": CORE.sha256_file(core_path),
        "ffmpeg_path": str(ffmpeg),
        "ffmpeg_sha256": CORE.sha256_file(ffmpeg),
        "ffprobe_path": str(ffprobe),
        "ffprobe_sha256": CORE.sha256_file(ffprobe),
        "training_authorized": False,
    }
    CORE.require_exact_contract(run, expected, "EXTRACTION_RUN")
    frozen_profile = output_root / "EXTRACTION_PROFILE.json"
    if not frozen_profile.is_file():
        raise FileNotFoundError(frozen_profile)
    if CORE.sha256_file(frozen_profile) != profile_sha256:
        raise ValueError("Frozen EXTRACTION_PROFILE.json hash mismatch")
    return run, run_path


def parallel_record(
    *,
    workers: int,
    output_root: Path,
    profile_sha256: str,
    plan_path: Path,
    rows_path: Path,
    extraction_run_path: Path,
) -> tuple[dict[str, Any], Path]:
    scheduler_path = Path(__file__).resolve()
    scheduler_sha256 = CORE.sha256_file(scheduler_path)
    record = {
        "schema_version": 1,
        "mode": "bounded_process_pool_resume_then_pinned_canonical_finalization",
        "clip_workers": workers,
        "max_in_flight_clips": workers,
        "multiprocessing_start_method": "fork",
        "output_root": str(output_root),
        "profile_sha256": profile_sha256,
        "plan_manifest_sha256": CORE.sha256_file(plan_path),
        "plan_jsonl_sha256": CORE.sha256_file(rows_path),
        "extraction_run_sha256": CORE.sha256_file(extraction_run_path),
        "core_extractor_path": str(CORE_EXTRACTOR_PATH.resolve()),
        "core_extractor_sha256": CORE.sha256_file(CORE_EXTRACTOR_PATH),
        "scheduler_script": str(scheduler_path),
        "scheduler_script_sha256": scheduler_sha256,
        "receipt_is_only_clip_completion_marker": True,
        "canonical_finalization_uses_pinned_extractor": True,
        "training_authorized": False,
    }
    record_path = (
        output_root
        / PARALLEL_RUN_DIRECTORY
        / f"{scheduler_sha256[:16]}-workers{workers}.json"
    )
    return record, record_path


def _extract_indexed(
    index: int,
    row: dict[str, Any],
    worker_config: dict[str, Any],
) -> tuple[int, str]:
    materialized = CORE.extract_one(row=row, **worker_config)
    clip_id = str(row["clip_id"])
    if str(materialized.get("clip_id")) != clip_id:
        raise ValueError(f"{clip_id}: worker returned the wrong materialized row")
    return index, clip_id


def parallel_materialize(
    *,
    rows: list[dict[str, Any]],
    worker_config: dict[str, Any],
    workers: int,
    executor_factory: Callable[..., Any] = ProcessPoolExecutor,
    wait_for_futures: Callable[..., Any] = wait,
    mp_context: Any | None = None,
) -> list[str]:
    """Verify/materialize rows concurrently and return IDs in frozen plan order."""

    if not 1 <= workers <= MAX_CLIP_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_CLIP_WORKERS}")
    if not rows:
        return []
    if mp_context is None:
        mp_context = multiprocessing.get_context("fork")

    verified: list[str | None] = [None] * len(rows)
    next_index = 0
    completed = 0
    executor = executor_factory(max_workers=workers, mp_context=mp_context)
    pending: dict[Any, int] = {}

    def submit_one(index: int) -> None:
        future = executor.submit(_extract_indexed, index, rows[index], worker_config)
        pending[future] = index

    try:
        while next_index < min(workers, len(rows)):
            submit_one(next_index)
            next_index += 1

        while pending:
            done, _ = wait_for_futures(
                tuple(pending),
                return_when=FIRST_COMPLETED,
            )
            completed_batch: list[tuple[int, str]] = []
            for future in done:
                index = pending.pop(future)
                clip_id = str(rows[index]["clip_id"])
                try:
                    result_index, result_clip_id = future.result()
                except BaseException as error:
                    for queued in pending:
                        queued.cancel()
                    raise RuntimeError(
                        f"Parallel clip worker failed at plan row {index + 1} "
                        f"({clip_id})"
                    ) from error
                if result_index != index or result_clip_id != clip_id:
                    raise ValueError(
                        f"{clip_id}: worker result does not match scheduled row"
                    )
                completed_batch.append((index, result_clip_id))

            for index, clip_id in completed_batch:
                verified[index] = clip_id
                completed += 1
                if completed == 1 or completed % 25 == 0 or completed == len(rows):
                    print(
                        f"Parallel verified {completed}/{len(rows)} clips",
                        flush=True,
                    )

            for _ in completed_batch:
                if next_index >= len(rows):
                    break
                submit_one(next_index)
                next_index += 1
    except BaseException:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True, cancel_futures=False)

    if any(clip_id is None for clip_id in verified):
        raise ValueError("Parallel materialization returned incomplete coverage")
    ordered = [str(clip_id) for clip_id in verified]
    expected = [str(row["clip_id"]) for row in rows]
    if ordered != expected:
        raise ValueError("Parallel materialization changed frozen plan order")
    return ordered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=CORE.path_arg, required=True)
    parser.add_argument(
        "--plan-root",
        type=CORE.path_arg,
        default=CORE.DEFAULT_PLAN_ROOT,
    )
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    parser.add_argument("--ffprobe-bin", default="ffprobe")
    parser.add_argument(
        "--workers",
        type=clip_worker_count,
        required=True,
        help=f"Concurrent clip processes (1-{MAX_CLIP_WORKERS}); use 4 here.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Resume materialization; absent means validation only.",
    )
    args = parser.parse_args(argv)

    plan_root = args.plan_root.resolve()
    ffmpeg = CORE.resolve_executable(args.ffmpeg_bin)
    ffprobe = CORE.resolve_executable(args.ffprobe_bin)
    plan_manifest, rows, plan_path, timing_path = CORE.validate_plan(plan_root)
    rows_path = plan_root / "plan.jsonl"
    profile = CORE.load_json(args.profile)
    resolved_profile = CORE.validate_profile(
        profile=profile,
        profile_path=args.profile,
        plan_root=plan_root,
        plan_manifest=plan_manifest,
        plan_path=plan_path,
        rows_path=rows_path,
        rows=rows,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
    )
    output_root: Path = resolved_profile["output_root"]
    CORE.output_guard(
        output_root=output_root,
        plan_root=plan_root,
        profile_id=resolved_profile["profile_id"],
        profile_sha256=resolved_profile["profile_sha256"],
    )
    if CORE.validate_frozen_completion(
        output_root=output_root,
        profile_sha256=resolved_profile["profile_sha256"],
    ):
        print(f"Full extraction is already frozen and verified at {output_root}.")
        return 0

    _, extraction_run_path = validate_bound_extraction_run(
        output_root=output_root,
        profile_sha256=resolved_profile["profile_sha256"],
        plan_root=plan_root,
        plan_path=plan_path,
        rows_path=rows_path,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
    )
    record, record_path = parallel_record(
        workers=args.workers,
        output_root=output_root,
        profile_sha256=resolved_profile["profile_sha256"],
        plan_path=plan_path,
        rows_path=rows_path,
        extraction_run_path=extraction_run_path,
    )
    if not args.run:
        print(
            f"Parallel resume is valid for {args.workers} workers but no media "
            f"was materialized. Provenance would be recorded at {record_path}."
        )
        return 0

    CORE.write_text_atomic(record_path, CORE.pretty_json(record))
    CORE.source_media_manifest(
        plan_root=plan_root,
        timing_path=timing_path,
        rows=rows,
        output_root=output_root,
        ffprobe=ffprobe,
    )
    existing_receipts = sum(
        CORE.materialized_paths(output_root, row)["receipt"].is_file() for row in rows
    )
    print(
        f"Starting {args.workers} parallel clip workers with "
        f"{existing_receipts}/{len(rows)} committed receipts.",
        flush=True,
    )
    worker_config = {
        "output_root": output_root,
        "profile_sha256": resolved_profile["profile_sha256"],
        "width": resolved_profile["width"],
        "height": resolved_profile["height"],
        "fps": resolved_profile["fps"],
        "ffmpeg": ffmpeg,
        "ffprobe": ffprobe,
    }
    parallel_materialize(
        rows=rows,
        worker_config=worker_config,
        workers=args.workers,
    )

    # The unchanged, provenance-pinned extractor now re-verifies every receipt
    # in frozen plan order and alone owns extracted_rows/FULL_EXTRACTION writes.
    finalize_argv = [
        "--plan-root",
        str(plan_root),
        "--profile",
        str(args.profile),
        "--ffmpeg-bin",
        str(ffmpeg),
        "--ffprobe-bin",
        str(ffprobe),
        "--run",
    ]
    result = CORE.main(finalize_argv)
    if result != 0:
        raise RuntimeError(f"Pinned extractor finalization returned {result}")
    full_extraction_path = output_root / "FULL_EXTRACTION.json"
    if not full_extraction_path.is_file():
        raise FileNotFoundError(full_extraction_path)
    completion = {
        "schema_version": 1,
        "complete": True,
        "clips": len(rows),
        "clip_workers": args.workers,
        "parallel_run_sha256": CORE.sha256_file(record_path),
        "full_extraction_sha256": CORE.sha256_file(full_extraction_path),
        "training_authorized": False,
    }
    completion_path = record_path.with_name(f"{record_path.stem}.complete.json")
    CORE.write_text_atomic(completion_path, CORE.pretty_json(completion))
    print(
        f"Parallel materialization and pinned canonical finalization completed at "
        f"{output_root}; training remains unauthorized.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
