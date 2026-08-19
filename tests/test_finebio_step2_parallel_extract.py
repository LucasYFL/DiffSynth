from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
PARALLEL_PATH = (
    REPO_ROOT
    / "examples/wanvideo/biolab_lora/"
    "parallel_materialize_finebio_atomic_phase_wan22_step2_exact_pts.py"
)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PARALLEL = load_module("_finebio_step2_parallel_test", PARALLEL_PATH)
CORE = PARALLEL.CORE
PROFILE_SHA256 = "a" * 64


def output_probe(*, frames: int, width: int, height: int, fps: int) -> dict[str, Any]:
    return {
        "codec_name": "h264",
        "pix_fmt": "yuv420p",
        "width": width,
        "height": height,
        "r_frame_rate": f"{fps}/1",
        "avg_frame_rate": f"{fps}/1",
        "nb_read_frames": str(frames),
        "color_range": "tv",
        "color_space": "bt709",
        "color_transfer": "bt709",
        "color_primaries": "bt709",
        "chroma_location": "left",
    }


def build_receipted_row(
    output_root: Path,
    *,
    clip_id: str,
    split: str = "train",
) -> dict[str, Any]:
    row = {
        "clip_id": clip_id,
        "split": split,
        "video": f"planned/videos/{clip_id}.mp4",
        "input_image": f"planned/input_images/{clip_id}.jpg",
        "output_width": 32,
        "output_height": 16,
        "processed_fps": 16,
        "num_frames": 85,
    }
    paths = CORE.materialized_paths(output_root, row)
    contents = {
        "video": f"{clip_id} video\n".encode(),
        "image": f"{clip_id} image\n".encode(),
        "source_md5": f"{clip_id} source md5\n".encode(),
        "decoded_md5": f"{clip_id} decoded md5\n".encode(),
    }
    for name, content in contents.items():
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        paths[name].write_bytes(content)
    materialized = {
        **row,
        "planned_video": row["video"],
        "planned_input_image": row["input_image"],
        "planned_output_width": row["output_width"],
        "planned_output_height": row["output_height"],
        "video": paths["video"].relative_to(output_root).as_posix(),
        "input_image": paths["image"].relative_to(output_root).as_posix(),
        "materialization_profile_sha256": PROFILE_SHA256,
        "source_video_sha256_recorded": True,
        "source_selection_exact_match": True,
        "source_selected_frames_strictly_increasing": True,
        "lossless_pixel_match": True,
        "exact_decoded_frame0_png_match": True,
        "video_sha256": CORE.sha256_file(paths["video"]),
        "input_image_sha256": CORE.sha256_file(paths["image"]),
        "output_probe": output_probe(frames=85, width=32, height=16, fps=16),
        "temporal_padding": False,
        "temporal_padding_frames": 0,
    }
    receipt = {
        "schema_version": CORE.EXTRACTION_SCHEMA_VERSION,
        "clip_id": clip_id,
        "plan_row_sha256": CORE.sha256_text(CORE.canonical_json(row)),
        "profile_sha256": PROFILE_SHA256,
        "source_selection_exact_match": True,
        "source_selected_frames_strictly_increasing": True,
        "lossless_pixel_match": True,
        "exact_decoded_frame0_png_match": True,
        "temporal_padding": False,
        "temporal_padding_frames": 0,
        "video_sha256": CORE.sha256_file(paths["video"]),
        "input_image_sha256": CORE.sha256_file(paths["image"]),
        "source_framemd5_file_sha256": CORE.sha256_file(paths["source_md5"]),
        "decoded_framemd5_file_sha256": CORE.sha256_file(paths["decoded_md5"]),
        "materialized_row": materialized,
    }
    paths["receipt"].parent.mkdir(parents=True, exist_ok=True)
    paths["receipt"].write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return row


class ImmediateFuture:
    def __init__(self, *, value: Any = None, error: BaseException | None = None):
        self.value = value
        self.error = error
        self.cancelled = False

    def result(self):
        if self.error is not None:
            raise self.error
        return self.value

    def cancel(self) -> bool:
        self.cancelled = True
        return True


class ImmediateExecutor:
    instances: list["ImmediateExecutor"] = []

    def __init__(self, *, max_workers: int, mp_context: Any):
        self.max_workers = max_workers
        self.mp_context = mp_context
        self.futures: list[ImmediateFuture] = []
        self.shutdown_calls: list[tuple[bool, bool]] = []
        self.__class__.instances.append(self)

    def submit(self, function, *args):
        try:
            future = ImmediateFuture(value=function(*args))
        except BaseException as error:
            future = ImmediateFuture(error=error)
        self.futures.append(future)
        return future

    def shutdown(self, *, wait: bool, cancel_futures: bool) -> None:
        self.shutdown_calls.append((wait, cancel_futures))


class ParallelMaterializationTests(unittest.TestCase):
    def setUp(self) -> None:
        ImmediateExecutor.instances.clear()

    def worker_config(self, output_root: Path) -> dict[str, Any]:
        return {
            "output_root": output_root,
            "profile_sha256": PROFILE_SHA256,
            "width": 32,
            "height": 16,
            "fps": 16,
            "ffmpeg": Path("/nonexistent/ffmpeg"),
            "ffprobe": Path("/nonexistent/ffprobe"),
        }

    def test_worker_count_is_explicitly_bounded(self) -> None:
        self.assertEqual(PARALLEL.clip_worker_count("4"), 4)
        for value in ("0", "9", "not-an-int"):
            with self.subTest(value=value), self.assertRaises(
                argparse.ArgumentTypeError
            ):
                PARALLEL.clip_worker_count(value)

    def test_out_of_order_completion_returns_frozen_plan_order(self) -> None:
        rows = [{"clip_id": name} for name in ("a", "b", "c")]
        original_extract_one = CORE.extract_one
        CORE.extract_one = lambda *, row, **_: {"clip_id": row["clip_id"]}
        completion_order = iter(("c", "a", "b"))

        def reordered_wait(futures, *, return_when):
            wanted = next(completion_order)
            selected = next(
                future for future in futures if future.value[1] == wanted
            )
            return {selected}, set(futures) - {selected}

        try:
            ordered = PARALLEL.parallel_materialize(
                rows=rows,
                worker_config={},
                workers=3,
                executor_factory=ImmediateExecutor,
                wait_for_futures=reordered_wait,
            )
        finally:
            CORE.extract_one = original_extract_one

        self.assertEqual(ordered, ["a", "b", "c"])
        executor = ImmediateExecutor.instances[0]
        self.assertEqual(executor.max_workers, 3)
        self.assertEqual(executor.shutdown_calls, [(True, False)])

    def test_first_worker_error_cancels_other_pending_work(self) -> None:
        rows = [{"clip_id": name} for name in ("a", "b", "c")]
        original_extract_one = CORE.extract_one

        def fake_extract(*, row, **_):
            if row["clip_id"] == "b":
                raise ValueError("fixture failure")
            return {"clip_id": row["clip_id"]}

        CORE.extract_one = fake_extract

        def failure_first(futures, *, return_when):
            failed = next(future for future in futures if future.error is not None)
            return {failed}, set(futures) - {failed}

        try:
            with self.assertRaisesRegex(
                RuntimeError, r"plan row 2 \(b\)"
            ) as raised:
                PARALLEL.parallel_materialize(
                    rows=rows,
                    worker_config={},
                    workers=3,
                    executor_factory=ImmediateExecutor,
                    wait_for_futures=failure_first,
                )
        finally:
            CORE.extract_one = original_extract_one

        self.assertIsInstance(raised.exception.__cause__, ValueError)
        executor = ImmediateExecutor.instances[0]
        self.assertEqual(executor.shutdown_calls, [(True, True)])
        self.assertEqual(sum(future.cancelled for future in executor.futures), 2)

    def test_real_two_process_pool_verifies_receipts_without_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary).resolve()
            rows = [
                build_receipted_row(output_root, clip_id="clip_a"),
                build_receipted_row(output_root, clip_id="clip_b"),
            ]
            ordered = PARALLEL.parallel_materialize(
                rows=rows,
                worker_config=self.worker_config(output_root),
                workers=2,
            )
            self.assertEqual(ordered, ["clip_a", "clip_b"])

    def test_unreceipted_final_media_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary).resolve()
            row = {
                "clip_id": "orphan",
                "split": "train",
                "video": "planned/orphan.mp4",
                "input_image": "planned/orphan.jpg",
                "output_width": 32,
                "output_height": 16,
                "processed_fps": 16,
                "num_frames": 85,
            }
            paths = CORE.materialized_paths(output_root, row)
            paths["video"].parent.mkdir(parents=True)
            paths["video"].write_bytes(b"unreceipted final media")
            with self.assertRaisesRegex(ValueError, "unreceipted final media"):
                CORE.extract_one(
                    row=row,
                    **self.worker_config(output_root),
                )


if __name__ == "__main__":
    unittest.main()
