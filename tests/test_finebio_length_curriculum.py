from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER_PATH = (
    REPO_ROOT
    / "examples/wanvideo/biolab_lora/"
    "build_finebio_atomic_phase_wan22_length_curriculum.py"
)


def load_builder():
    module_name = "_finebio_atomic_phase_wan22_length_curriculum_test"
    spec = importlib.util.spec_from_file_location(module_name, BUILDER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import curriculum builder: {BUILDER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


BUILDER = load_builder()


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=BUILDER.CSV_FIELDS,
            lineterminator="\r\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or ()), list(reader)


class FinalizedV5Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.fingerprint = "a" * 64
        train_frames = (
            [81, 85, 101, 117] * 3
            + [121] * 16
            + [125] * 5
            + [145] * 8
            + [161] * 16
            + [165, 169, 177, 193, 209, 225, 241, 281, 301, 325, 333, 333]
        )
        test_frames = (
            [81, 85, 101, 117, 121] * 3
            + [125, 133, 145, 153, 161] * 4
            + [165, 173, 185, 201, 221, 249, 325] * 3
        )
        self.rows = {
            "train": [
                self.make_row("train", index, frames)
                for index, frames in enumerate(train_frames)
            ],
            "test": [
                self.make_row("test", index, frames)
                for index, frames in enumerate(test_frames)
            ],
        }
        self.write_sources()

    def make_row(self, split: str, index: int, frames: int) -> dict[str, str]:
        clip_id = f"{split}_clip_{index:04d}_{frames}"
        labels = [f"label-{index % 5}", "common-label"]
        actions = [
            {"atomic_label": label, "annotation_id": f"{clip_id}:{action_index}"}
            for action_index, label in enumerate(labels)
        ]
        prompt = f"Perform fixture action {index}."
        return {
            "video": f"videos/{split}/{clip_id}.mp4",
            "prompt": prompt,
            "input_image": f"input_images/{split}/{clip_id}.png",
            "clip_id": clip_id,
            "split": split,
            "source_video_id": f"{split}_source_{index:04d}",
            "source_protocol_id": f"{split}_protocol_{index:04d}",
            "step_id": str(index + 1),
            "step_order": str(index + 1),
            "phase_index": "1",
            "phase_count": "1",
            "num_frames": str(frames),
            "processed_fps": "16",
            "output_width": "512",
            "output_height": "384",
            "temporal_support_s": str((frames - 1) / 16),
            "num_atomic_actions": str(len(labels)),
            "atomic_labels_json": json.dumps(
                labels, sort_keys=True, separators=(",", ":")
            ),
            "atomic_actions_json": json.dumps(
                actions, sort_keys=True, separators=(",", ":")
            ),
            "prompt_sha256": digest(prompt),
            "video_sha256": digest(f"video:{clip_id}"),
            "input_image_sha256": digest(f"image:{clip_id}"),
            "policy_version": BUILDER.POLICY_VERSION,
            "policy_fingerprint": self.fingerprint,
        }

    def write_sources(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for split, rows in self.rows.items():
            write_csv(self.root / BUILDER.SOURCE_FILES[split], rows)
        self.refresh_handoff()

    def refresh_handoff(self) -> None:
        all_rows = self.rows["train"] + self.rows["test"]
        buckets = Counter(int(row["num_frames"]) for row in all_rows)
        handoff = {
            "schema_version": 1,
            "training_handoff_ready": True,
            "training_authorized": False,
            "source_extraction_complete": True,
            "all_exact_decoded_frame0_png_match": True,
            "temporal_padding_frames": 0,
            "policy_version": BUILDER.POLICY_VERSION,
            "policy_fingerprint": self.fingerprint,
            "fps": 16,
            "resolution": [512, 384],
            "frame_ceiling": 337,
            "clips": len(all_rows),
            "clips_by_split": {
                "test": len(self.rows["test"]),
                "train": len(self.rows["train"]),
            },
            "source_videos_by_split": {
                split: len({row["source_video_id"] for row in rows})
                for split, rows in self.rows.items()
            },
            "frame_buckets": {
                str(frames): count for frames, count in sorted(buckets.items())
            },
            "min_num_frames": min(buckets),
            "max_num_frames": max(buckets),
            "metadata_sha256": {
                split: BUILDER.sha256_file(
                    self.root / BUILDER.SOURCE_FILES[split]
                )
                for split in ("train", "test")
            },
            "required_training_contract": {
                "batch_size": 1,
                "height_and_width_must_be_explicit": True,
                "resolution_must_equal_materialized_media": True,
                "num_frames_must_be_explicit": True,
                "num_frames_rule": "exact_approved_frame_ceiling_and_4n+1",
                "temporal_truncation_authorized": False,
                "legacy_16n1_adapter_authorized": False,
            },
        }
        (self.root / BUILDER.HANDOFF_FILENAME).write_text(
            json.dumps(handoff, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def rewrite_split(self, split: str) -> None:
        write_csv(self.root / BUILDER.SOURCE_FILES[split], self.rows[split])
        self.refresh_handoff()


class CurriculumBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "finalized_v5"
        self.fixture = FinalizedV5Fixture(self.root)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @property
    def output(self) -> Path:
        return self.root / BUILDER.OUTPUT_SUBDIR

    def test_builds_cumulative_views_fixed_validation_probes_and_ledger(self) -> None:
        manifest = BUILDER.build_curriculum(self.root)
        self.assertEqual(
            {path.name for path in self.output.iterdir()},
            set(BUILDER.OUTPUT_FILES),
        )
        self.assertEqual(manifest, BUILDER.verify_curriculum(self.root))
        self.assertEqual(manifest["stage_order"], ["le121", "le161", "le337"])
        self.assertFalse(manifest["training_authorized"])

        for split in ("train", "test"):
            source_header, source_rows = read_csv(
                self.root / BUILDER.SOURCE_FILES[split]
            )
            previous_ids: set[str] = set()
            for threshold in BUILDER.THRESHOLDS:
                header, actual = read_csv(
                    self.output / f"metadata_{split}_le{threshold}.csv"
                )
                expected = [
                    row
                    for row in source_rows
                    if int(row["num_frames"]) <= threshold
                ]
                self.assertEqual(header, source_header)
                self.assertEqual(actual, expected)
                ids = {row["clip_id"] for row in actual}
                self.assertLessEqual(previous_ids, ids)
                previous_ids = ids
            self.assertEqual(
                (self.output / f"metadata_{split}_le337.csv").read_bytes(),
                (self.root / BUILDER.SOURCE_FILES[split]).read_bytes(),
            )

        _, fixed = read_csv(self.output / "metadata_validation_fixed48.csv")
        self.assertEqual(len(fixed), 48)
        self.assertTrue(all(row["split"] == "test" for row in fixed))
        self.assertEqual(
            [
                sum(int(row["num_frames"]) <= 121 for row in fixed),
                sum(125 <= int(row["num_frames"]) <= 161 for row in fixed),
                sum(int(row["num_frames"]) >= 165 for row in fixed),
            ],
            [12, 18, 18],
        )
        self.assertEqual(
            {
                name: details["unique_source_videos"]
                for name, details in manifest["fixed_validation"]["bands"].items()
            },
            {"le121": 12, "125_to_161": 18, "ge165": 18},
        )

        _, probe121 = read_csv(self.output / "metadata_probe_121.csv")
        _, probe161 = read_csv(self.output / "metadata_probe_161.csv")
        _, probe333 = read_csv(self.output / "metadata_probe_333.csv")
        self.assertEqual([len(probe121), len(probe161), len(probe333)], [12] * 3)
        self.assertEqual({int(row["num_frames"]) for row in probe121}, {121})
        self.assertEqual({int(row["num_frames"]) for row in probe161}, {161})
        self.assertIn(333, {int(row["num_frames"]) for row in probe333})
        longest = sorted(
            (int(row["num_frames"]) for row in self.fixture.rows["train"]),
            reverse=True,
        )[:12]
        self.assertEqual(
            sorted((int(row["num_frames"]) for row in probe333), reverse=True),
            longest,
        )

        for stage in manifest["stages"].values():
            ledger = stage["six_gpu_one_epoch"]
            wanted_steps = (
                ledger["source_rows_per_epoch"] + BUILDER.GLOBAL_BATCH_SIZE - 1
            ) // BUILDER.GLOBAL_BATCH_SIZE
            self.assertEqual(ledger["optimizer_steps_per_epoch"], wanted_steps)
            self.assertEqual(
                ledger["sampler_slots_per_epoch"],
                wanted_steps * BUILDER.GLOBAL_BATCH_SIZE,
            )
            self.assertEqual(
                ledger["sampler_padding_slots_per_epoch"],
                ledger["sampler_slots_per_epoch"]
                - ledger["source_rows_per_epoch"],
            )
        self.assertEqual(
            manifest["curriculum_exposure"]["source_train_row_exposures"],
            sum(
                stage["train"]["rows"] for stage in manifest["stages"].values()
            ),
        )

    def test_rebuild_is_deterministic_and_existing_version_is_immutable(self) -> None:
        BUILDER.build_curriculum(self.root)
        first = {
            path.name: path.read_bytes()
            for path in sorted(self.output.iterdir())
        }
        with self.assertRaisesRegex(FileExistsError, "immutable"):
            BUILDER.build_curriculum(self.root)
        shutil.rmtree(self.output)
        BUILDER.build_curriculum(self.root)
        second = {
            path.name: path.read_bytes()
            for path in sorted(self.output.iterdir())
        }
        self.assertEqual(first, second)

    def test_build_failure_never_publishes_partial_directory(self) -> None:
        with mock.patch.object(
            BUILDER, "write_durable", side_effect=OSError("fixture failure")
        ):
            with self.assertRaisesRegex(OSError, "fixture failure"):
                BUILDER.build_curriculum(self.root)
        self.assertFalse(self.output.exists())
        self.assertEqual(
            list(self.root.glob(f".{BUILDER.OUTPUT_SUBDIR}.tmp-*")),
            [],
        )

    def test_verify_rejects_artifact_or_manifest_drift(self) -> None:
        BUILDER.build_curriculum(self.root)
        train_path = self.output / "metadata_train_le121.csv"
        train_path.write_bytes(train_path.read_bytes() + b"\r\n")
        with self.assertRaisesRegex(ValueError, "deterministic artifact drift"):
            BUILDER.verify_curriculum(self.root)

        shutil.rmtree(self.output)
        BUILDER.build_curriculum(self.root)
        manifest_path = self.output / "CURRICULUM_MANIFEST.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["thresholds"] = [121, 165, 337]
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "deterministic artifact drift"):
            BUILDER.verify_curriculum(self.root)


class CurriculumFailClosedTests(unittest.TestCase):
    def new_fixture(self) -> tuple[tempfile.TemporaryDirectory, FinalizedV5Fixture]:
        temporary = tempfile.TemporaryDirectory()
        fixture = FinalizedV5Fixture(Path(temporary.name) / "finalized_v5")
        return temporary, fixture

    def test_requires_finalized_handoff_and_bound_source_hashes(self) -> None:
        temporary, fixture = self.new_fixture()
        self.addCleanup(temporary.cleanup)
        (fixture.root / BUILDER.HANDOFF_FILENAME).unlink()
        with self.assertRaisesRegex(FileNotFoundError, "finalized handoff"):
            BUILDER.build_curriculum(fixture.root)

        fixture.refresh_handoff()
        source = fixture.root / BUILDER.SOURCE_FILES["train"]
        source.write_bytes(source.read_bytes() + b"\r\n")
        with self.assertRaisesRegex(ValueError, "hash differs"):
            BUILDER.build_curriculum(fixture.root)

    def test_requires_exact_old_resolution_and_full_training_contract(self) -> None:
        temporary, fixture = self.new_fixture()
        self.addCleanup(temporary.cleanup)
        handoff_path = fixture.root / BUILDER.HANDOFF_FILENAME
        handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        handoff["resolution"] = [832, 480]
        handoff_path.write_text(
            json.dumps(handoff, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "exactly.*512.*384"):
            BUILDER.build_curriculum(fixture.root)

        fixture.refresh_handoff()
        handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        del handoff["required_training_contract"][
            "resolution_must_equal_materialized_media"
        ]
        handoff_path.write_text(
            json.dumps(handoff, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            ValueError, "resolution_must_equal_materialized_media mismatch"
        ):
            BUILDER.build_curriculum(fixture.root)

    def test_rejects_duplicate_split_frame_resolution_fps_and_policy_drift(self) -> None:
        mutations = {
            "duplicate clip_id": lambda fixture: fixture.rows["train"][1].__setitem__(
                "clip_id", fixture.rows["train"][0]["clip_id"]
            ),
            "split differs": lambda fixture: fixture.rows["train"][0].__setitem__(
                "split", "test"
            ),
            "4n\\+1": lambda fixture: fixture.rows["train"][0].__setitem__(
                "num_frames", "82"
            ),
            "resolution differs": lambda fixture: fixture.rows["train"][0].__setitem__(
                "output_width", "528"
            ),
            "processed_fps mismatch": lambda fixture: fixture.rows["train"][
                0
            ].__setitem__("processed_fps", "15"),
            "policy_version mismatch": lambda fixture: fixture.rows["train"][
                0
            ].__setitem__("policy_version", "drifted-v5"),
        }
        for expected_error, mutate in mutations.items():
            with self.subTest(expected_error=expected_error):
                temporary, fixture = self.new_fixture()
                try:
                    mutate(fixture)
                    fixture.rewrite_split("train")
                    with self.assertRaisesRegex(ValueError, expected_error):
                        BUILDER.build_curriculum(fixture.root)
                finally:
                    temporary.cleanup()

    def test_rejects_source_leakage_and_non_nested_contract_inputs(self) -> None:
        temporary, fixture = self.new_fixture()
        self.addCleanup(temporary.cleanup)
        fixture.rows["test"][0]["source_video_id"] = fixture.rows["train"][0][
            "source_video_id"
        ]
        fixture.rewrite_split("test")
        with self.assertRaisesRegex(ValueError, "leakage"):
            BUILDER.build_curriculum(fixture.root)


if __name__ == "__main__":
    unittest.main()
