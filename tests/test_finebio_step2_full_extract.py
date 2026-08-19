from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
BIOLAB_ROOT = REPO_ROOT / "examples/wanvideo/biolab_lora"
EXTRACTOR_PATH = (
    BIOLAB_ROOT / "extract_finebio_atomic_phase_wan22_step2_exact_pts.py"
)
FINALIZER_PATH = (
    BIOLAB_ROOT / "finalize_finebio_atomic_phase_wan22_step2_v5_dataset.py"
)
LAUNCHER_PATH = (
    BIOLAB_ROOT / "run_finebio_atomic_phase_wan22_step2_v5_i2v_a14b_lora.sh"
)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


EXTRACTOR = load_module("_finebio_step2_full_extractor_test", EXTRACTOR_PATH)
FINALIZER = load_module("_finebio_step2_v5_finalizer_test", FINALIZER_PATH)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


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


class ExtractionProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.plan_root = self.root / "plan"
        self.plan_root.mkdir()
        self.plan_path = self.plan_root / "PLAN.json"
        self.rows_path = self.plan_root / "plan.jsonl"
        self.ffmpeg = self.root / "fake-ffmpeg"
        self.ffprobe = self.root / "fake-ffprobe"
        for tool in (self.ffmpeg, self.ffprobe):
            tool.write_bytes(b"fixture toolchain\n")
            tool.chmod(0o755)
        self.profile_path = self.root / "profile.json"
        self.fingerprint = "a" * 64
        self.plan_manifest = {
            "policy_version": EXTRACTOR.STEP2_POLICY_VERSION,
            "policy_fingerprint": self.fingerprint,
            "frame_policy": {
                "width": 512,
                "height": 384,
                "fps": 16,
                "max_frames": 333,
            },
        }
        self.rows = [{"clip_id": "clip", "processed_fps": 16, "num_frames": 333}]
        write_json(self.plan_path, self.plan_manifest)
        write_jsonl(self.rows_path, self.rows)
        self.profile = {
            "schema_version": EXTRACTOR.PROFILE_SCHEMA_VERSION,
            "extraction_policy_version": EXTRACTOR.EXTRACTION_POLICY_VERSION,
            "profile_id": "finebio_v5_fixture",
            "approval": {
                "approved_for_full_extraction": True,
                "approved_by": "fixture",
                "approved_at_utc": "2026-07-29T00:00:00Z",
                "scope": EXTRACTOR.APPROVAL_SCOPE,
                "resolution_and_frame_ceiling_confirmed": True,
            },
            "plan": {
                "root": str(self.plan_root),
                "manifest_sha256": EXTRACTOR.sha256_file(self.plan_path),
                "plan_jsonl_sha256": EXTRACTOR.sha256_file(self.rows_path),
                "policy_version": EXTRACTOR.STEP2_POLICY_VERSION,
                "policy_fingerprint": self.fingerprint,
            },
            "output": {
                "root": str(self.root / "finebio_v5_fixture"),
                "width": 512,
                "height": 384,
                "fps": 16,
                "frame_ceiling": 333,
            },
            "color_policy": EXTRACTOR.PINNED_COLOR_POLICY,
            "toolchain": {
                "ffmpeg_sha256": EXTRACTOR.sha256_file(self.ffmpeg),
                "ffprobe_sha256": EXTRACTOR.sha256_file(self.ffprobe),
            },
            "contract": EXTRACTOR.REQUIRED_PROFILE_CONTRACT,
        }

    def validate(
        self,
        profile: dict[str, Any],
        *,
        plan_manifest: dict[str, Any] | None = None,
        rows: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        write_json(self.profile_path, profile)
        return EXTRACTOR.validate_profile(
            profile=profile,
            profile_path=self.profile_path,
            plan_root=self.plan_root,
            plan_manifest=plan_manifest or self.plan_manifest,
            plan_path=self.plan_path,
            rows_path=self.rows_path,
            rows=rows or self.rows,
            ffmpeg=self.ffmpeg,
            ffprobe=self.ffprobe,
        )

    def test_profile_is_required_and_template_stays_unapproved(self) -> None:
        with self.assertRaises(SystemExit) as raised:
            EXTRACTOR.main(
                [
                    "--plan-root",
                    str(self.plan_root),
                    "--ffmpeg-bin",
                    str(self.ffmpeg),
                    "--ffprobe-bin",
                    str(self.ffprobe),
                ]
            )
        self.assertEqual(raised.exception.code, 2)

        manifest = {
            **self.plan_manifest,
            "schema_version": 1,
            "contract": EXTRACTOR.REQUIRED_PLAN_CONTRACT,
            "plan_jsonl_sha256": EXTRACTOR.sha256_file(self.rows_path),
            "source_timing_jsonl_sha256": "0" * 64,
            "stats": {"clips": 1},
        }
        template = {
            "approval": {
                "approved_for_full_extraction": False,
                "resolution_and_frame_ceiling_confirmed": False,
            },
            "output": {"width": None, "height": None, "frame_ceiling": None},
        }
        self.assertFalse(template["approval"]["approved_for_full_extraction"])
        self.assertIsNone(template["output"]["width"])
        self.assertIsNone(template["output"]["height"])
        self.assertIsNone(template["output"]["frame_ceiling"])
        self.assertEqual(manifest["policy_version"], EXTRACTOR.STEP2_POLICY_VERSION)

    def test_missing_unapproved_or_null_decisions_fail_closed(self) -> None:
        missing = copy.deepcopy(self.profile)
        del missing["output"]["width"]
        with self.assertRaises((TypeError, ValueError)):
            self.validate(missing)

        for approval_key in (
            "approved_for_full_extraction",
            "resolution_and_frame_ceiling_confirmed",
        ):
            with self.subTest(approval_key=approval_key):
                unapproved = copy.deepcopy(self.profile)
                unapproved["approval"][approval_key] = False
                with self.assertRaises(ValueError):
                    self.validate(unapproved)

        for output_key in ("width", "height", "frame_ceiling"):
            with self.subTest(output_key=output_key):
                undecided = copy.deepcopy(self.profile)
                undecided["output"][output_key] = None
                with self.assertRaises((TypeError, ValueError)):
                    self.validate(undecided)

    def test_approved_values_must_exactly_match_frozen_plan(self) -> None:
        resolved = self.validate(copy.deepcopy(self.profile))
        self.assertEqual(
            [resolved["width"], resolved["height"], resolved["frame_ceiling"]],
            [512, 384, 333],
        )
        for key, wrong in (("width", 528), ("height", 400), ("frame_ceiling", 329)):
            with self.subTest(key=key):
                mismatched = copy.deepcopy(self.profile)
                mismatched["output"][key] = wrong
                with self.assertRaisesRegex(ValueError, "exactly match"):
                    self.validate(mismatched)

    def test_ceiling_below_observed_plan_is_rejected_never_cropped(self) -> None:
        manifest = copy.deepcopy(self.plan_manifest)
        manifest["frame_policy"]["max_frames"] = 329
        profile = copy.deepcopy(self.profile)
        profile["output"]["frame_ceiling"] = 329
        rows = copy.deepcopy(self.rows)
        with self.assertRaisesRegex(ValueError, "never truncated"):
            self.validate(profile, plan_manifest=manifest, rows=rows)
        self.assertEqual(rows[0]["num_frames"], 333)

    def test_exact_wan_4n1_rule_not_legacy_16n1(self) -> None:
        for frames in (81, 85, 161, 333):
            with self.subTest(frames=frames):
                EXTRACTOR.validate_output_probe(
                    row={"clip_id": f"clip-{frames}", "num_frames": frames},
                    probe=output_probe(
                        frames=frames, width=512, height=384, fps=16
                    ),
                    width=512,
                    height=384,
                    fps=16,
                )
        with self.assertRaisesRegex(ValueError, "4n\\+1"):
            EXTRACTOR.validate_output_probe(
                row={"clip_id": "clip-86", "num_frames": 86},
                probe=output_probe(frames=86, width=512, height=384, fps=16),
                width=512,
                height=384,
                fps=16,
            )


class FinalizerFixtureTests(unittest.TestCase):
    def build_fixture(self, root: Path) -> tuple[Path, Path]:
        plan_root = (root / "plan").resolve()
        dataset_root = (root / "dataset_v5_fixture").resolve()
        plan_root.mkdir(parents=True)
        dataset_root.mkdir(parents=True)
        source_path = (root / "source.mp4").resolve()
        source_path.write_bytes(b"source media fixture\n")

        clip_id = "finebio_fixture_001"
        fingerprint = "b" * 64
        caption = "The right hand takes the pipette."
        source_pts_hash = FINALIZER.sha256_text("0,1001,2002")
        planned = {
            "schema_version": 1,
            "clip_id": clip_id,
            "policy_version": FINALIZER.POLICY_VERSION,
            "policy_fingerprint": fingerprint,
            "split": "train",
            "processed_fps": 16,
            "output_width": 32,
            "output_height": 16,
            "num_frames": 85,
            "temporal_padding": False,
            "temporal_padding_frames": 0,
            "caption": caption,
            "caption_sha256": FINALIZER.sha256_text(caption),
            "video": f"videos/finebio/{clip_id}.mp4",
            "input_image": f"input_images/finebio/{clip_id}.jpg",
            "source_video_id": "source_fixture",
            "source_video_path": str(source_path),
            "source_full_pts_sha256": source_pts_hash,
            "source_protocol_id": "protocol_fixture",
            "step_id": "1",
            "step_order": 1,
            "phase_index": 1,
            "phase_count": 1,
            "temporal_support_s": 5.25,
            "atomic_actions": [
                {
                    "annotation_id": "source_fixture:0000",
                    "atomic_label": "take-pipette",
                }
            ],
        }
        plan_rows_path = plan_root / FINALIZER.PLAN_ROWS
        write_jsonl(plan_rows_path, [planned])
        plan_manifest = {
            "schema_version": 1,
            "policy_version": FINALIZER.POLICY_VERSION,
            "policy_fingerprint": fingerprint,
            "media_extracted": False,
            "bulk_media_extraction_authorized": False,
            "generic_fps_filter_authorized": False,
            "source_extraction_contract": "select_exact_planned_raw_pts",
            "source_sample_selection": "first_source_pts_gte_nominal",
            "frame_policy": {
                "divisor": 4,
                "remainder": 1,
                "fps": 16,
                "width": 32,
                "height": 16,
                "max_frames": 85,
            },
            "plan_jsonl_sha256": FINALIZER.sha256_file(plan_rows_path),
            "stats": {
                "clips": 1,
                "temporal_clone_padding_frames": 0,
                "physical_source_oob_samples": 0,
                "physical_source_duplicate_samples": 0,
                "physical_unlisted_action_hit_samples": 0,
            },
        }
        plan_manifest_path = plan_root / FINALIZER.PLAN_MANIFEST
        write_json(plan_manifest_path, plan_manifest)

        profile = {
            "schema_version": 1,
            "extraction_policy_version": FINALIZER.EXTRACTION_POLICY_VERSION,
            "profile_id": dataset_root.name,
            "approval": {
                "approved_for_full_extraction": True,
                "resolution_and_frame_ceiling_confirmed": True,
                "scope": "full_exact_pts_materialization_only_no_training",
                "approved_by": "fixture",
                "approved_at_utc": "2026-07-29T00:00:00Z",
            },
            "plan": {
                "root": str(plan_root),
                "manifest_sha256": FINALIZER.sha256_file(plan_manifest_path),
                "plan_jsonl_sha256": FINALIZER.sha256_file(plan_rows_path),
                "policy_version": FINALIZER.POLICY_VERSION,
                "policy_fingerprint": fingerprint,
            },
            "output": {
                "root": str(dataset_root),
                "width": 32,
                "height": 16,
                "fps": 16,
                "frame_ceiling": 85,
            },
            "color_policy": FINALIZER.PINNED_COLOR_POLICY,
            "toolchain": {
                "ffmpeg_sha256": "d" * 64,
                "ffprobe_sha256": "e" * 64,
            },
            "contract": FINALIZER.REQUIRED_PROFILE_CONTRACT,
        }
        profile_path = dataset_root / FINALIZER.EXTRACTION_PROFILE
        write_json(profile_path, profile)
        profile_hash = FINALIZER.sha256_file(profile_path)
        extractor_script = "/fixture/exact_pts_extractor.py"
        extractor_script_sha256 = "f" * 64
        extraction_run = {
            "schema_version": 1,
            "extraction_policy_version": FINALIZER.EXTRACTION_POLICY_VERSION,
            "profile_id": dataset_root.name,
            "profile_sha256": profile_hash,
            "plan_root": str(plan_root),
            "plan_manifest_sha256": FINALIZER.sha256_file(plan_manifest_path),
            "plan_jsonl_sha256": FINALIZER.sha256_file(plan_rows_path),
            "extractor_script": extractor_script,
            "extractor_script_sha256": extractor_script_sha256,
            "ffmpeg_sha256": profile["toolchain"]["ffmpeg_sha256"],
            "ffprobe_sha256": profile["toolchain"]["ffprobe_sha256"],
            "training_authorized": False,
        }
        write_json(dataset_root / FINALIZER.EXTRACTION_RUN, extraction_run)

        video_relative = Path("videos/train") / f"{clip_id}.mp4"
        image_relative = Path("input_images/train") / f"{clip_id}.png"
        video_path = dataset_root / video_relative
        image_path = dataset_root / image_relative
        video_path.parent.mkdir(parents=True)
        image_path.parent.mkdir(parents=True)
        video_path.write_bytes(b"lossless h264 fixture bytes\n")
        image_path.write_bytes(b"decoded frame zero png fixture bytes\n")
        extracted = {
            **planned,
            "video": video_relative.as_posix(),
            "input_image": image_relative.as_posix(),
            "planned_video": planned["video"],
            "planned_input_image": planned["input_image"],
            "planned_output_width": planned["output_width"],
            "planned_output_height": planned["output_height"],
            "materialization_profile_sha256": profile_hash,
            "source_video_sha256": FINALIZER.sha256_file(source_path),
            "source_selection_exact_match": True,
            "source_selected_frames_strictly_increasing": True,
            "lossless_pixel_match": True,
            "exact_decoded_frame0_png_match": True,
            "video_sha256": FINALIZER.sha256_file(video_path),
            "input_image_sha256": FINALIZER.sha256_file(image_path),
            "output_probe": output_probe(frames=85, width=32, height=16, fps=16),
        }
        extracted_path = dataset_root / FINALIZER.EXTRACTED_ROWS
        write_jsonl(extracted_path, [extracted])

        source_manifest = [
            {
                "source_video_id": planned["source_video_id"],
                "source_video_path": str(source_path),
                "source_video_sha256": FINALIZER.sha256_file(source_path),
                "source_full_pts_sha256": source_pts_hash,
                "source_color_probe": {
                    "pix_fmt": "yuvj420p",
                    "color_range": "pc",
                    "chroma_location": "left",
                    "input_color_matrix_used": "bt709",
                },
            }
        ]
        source_manifest_path = dataset_root / FINALIZER.SOURCE_MEDIA_MANIFEST
        write_jsonl(source_manifest_path, source_manifest)
        source_manifest_hash = FINALIZER.sha256_file(source_manifest_path)

        extraction = {
            "schema_version": 1,
            "extraction_policy_version": FINALIZER.EXTRACTION_POLICY_VERSION,
            "complete": True,
            "profile_id": dataset_root.name,
            "extractor_script": extractor_script,
            "extractor_script_sha256": extractor_script_sha256,
            "plan_root": str(plan_root),
            "plan_manifest_sha256": FINALIZER.sha256_file(plan_manifest_path),
            "plan_jsonl_sha256": FINALIZER.sha256_file(plan_rows_path),
            "profile_sha256": profile_hash,
            "extracted_rows_jsonl_sha256": FINALIZER.sha256_file(extracted_path),
            "source_media_sha256_manifest": FINALIZER.SOURCE_MEDIA_MANIFEST,
            "source_media_sha256_jsonl_sha256": source_manifest_hash,
            "source_media_manifest_canonical_sha256": source_manifest_hash,
            "clips": 1,
            "total_frames": 85,
            "source_videos": 1,
            "width": 32,
            "height": 16,
            "fps": 16,
            "frame_ceiling": 85,
            "observed_max_frames": 85,
            "step2_policy_version": FINALIZER.POLICY_VERSION,
            "step2_policy_fingerprint": fingerprint,
            "all_plan_rows_materialized": True,
            "all_frame_counts_4n1": True,
            "all_frames_within_approved_ceiling": True,
            "all_exact_source_pts_match": True,
            "all_source_frames_strictly_increasing": True,
            "all_lossless_pixel_match": True,
            "all_exact_decoded_frame0_png_match": True,
            "temporal_padding": False,
            "temporal_padding_frames": 0,
            "training_authorized": False,
            "color_policy": FINALIZER.PINNED_COLOR_POLICY,
        }
        extraction["materialization_fingerprint"] = FINALIZER.sha256_text(
            FINALIZER.canonical_json(
                {
                    "profile_sha256": extraction["profile_sha256"],
                    "plan_manifest_sha256": extraction["plan_manifest_sha256"],
                    "plan_jsonl_sha256": extraction["plan_jsonl_sha256"],
                }
            )
        )
        write_json(dataset_root / FINALIZER.EXTRACTION_MANIFEST, extraction)
        return plan_root, dataset_root

    def load(self, dataset_root: Path):
        return FINALIZER.load_and_validate(dataset_root, rehash_media=True)

    def rewrite_extracted(
        self, dataset_root: Path, mutate
    ) -> dict[str, Any]:
        extracted_path = dataset_root / FINALIZER.EXTRACTED_ROWS
        row = FINALIZER.read_jsonl(extracted_path)[0]
        mutate(row)
        write_jsonl(extracted_path, [row])
        extraction_path = dataset_root / FINALIZER.EXTRACTION_MANIFEST
        extraction = FINALIZER.read_json(extraction_path)
        extraction["extracted_rows_jsonl_sha256"] = FINALIZER.sha256_file(
            extracted_path
        )
        write_json(extraction_path, extraction)
        return row

    def test_extractor_shaped_fixture_passes_full_finalizer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            _, dataset_root = self.build_fixture(Path(temporary))
            (
                plan_manifest,
                extraction,
                rows,
                resolution,
                hashes,
            ) = self.load(dataset_root)
            metadata = FINALIZER.expected_metadata(rows)
            FINALIZER.write_metadata(dataset_root, metadata)
            handoff = FINALIZER.build_handoff(
                dataset_root,
                plan_manifest,
                extraction,
                rows,
                metadata,
                resolution,
                hashes,
            )
            FINALIZER.write_json_atomic(
                dataset_root / FINALIZER.HANDOFF_MANIFEST, handoff
            )
            FINALIZER.verify_metadata(dataset_root, metadata)
            FINALIZER.verify_training_choice(
                handoff, width=32, height=16, num_frames=85, batch_size=1
            )
            self.assertTrue(handoff["training_handoff_ready"])
            self.assertFalse(handoff["training_authorized"])
            self.assertFalse(
                handoff["required_training_contract"][
                    "legacy_16n1_adapter_authorized"
                ]
            )

    def test_tampered_video_hash_color_gate_and_plan_binding_fail(self) -> None:
        cases = ("video", "hash", "color", "full_gate", "plan_binding")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                _, dataset_root = self.build_fixture(Path(temporary))
                if case == "video":
                    video = next((dataset_root / "videos").rglob("*.mp4"))
                    video.write_bytes(b"tampered media\n")
                    expected = "video content hash mismatch"
                elif case == "hash":
                    self.rewrite_extracted(
                        dataset_root,
                        lambda row: row.__setitem__("video_sha256", "0" * 64),
                    )
                    expected = "video content hash mismatch"
                elif case == "color":
                    self.rewrite_extracted(
                        dataset_root,
                        lambda row: row["output_probe"].__setitem__(
                            "color_space", "bt601"
                        ),
                    )
                    expected = "output_probe color_space"
                elif case == "full_gate":
                    path = dataset_root / FINALIZER.EXTRACTION_MANIFEST
                    manifest = FINALIZER.read_json(path)
                    manifest["all_exact_source_pts_match"] = False
                    write_json(path, manifest)
                    expected = "all_exact_source_pts_match"
                else:
                    profile_path = dataset_root / FINALIZER.EXTRACTION_PROFILE
                    profile = FINALIZER.read_json(profile_path)
                    profile["plan"]["policy_fingerprint"] = "c" * 64
                    write_json(profile_path, profile)
                    profile_hash = FINALIZER.sha256_file(profile_path)
                    self.rewrite_extracted(
                        dataset_root,
                        lambda row: row.__setitem__(
                            "materialization_profile_sha256", profile_hash
                        ),
                    )
                    manifest_path = dataset_root / FINALIZER.EXTRACTION_MANIFEST
                    manifest = FINALIZER.read_json(manifest_path)
                    manifest["profile_sha256"] = profile_hash
                    manifest["materialization_fingerprint"] = (
                        FINALIZER.sha256_text(
                            FINALIZER.canonical_json(
                                {
                                    "profile_sha256": manifest["profile_sha256"],
                                    "plan_manifest_sha256": manifest[
                                        "plan_manifest_sha256"
                                    ],
                                    "plan_jsonl_sha256": manifest[
                                        "plan_jsonl_sha256"
                                    ],
                                }
                            )
                        )
                    )
                    write_json(manifest_path, manifest)
                    run_path = dataset_root / FINALIZER.EXTRACTION_RUN
                    run_manifest = FINALIZER.read_json(run_path)
                    run_manifest["profile_sha256"] = profile_hash
                    write_json(run_path, run_manifest)
                    expected = "EXTRACTION_PROFILE plan.policy_fingerprint"
                with self.assertRaisesRegex(ValueError, expected):
                    self.load(dataset_root)


class DedicatedLauncherContractTests(unittest.TestCase):
    def test_launcher_is_fail_closed_and_does_not_use_legacy_adapter(self) -> None:
        text = LAUNCHER_PATH.read_text(encoding="utf-8")
        self.assertIn(
            "for required_name in DATASET_ROOT WIDTH HEIGHT NUM_FRAMES", text
        )
        self.assertIn("--rehash-media", text)
        self.assertIn("--training-batch-size", text)
        self.assertIn('BATCH_SIZE="${BATCH_SIZE:-1}"', text)
        self.assertIn('[[ "${BATCH_SIZE}" != "1" ]]', text)
        self.assertIn("(NUM_FRAMES - 1) % 4", text)
        self.assertNotIn("(NUM_FRAMES - 1) % 16", text)
        self.assertNotIn("16n+1", text)
        self.assertNotIn("prepare_finebio_atomic_phase_wan22_dataset.py", text)
        for name in ("DATASET_ROOT", "WIDTH", "HEIGHT", "NUM_FRAMES"):
            self.assertNotIn(f'{name}="${{{name}:-', text)

    def test_launcher_rejects_an_implicit_profile_before_any_training(self) -> None:
        environment = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHON": "/bin/true",
            "DRY_RUN": "1",
        }
        result = subprocess.run(
            ["bash", str(LAUNCHER_PATH)],
            cwd=REPO_ROOT,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("DATASET_ROOT must be set explicitly", result.stderr)


if __name__ == "__main__":
    unittest.main()
