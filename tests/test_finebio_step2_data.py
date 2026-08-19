from __future__ import annotations

import fractions
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from diffsynth.core.data.operators import LoadVideo


REPO_ROOT = Path(__file__).resolve().parents[1]
PLANNER_PATH = (
    REPO_ROOT / "examples/wanvideo/biolab_lora/"
    "prepare_finebio_atomic_phase_wan22_step2_dataset.py"
)


def load_planner():
    module_name = "_finebio_atomic_phase_wan22_step2_dataset_test"
    spec = importlib.util.spec_from_file_location(module_name, PLANNER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import Step-2 planner: {PLANNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


PLANNER = load_planner()


def component(start_s: float, end_s: float, *, action_count: int = 1):
    actions = tuple(
        SimpleNamespace(annotation_id=f"{start_s}:{end_s}:{index}")
        for index in range(action_count)
    )
    return SimpleNamespace(start_s=start_s, end_s=end_s, actions=actions)


def atomic_action(annotation_id: str, start_s: float, end_s: float):
    return SimpleNamespace(
        annotation_id=annotation_id,
        start_s=start_s,
        end_s=end_s,
    )


def source_timing(*, num_frames: int = 400):
    first_pts = 0
    frame_pts_step = 1001
    last_pts = first_pts + (num_frames - 1) * frame_pts_step
    last_time_us = last_pts * PLANNER.MICROSECONDS // 30_000
    frame_duration_us = PLANNER.ceil_div(
        frame_pts_step * PLANNER.MICROSECONDS,
        30_000,
    )
    return PLANNER.SourceTiming(
        source_video_id="video",
        source_video_path=Path("/tmp/source.mp4"),
        first_frame_pts=first_pts,
        last_frame_pts=last_pts,
        last_frame_duration_pts=frame_pts_step,
        first_frame_time_us=0,
        last_frame_time_us=last_time_us,
        last_frame_duration_us=frame_duration_us,
        stream_duration_us=last_time_us + frame_duration_us,
        format_duration_us=last_time_us + frame_duration_us,
        num_frames=num_frames,
        r_frame_rate="30000/1001",
        avg_frame_rate="30000/1001",
        codec_name="h264",
        width=1920,
        height=1440,
        time_base="1/30000",
        nominal_last_frame_time_us=round((num_frames - 1) * 1001e6 / 30_000),
        tail_probe_start_us=0,
        tail_packet_count=1,
        full_packet_count=num_frames,
        full_pts_sha256=PLANNER.sha256_text(
            ",".join(
                str(first_pts + index * frame_pts_step) for index in range(num_frames)
            )
        ),
        file_size_bytes=1,
        file_mtime_ns=1,
    )


class FrameArithmeticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PLANNER.FramePolicy()
        self.policy.validate()

    def test_integer_microsecond_floor_and_ceil_boundaries(self) -> None:
        cases = (
            (-1, 0, 1),
            (0, 1, 1),
            (249_999, 1, 5),
            (250_000, 5, 5),
            (250_001, 5, 9),
            (4_999_999, 77, 81),
            (5_000_000, 81, 81),
            (5_000_001, 81, 85),
            (10_000_000, 161, 161),
        )
        for support_us, expected_floor, expected_ceil in cases:
            with self.subTest(support_us=support_us):
                floor_frames = PLANNER.floor_valid_frames_for_support(
                    support_us,
                    self.policy,
                )
                ceil_frames = PLANNER.ceil_valid_frames_for_support(
                    support_us,
                    self.policy,
                )
                self.assertEqual(floor_frames, expected_floor)
                self.assertEqual(ceil_frames, expected_ceil)
                for frames in (floor_frames, ceil_frames):
                    if frames:
                        self.assertEqual((frames - 1) % 4, 0)

        self.assertEqual(PLANNER.frame_support_us(81, self.policy), 5_000_000)
        self.assertEqual(PLANNER.frame_support_us(161, self.policy), 10_000_000)

    def test_round_down_frame_count_never_adds_frames(self) -> None:
        cases = {
            0: 0,
            1: 1,
            80: 77,
            81: 81,
            82: 81,
            83: 81,
            84: 81,
            85: 85,
            160: 157,
            161: 161,
            164: 161,
            165: 165,
        }
        for available, expected in cases.items():
            with self.subTest(available=available):
                actual = PLANNER.round_down_frame_count(available)
                self.assertEqual(actual, expected)
                self.assertLessEqual(actual, available)

    def test_source_pts_ceiling_selector_and_exclusive_boundary(self) -> None:
        timing = source_timing()
        self.assertEqual(timing.selected_source_frame_index(5_000_000), 150)
        self.assertEqual(timing.source_frame_pts(150), 150_150)
        self.assertEqual(timing.latest_ceiling_sample_before_us(5_000_000), 4_971_633)
        self.assertEqual(timing.latest_ceiling_sample_before_us(5_005_001), 5_005_000)

    def test_fractional_microsecond_eof_never_rounds_up(self) -> None:
        timing = source_timing(num_frames=2)
        self.assertEqual(timing.last_frame_sample_bound_us, 33_366)
        self.assertEqual(timing.selected_source_frame_index(33_366), 1)
        self.assertEqual(timing.selected_source_frame_index(33_367), 2)
        with self.assertRaisesRegex(ValueError, "out of range"):
            timing.source_frame_pts(2)


class CandidatePlacementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PLANNER.FramePolicy()
        self.timing = source_timing()

    def test_obstacle_index_preserves_half_open_boundaries(self) -> None:
        intervals = (
            PLANNER.ActionInterval("left", 1_000_000, 2_000_000),
            PLANNER.ActionInterval("right", 3_000_000, 5_000_000),
            PLANNER.ActionInterval("nested", 4_000_000, 6_000_000),
        )
        index = PLANNER.ActionObstacleIndex.from_intervals(intervals)
        self.assertFalse(index.overlaps(2_000_000, 3_000_000))
        self.assertTrue(index.overlaps(1_999_999, 2_000_000))
        self.assertTrue(index.overlaps(2_000_000, 3_000_001))
        self.assertEqual(index.latest_end_at_or_before(3_000_000), 2_000_000)
        self.assertEqual(index.earliest_start_at_or_after(2_000_000), 3_000_000)
        empty = PLANNER.ActionObstacleIndex.from_intervals(())
        self.assertFalse(empty.overlaps(0, 1))
        self.assertIsNone(empty.latest_end_at_or_before(0))
        self.assertIsNone(empty.earliest_start_at_or_after(0))

    def test_candidate_clamps_to_real_bounds_without_cutting_action(self) -> None:
        left_candidate = PLANNER.candidate_for(
            (component(2.0, 3.0),),
            0,
            0,
            0,
            12_000_000,
            self.policy,
            source_timing=self.timing,
        )
        self.assertIsNotNone(left_candidate)
        assert left_candidate is not None
        self.assertEqual(left_candidate.num_frames, 161)
        self.assertEqual(left_candidate.start_us, 0)
        self.assertEqual(left_candidate.last_frame_us, 10_000_000)
        self.assertLessEqual(left_candidate.start_us, left_candidate.action_start_us)
        self.assertGreaterEqual(
            left_candidate.last_frame_us,
            left_candidate.action_end_us,
        )

        right_candidate = PLANNER.candidate_for(
            (component(11.0, 11.8),),
            0,
            0,
            0,
            12_000_000,
            self.policy,
            source_timing=self.timing,
        )
        self.assertIsNotNone(right_candidate)
        assert right_candidate is not None
        self.assertEqual(right_candidate.num_frames, 161)
        self.assertEqual(right_candidate.start_us, 2_000_000)
        self.assertEqual(right_candidate.last_frame_us, 12_000_000)
        self.assertLessEqual(
            right_candidate.start_us,
            right_candidate.action_start_us,
        )
        self.assertGreaterEqual(
            right_candidate.last_frame_us,
            right_candidate.action_end_us,
        )

    def test_candidate_rejects_when_real_support_cannot_contain_action(self) -> None:
        candidate = PLANNER.candidate_for(
            (component(0.0, 5.000001),),
            0,
            0,
            0,
            5_100_000,
            self.policy,
            source_timing=self.timing,
        )
        self.assertIsNone(candidate)

        too_short = PLANNER.candidate_for(
            (component(1.0, 1.1),),
            0,
            0,
            0,
            4_999_999,
            self.policy,
            source_timing=self.timing,
        )
        self.assertIsNone(too_short)

    def test_candidate_respects_hard_merge_gap(self) -> None:
        components = (component(0.0, 1.0), component(5.0, 6.0))
        self.assertIsNone(
            PLANNER.candidate_for(
                components,
                0,
                1,
                0,
                12_000_000,
                PLANNER.FramePolicy(max_merge_gap_us=3_000_000),
                source_timing=self.timing,
            )
        )
        self.assertIsNotNone(
            PLANNER.candidate_for(
                components,
                0,
                1,
                0,
                12_000_000,
                PLANNER.FramePolicy(max_merge_gap_us=4_000_000),
                source_timing=self.timing,
            )
        )

    def test_excluded_next_action_boundary_is_exclusive(self) -> None:
        touching_sampling_boundary = (
            component(0.1, 1.0),
            component(5.0, 6.0),
        )
        candidate = PLANNER.candidate_for(
            touching_sampling_boundary,
            0,
            0,
            0,
            12_000_000,
            self.policy,
            source_timing=self.timing,
        )
        self.assertIsNone(candidate)

        sample_safe_boundary = (
            component(0.1, 1.0),
            component(5.1, 6.0),
        )
        self.assertIsNotNone(
            PLANNER.candidate_for(
                sample_safe_boundary,
                0,
                0,
                0,
                12_000_000,
                self.policy,
                source_timing=self.timing,
            )
        )

    def test_rejected_source_action_is_a_hard_obstacle(self) -> None:
        members = (component(0.1, 1.0),)

        def fit(interval):
            return PLANNER.candidate_for(
                members,
                0,
                0,
                0,
                12_000_000,
                self.policy,
                (interval,),
                source_timing=self.timing,
            )

        blocked = PLANNER.ActionInterval(
            annotation_id="blocked",
            start_us=5_000_000,
            end_us=6_000_000,
        )
        self.assertIsNone(fit(blocked))
        safe = PLANNER.ActionInterval(
            annotation_id="safe",
            start_us=5_100_000,
            end_us=6_000_000,
        )
        self.assertIsNotNone(fit(safe))

    def test_physical_source_pts_controls_exclusive_next_boundary(self) -> None:
        timing = source_timing()
        blocked_components = (
            component(0.1, 1.0),
            component(5.005000, 6.0),
        )
        self.assertIsNone(
            PLANNER.candidate_for(
                blocked_components,
                0,
                0,
                0,
                12_000_000,
                self.policy,
                source_timing=timing,
            )
        )
        safe_components = (
            component(0.1, 1.0),
            component(5.005001, 6.0),
        )
        self.assertIsNotNone(
            PLANNER.candidate_for(
                safe_components,
                0,
                0,
                0,
                12_000_000,
                self.policy,
                source_timing=timing,
            )
        )


class LabelPurityValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PLANNER.FramePolicy()
        self.timing = source_timing()
        self.selected_source_indices = [
            self.timing.selected_source_frame_index(index * 62_500)
            for index in range(81)
        ]
        time_base = self.timing.time_base_fraction
        self.max_selection_drift_s = float(
            max(
                fractions.Fraction(
                    self.timing.source_frame_pts(source_index)
                    * time_base.numerator
                    * PLANNER.MICROSECONDS,
                    time_base.denominator,
                )
                - output_index * 62_500
                for output_index, source_index in enumerate(
                    self.selected_source_indices
                )
            )
            / PLANNER.MICROSECONDS
        )
        self.row = {
            "clip_id": "clip",
            "schema_version": PLANNER.SCHEMA_VERSION,
            "policy_version": PLANNER.POLICY_VERSION,
            "num_frames": 81,
            "temporal_support_s": 5.0,
            "policy_fingerprint": PLANNER.frame_policy_fingerprint(self.policy),
            "clip_start_s": 0.0,
            "last_frame_time_s": 5.0,
            "source_last_real_frame_time_s": PLANNER.us_to_seconds(
                self.timing.last_frame_sample_bound_us
            ),
            "source_read_end_s": PLANNER.us_to_seconds(
                self.timing.source_frame_end_ceil_us(self.selected_source_indices[-1])
            ),
            "source_read_reaches_media_end": False,
            "source_media_end_exclusive_s": PLANNER.us_to_seconds(
                self.timing.media_end_exclusive_us
            ),
            "source_sample_selection": self.policy.source_sample_selection,
            "source_video_path": str(self.timing.source_video_path.resolve()),
            "source_pts_model": "affine_cfr_raw_integer_pts",
            "source_extraction_requirement": "select_exact_planned_raw_pts_not_fps_filter",
            "source_read_end_authority": "selected_raw_pts_plus_packet_duration",
            "source_time_base": self.timing.time_base,
            "source_first_frame_pts": self.timing.first_frame_pts,
            "source_full_pts_sha256": self.timing.full_pts_sha256,
            "source_last_frame_pts": self.timing.last_frame_pts,
            "source_last_frame_duration_pts": self.timing.last_frame_duration_pts,
            "source_frame_pts_step": self.timing.frame_pts_step,
            "source_first_selected_frame_index": self.selected_source_indices[0],
            "source_last_selected_frame_index": self.selected_source_indices[-1],
            "source_first_selected_pts": self.timing.source_frame_pts(
                self.selected_source_indices[0]
            ),
            "source_last_selected_pts": self.timing.source_frame_pts(
                self.selected_source_indices[-1]
            ),
            "source_first_selected_time_s": float(
                fractions.Fraction(
                    self.timing.source_frame_pts(self.selected_source_indices[0])
                )
                * self.timing.time_base_fraction
            ),
            "source_last_selected_time_s": float(
                fractions.Fraction(
                    self.timing.source_frame_pts(self.selected_source_indices[-1])
                )
                * self.timing.time_base_fraction
            ),
            "source_selection_max_drift_s": self.max_selection_drift_s,
            "source_selected_frame_indices_sha256": PLANNER.sha256_text(
                ",".join(str(index) for index in self.selected_source_indices)
            ),
            "max_internal_gap_s": 0.0,
            "source_video_id": "video",
            "atomic_actions": [
                {
                    "annotation_id": "kept",
                    "relative_start_s": 0.1,
                    "relative_end_s": 1.0,
                },
            ],
            "temporal_padding": False,
            "temporal_padding_frames": 0,
        }

    def test_validator_rejects_unlisted_action_on_sample_grid(self) -> None:
        kept = atomic_action("kept", 0.1, 1.0)
        blocked = atomic_action(
            "blocked",
            5.0,
            6.0,
        )
        with self.assertRaisesRegex(
            ValueError,
            r"sample grid hits unlisted source action blocked",
        ):
            PLANNER.validate_plan_rows(
                [self.row],
                self.policy,
                {"video": (kept, blocked)},
                {"video": self.timing},
            )

        physical_blocked = atomic_action(
            "physical-blocked",
            5.000001,
            6.0,
        )
        with self.assertRaisesRegex(
            ValueError,
            r"physical source PTS grid hits unlisted action physical-blocked",
        ):
            PLANNER.validate_plan_rows(
                [self.row],
                self.policy,
                {"video": (kept, physical_blocked)},
                {"video": self.timing},
            )

        safe = atomic_action(
            "safe",
            5.005001,
            6.0,
        )
        PLANNER.validate_plan_rows(
            [self.row],
            self.policy,
            {"video": (kept, safe)},
            {"video": self.timing},
        )


class PartialPartitionTests(unittest.TestCase):
    def test_partial_dp_covers_each_component_at_most_once(self) -> None:
        components = (
            component(0.1, 1.0),
            component(5.1, 27.0, action_count=3),
            component(32.0, 33.0),
        )
        groups, rejected, candidates = PLANNER.partition_with_rejection(
            components,
            0,
            50_000_000,
            PLANNER.FramePolicy(),
            source_timing=source_timing(num_frames=2_000),
        )

        self.assertEqual(
            [(group.start_index, group.end_index) for group in groups],
            [(0, 0), (2, 2)],
        )
        self.assertEqual(rejected, [1])
        self.assertIn((0, 0), candidates)
        self.assertNotIn((1, 1), candidates)
        self.assertIn((2, 2), candidates)

        covered = [
            index
            for group in groups
            for index in range(group.start_index, group.end_index + 1)
        ]
        self.assertEqual(len(covered), len(set(covered)))
        self.assertTrue(set(covered).isdisjoint(rejected))
        self.assertEqual(set(covered) | set(rejected), set(range(len(components))))


class LoadVideoVariableLengthTests(unittest.TestCase):
    class FakeReader:
        def __init__(self, frame_count: int):
            self.frame_count = frame_count
            self.requested: list[int] = []
            self.closed = False

        def count_frames(self) -> int:
            return self.frame_count

        def get_meta_data(self) -> dict[str, float]:
            return {"fps": 16.0}

        def get_data(self, frame_id: int) -> np.ndarray:
            self.requested.append(frame_id)
            return np.full((2, 2, 3), frame_id % 256, dtype=np.uint8)

        def close(self) -> None:
            self.closed = True

    def test_loader_rounds_down_variable_lengths_without_cloning(self) -> None:
        expected_lengths = {
            80: 77,
            81: 81,
            82: 81,
            84: 81,
            85: 85,
            160: 157,
            161: 161,
            165: 161,
        }
        for available, expected in expected_lengths.items():
            with self.subTest(available=available):
                reader = self.FakeReader(available)
                loader = LoadVideo(
                    num_frames=161,
                    time_division_factor=4,
                    time_division_remainder=1,
                    frame_processor=lambda frame: frame,
                )
                loader.get_reader = lambda _path, current=reader: current
                frames = loader("unused.mp4")

                self.assertEqual(len(frames), expected)
                self.assertEqual(reader.requested, list(range(expected)))
                self.assertEqual(len(reader.requested), len(set(reader.requested)))
                self.assertLess(max(reader.requested), available)
                self.assertTrue(reader.closed)


if __name__ == "__main__":
    unittest.main()
