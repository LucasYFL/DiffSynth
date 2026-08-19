from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from examples.wanvideo.biolab_full import (
    build_finebio_atomic_phase_wan22_full_s3_native_resolution_comparison as comparison,
)
from examples.wanvideo.biolab_full import (
    regenerate_finebio_atomic_phase_ltx23_frozen_eval_media as recovery,
)
from examples.wanvideo.biolab_lora import (
    generate_finebio_atomic_phase_wan22_base as driver,
)


REPO = Path(__file__).resolve().parents[1]
FULL_ROOT = REPO / "examples/wanvideo/biolab_full"
LAUNCHER = (
    FULL_ROOT / "run_finebio_atomic_phase_wan22_full_s3_native_resolution_3seed_eval.sh"
)
BUILDER = (
    FULL_ROOT
    / "build_finebio_atomic_phase_wan22_full_s3_native_resolution_comparison.py"
)
STORYBOARDS = (
    FULL_ROOT / "build_finebio_atomic_phase_wan22_full_s3_visual_audit_storyboards.py"
)
LORA_LAUNCHER = (
    REPO / "examples/wanvideo/biolab_lora/"
    "run_finebio_atomic_phase_wan22_step2b_curriculum_s3_native_resolution_3seed_eval.sh"
)


class FakeModelConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FullInferenceDriverTests(unittest.TestCase):
    def args(self, **updates):
        values = {
            "model_base": Path("/models"),
            "model_id": "Wan-AI/Wan2.2-I2V-A14B",
            "tokenizer": Path("/models/tokenizer"),
            "source_manifest": Path("/data/recovered/manifest.json"),
            "source_verification": Path("/data/recovered/verification.json"),
            "lora_high_path": None,
            "lora_low_path": None,
            "lora_alpha": 1.0,
            "full_high_path": None,
            "full_low_path": None,
            "vram_limit": 80.0,
            "width": 512,
            "height": 384,
            "conditioning_policy": "stretch",
            "negative_prompt": "negative",
            "cfg_scale": 3.5,
            "switch_dit_boundary": 0.9,
            "steps": 40,
            "sigma_shift": 5.0,
            "tile_size": (30, 52),
            "tile_stride": (15, 26),
            "quality": 9,
            "seed_offset": 2,
        }
        values.update(updates)
        return argparse.Namespace(**values)

    def test_modes_preserve_base_and_partial_lora(self):
        self.assertEqual(driver.checkpoint_mode(self.args()), "base")
        self.assertEqual(
            driver.checkpoint_mode(
                self.args(lora_high_path=Path("/tmp/high-lora.safetensors"))
            ),
            "lora",
        )
        self.assertEqual(
            driver.checkpoint_mode(
                self.args(
                    full_high_path=Path("/tmp/high-full.safetensors"),
                    full_low_path=Path("/tmp/low-full.safetensors"),
                )
            ),
            "full_weight",
        )

    def test_full_pair_is_required_and_cannot_mix_with_lora(self):
        with self.assertRaisesRegex(ValueError, "requires both"):
            driver.checkpoint_mode(
                self.args(full_high_path=Path("/tmp/high-full.safetensors"))
            )
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            driver.checkpoint_mode(
                self.args(
                    lora_low_path=Path("/tmp/low-lora.safetensors"),
                    full_high_path=Path("/tmp/high-full.safetensors"),
                    full_low_path=Path("/tmp/low-full.safetensors"),
                )
            )

    def test_full_model_configs_are_high_low_t5_vae_in_order(self):
        args = self.args(
            full_high_path=Path("/tmp/high-full.safetensors"),
            full_low_path=Path("/tmp/low-full.safetensors"),
        )
        configs = driver.pipeline_model_configs(args, FakeModelConfig)
        self.assertEqual(len(configs), 4)
        self.assertEqual(
            [config.kwargs.get("path") for config in configs[:2]],
            ["/tmp/high-full.safetensors", "/tmp/low-full.safetensors"],
        )
        self.assertEqual(
            configs[2].kwargs["origin_file_pattern"],
            "models_t5_umt5-xxl-enc-bf16.pth",
        )
        self.assertEqual(configs[3].kwargs["origin_file_pattern"], "Wan2.1_VAE.pth")

    def test_legacy_base_dit_config_patterns_are_unchanged(self):
        configs = driver.pipeline_model_configs(self.args(), FakeModelConfig)
        self.assertEqual(
            [config.kwargs["origin_file_pattern"] for config in configs[:2]],
            [
                "high_noise_model/diffusion_pytorch_model*.safetensors",
                "low_noise_model/diffusion_pytorch_model*.safetensors",
            ],
        )

    def test_full_generation_provenance_is_explicit_and_lora_is_null(self):
        args = self.args(
            full_high_path=Path("/tmp/high-full.safetensors"),
            full_low_path=Path("/tmp/low-full.safetensors"),
        )
        config = driver.generation_config(args)
        self.assertEqual(config["model"]["variant"], "FineBio atomic-phase full weight")
        self.assertIsNone(config["lora"])
        self.assertEqual(
            config["full_weight"],
            {
                "high_noise": "/tmp/high-full.safetensors",
                "low_noise": "/tmp/low-full.safetensors",
            },
        )
        self.assertEqual(config["source_manifest"], "/data/recovered/manifest.json")
        self.assertEqual(
            config["source_verification"], "/data/recovered/verification.json"
        )

    def test_full_validation_does_not_require_unused_base_dit_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "Wan-AI/Wan2.2-I2V-A14B"
            tokenizer = model / "google/umt5-xxl"
            tokenizer.mkdir(parents=True)
            (model / "Wan2.1_VAE.pth").touch()
            (model / "models_t5_umt5-xxl-enc-bf16.pth").touch()
            (tokenizer / "tokenizer.json").touch()
            high = root / "high.safetensors"
            low = root / "low.safetensors"
            high.touch()
            low.touch()
            args = self.args(
                model_base=root,
                tokenizer=tokenizer,
                full_high_path=high,
                full_low_path=low,
            )
            driver.validate_models(args)


class RecoveryHardeningTests(unittest.TestCase):
    def test_output_root_is_confined_below_data(self):
        with tempfile.TemporaryDirectory() as directory:
            data_root = Path(directory) / "data"
            data_root.mkdir()
            original = recovery.DATA_ROOT
            try:
                recovery.DATA_ROOT = data_root
                expected = data_root / "recovered"
                self.assertEqual(recovery.validate_output_root(expected), expected)
                with self.assertRaisesRegex(ValueError, "must be a child"):
                    recovery.validate_output_root(data_root)
                with self.assertRaisesRegex(ValueError, "must be a child"):
                    recovery.validate_output_root(Path(directory) / "outside")
            finally:
                recovery.DATA_ROOT = original

    def test_nonempty_unowned_root_cannot_be_self_blessed(self):
        with tempfile.TemporaryDirectory() as directory:
            data_root = Path(directory) / "data"
            output = data_root / "untrusted"
            output.mkdir(parents=True)
            (output / "structurally-valid-looking.mp4").touch()
            original = recovery.DATA_ROOT
            try:
                recovery.DATA_ROOT = data_root
                args = argparse.Namespace(output=output, workers=1, overwrite=False)
                with self.assertRaisesRegex(ValueError, "Refusing non-empty"):
                    recovery.regenerate(args)
            finally:
                recovery.DATA_ROOT = original

    def test_symlink_escape_is_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = root / "data"
            outside = root / "outside"
            data_root.mkdir()
            outside.mkdir()
            link = data_root / "escape"
            link.symlink_to(outside, target_is_directory=True)
            original = recovery.DATA_ROOT
            try:
                recovery.DATA_ROOT = data_root
                with self.assertRaisesRegex(ValueError, "must be a child"):
                    recovery.validate_output_root(link)
            finally:
                recovery.DATA_ROOT = original

    def test_recovery_uses_lock_atomic_extraction_and_strong_authorities(self):
        source = (
            FULL_ROOT / "regenerate_finebio_atomic_phase_ltx23_frozen_eval_media.py"
        ).read_text()
        self.assertIn("fcntl.LOCK_EX", source)
        self.assertIn("TemporaryDirectory", source)
        self.assertIn("os.replace(source, destination)", source)
        self.assertIn("SOURCE_MEDIA_AUTHORITY", source)
        self.assertIn("frame_zero_jpeg_exact_replay", source)
        self.assertIn("historical_output_byte_identity", source)
        self.assertIn("path.is_symlink()", source)


class FullVisualizationContractTests(unittest.TestCase):
    def landing_fixture(self, root: Path):
        rows = []
        base_videos = {}
        for index in range(20):
            clip_id = f"clip_{index:02d}"
            effective_seeds = {
                str(offset): 1000 + index + offset for offset in range(3)
            }
            videos = {
                str(offset): {
                    variant: str(root / variant / str(offset) / f"{clip_id}.mp4")
                    for variant in comparison.VARIANT_ORDER
                }
                for offset in range(3)
            }
            rows.append(
                {
                    "split": "train" if index < 10 else "test",
                    "clip_id": clip_id,
                    "source_video_id": f"source_{index:02d}",
                    "seed": 1000 + index,
                    "effective_seeds": effective_seeds,
                    "videos": videos,
                    "ground_truth": str(root / "ground_truth" / f"{clip_id}.mp4"),
                    "input_image": str(root / "input" / f"{clip_id}.jpg"),
                    "num_frames": 81,
                    "protocol_title": "Protocol & verification",
                    "step_order": 1,
                    "total_steps": 2,
                    "phase_index": 1,
                    "phase_count": 1,
                    "atomic_actions": 3,
                    "prompt_words": 7,
                    "prompt": f"Prompt <{index}> & exact shared identity.",
                }
            )
            base_videos[clip_id] = {
                str(offset): str(root / "base" / str(offset) / f"{clip_id}.mp4")
                for offset in range(3)
            }
        return rows, base_videos

    def test_reference_style_landing_contract_and_javascript(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            page = root / "index.html"
            rows, base_videos = self.landing_fixture(root)
            document = comparison.landing_document(page, rows, base_videos)
            page.write_text(document, encoding="utf-8")
            contract = comparison.validate_landing_html(page, rows, base_videos)
            self.assertTrue(contract["complete"], contract["errors"])
            self.assertEqual(contract["video_elements"], 160)
            self.assertEqual(contract["default_visible_video_elements"], 80)
            self.assertEqual(contract["declared_generated_paths"], 420)
            self.assertEqual(
                contract["primary_variant_order"],
                ["original", "base", "curriculum_s3_512", "full_s3_512"],
            )
            self.assertEqual(
                document.count(">LoRA curriculum S3</figcaption>"), 20
            )
            self.assertEqual(
                document.count(">Full-weight curriculum S3</figcaption>"), 20
            )
            self.assertNotIn(">Curriculum S3 512</figcaption>", document)
            self.assertNotIn("compare-scroll", document)
            self.assertIn("@media(max-width:1100px)", document)
            self.assertIn("Prompt &lt;0&gt; &amp; exact shared identity.", document)
            node = shutil.which("node")
            if node:
                script = document.split("<script>", 1)[1].split("</script>", 1)[0]
                result = subprocess.run(
                    [node, "--check"],
                    input=script,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_reference_style_landing_rejects_seed_path_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            page = root / "index.html"
            rows, base_videos = self.landing_fixture(root)
            document = comparison.landing_document(page, rows, base_videos)
            expected = comparison.relative(page, base_videos["clip_00"]["2"])
            mutated = document.replace(
                f'data-src-2="{expected}"', 'data-src-2="broken.mp4"', 1
            )
            page.write_text(mutated, encoding="utf-8")
            contract = comparison.validate_landing_html(page, rows, base_videos)
            self.assertFalse(contract["complete"])
            self.assertTrue(
                any(
                    "base seed-path mapping mismatch" in error
                    for error in contract["errors"]
                ),
                contract["errors"],
            )

    def test_new_launcher_is_full_only_and_old_lora_launcher_remains(self):
        self.assertTrue(LORA_LAUNCHER.is_file())
        self.assertIn("--lora-high-path", LORA_LAUNCHER.read_text())
        launcher = LAUNCHER.read_text()
        self.assertIn("--full-high-path", launcher)
        self.assertIn("--full-low-path", launcher)
        self.assertNotIn("--lora-high-path", launcher)
        self.assertNotIn("--lora-low-path", launcher)
        self.assertIn("--source-manifest", launcher)
        self.assertIn("--source-verification", launcher)
        self.assertIn(
            "regenerate_finebio_atomic_phase_ltx23_frozen_eval_media.py", launcher
        )
        result = subprocess.run(
            ["bash", "-n", str(LAUNCHER)],
            cwd=REPO,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_six_arm_builder_and_storyboard_counts_are_frozen(self):
        builder = BUILDER.read_text()
        self.assertIn('"full_s3_512"', builder)
        self.assertIn("EXPECTED_GENERATED_MP4S = len(VARIANTS)", builder)
        self.assertIn("6 variants x 20 samples x 3 seeds", builder)
        self.assertIn('"base",', builder)
        self.assertIn('output / "extended_matrix.html"', builder)
        self.assertIn('output / "visualization_verification.json"', builder)
        self.assertIn("reference_epoch_card_responsive_4_2_1", builder)
        storyboards = STORYBOARDS.read_text()
        self.assertIn('    "full_s3_512",', storyboards)
        self.assertIn(
            'generated_mp4s_total"), "generated_mp4s_total") != 360', storyboards
        )
        self.assertIn(
            "SHEET_HEIGHT = HEADER_HEIGHT + len(VARIANT_ORDER) * CELL_HEIGHT",
            storyboards,
        )
        self.assertIn('"verified_source_videos": 360', storyboards)

    def test_recovery_contract_uses_data_root_and_preserves_legacy_defaults(self):
        recovery = (
            FULL_ROOT / "regenerate_finebio_atomic_phase_ltx23_frozen_eval_media.py"
        ).read_text()
        self.assertIn(
            "finebio_atomic_phase_ltx23_frozen_eval_20_16fps_512x384_v1",
            recovery,
        )
        self.assertIn(
            'FROZEN_MANIFEST: "596ff36022a62d8c75b3834539e5b05e',
            recovery,
        )
        self.assertIn("legacy._extract_one", recovery)
        driver_source = (
            REPO / "examples/wanvideo/biolab_lora/"
            "generate_finebio_atomic_phase_wan22_base.py"
        ).read_text()
        self.assertIn("default=SOURCE_MANIFEST", driver_source)
        self.assertIn("default=SOURCE_VERIFICATION", driver_source)
        self.assertIn(
            "conditioning selection and deterministic source recipe", driver_source
        )


if __name__ == "__main__":
    unittest.main()
