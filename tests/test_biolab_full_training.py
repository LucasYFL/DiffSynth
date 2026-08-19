from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from safetensors.torch import save_file
import torch
import yaml

from examples.wanvideo.biolab_full import (
    validate_wan_a14b_full_checkpoint as checkpoint_validator,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
FULL_ROOT = REPO_ROOT / "examples/wanvideo/biolab_full"
GENERIC_LAUNCHER = FULL_ROOT / "train_wan22_i2v_a14b_full.sh"
CURRICULUM_LAUNCHER = (
    FULL_ROOT
    / "run_finebio_atomic_phase_wan22_step2_v5_512x384_length_curriculum_i2v_a14b_full.sh"
)
CONFIG_VALIDATOR = FULL_ROOT / "validate_deepspeed_config.py"


class FullWeightConfigTests(unittest.TestCase):
    def test_zero3_profiles_are_six_process_bf16_and_gatherable(self):
        profiles = {
            "zero3": (
                FULL_ROOT / "accelerate_config_zero3_6gpu.yaml",
                "none",
                False,
            ),
            "zero3_cpu_offload": (
                FULL_ROOT / "accelerate_config_zero3_cpu_offload_6gpu.yaml",
                "cpu",
                True,
            ),
        }
        for profile, (accelerate_path, offload_device, cpu_checkpointing) in (
            profiles.items()
        ):
            with self.subTest(profile=profile):
                accelerate_config = yaml.safe_load(accelerate_path.read_text())
                self.assertEqual(accelerate_config["distributed_type"], "DEEPSPEED")
                self.assertNotIn("mixed_precision", accelerate_config)
                self.assertEqual(accelerate_config["num_processes"], 6)
                self.assertTrue(
                    accelerate_config["deepspeed_config"]["zero3_init_flag"],
                )
                deepspeed_path = (
                    REPO_ROOT
                    / accelerate_config["deepspeed_config"][
                        "deepspeed_config_file"
                    ]
                )
                deepspeed_config = json.loads(deepspeed_path.read_text())
                zero = deepspeed_config["zero_optimization"]
                self.assertTrue(deepspeed_config["bf16"]["enabled"])
                self.assertFalse(deepspeed_config["fp16"]["enabled"])

                self.assertEqual(zero["stage"], 3)
                self.assertTrue(
                    zero["stage3_gather_16bit_weights_on_model_save"],
                )
                self.assertEqual(
                    zero["offload_optimizer"]["device"], offload_device,
                )
                self.assertEqual(zero["offload_param"]["device"], offload_device)
                self.assertEqual(
                    deepspeed_config["activation_checkpointing"][
                        "cpu_checkpointing"
                    ],
                    cpu_checkpointing,
                )

    def test_cpu_offload_profiles_allow_client_adamw(self):
        for file_name in (
            "ds_zero2_cpu_offload_bf16.json",
            "ds_zero3_cpu_offload_bf16.json",
        ):
            with self.subTest(file_name=file_name):
                config = json.loads((FULL_ROOT / file_name).read_text())
                self.assertIs(
                    config["zero_force_ds_cpu_optimizer"],
                    False,
                )

    def test_config_validator_accepts_both_profiles(self):
        cases = (
            ("zero2", "accelerate_config_zero2_6gpu.yaml"),
            (
                "zero2_cpu_offload",
                "accelerate_config_zero2_cpu_offload_6gpu.yaml",
            ),
            ("zero3", "accelerate_config_zero3_6gpu.yaml"),
            (
                "zero3_cpu_offload",
                "accelerate_config_zero3_cpu_offload_6gpu.yaml",
            ),
        )
        for profile, file_name in cases:
            with self.subTest(profile=profile):
                result = subprocess.run(
                    [
                        sys.executable,
                        str(CONFIG_VALIDATOR),
                        "--profile",
                        profile,
                        "--accelerate-config",
                        str(FULL_ROOT / file_name),
                        "--expected-processes",
                        "6",
                    ],
                    cwd=REPO_ROOT,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)


class FullCheckpointValidatorTests(unittest.TestCase):
    def run_validator(self, tensor):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.safetensors"
            base_index = root / "model.safetensors.index.json"
            save_file({"weight": tensor}, checkpoint)
            base_index.write_text(
                json.dumps({"weight_map": {"weight": "shard.safetensors"}}),
                encoding="utf-8",
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            argv = [
                "validate_wan_a14b_full_checkpoint.py",
                "--checkpoint", str(checkpoint),
                "--base-index", str(base_index),
            ]
            with (
                mock.patch.object(checkpoint_validator, "EXPECTED_TENSORS", 1),
                mock.patch.object(checkpoint_validator, "EXPECTED_NUMEL", 2),
                mock.patch.object(checkpoint_validator, "EXPECTED_DTYPE", "F32"),
                mock.patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                status = checkpoint_validator.main()
            return status, stdout.getvalue(), stderr.getvalue()

    def test_full_checkpoint_validator_scans_finite_values(self):
        status, stdout, stderr = self.run_validator(
            torch.tensor([1.0, -2.0]),
        )

        self.assertEqual(status, 0, stderr)
        self.assertIn("finite_numel=2", stdout)

    def test_full_checkpoint_validator_rejects_nonfinite_payload(self):
        status, _, stderr = self.run_validator(
            torch.tensor([1.0, float("nan")]),
        )

        self.assertEqual(status, 2)
        self.assertIn(
            "checkpoint tensor contains non-finite values: weight",
            stderr,
        )


class FullWeightLauncherContractTests(unittest.TestCase):
    def test_shell_syntax_and_full_only_command(self):
        for launcher in (GENERIC_LAUNCHER, CURRICULUM_LAUNCHER):
            result = subprocess.run(
                ["bash", "-n", str(launcher)],
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

        generic = GENERIC_LAUNCHER.read_text()
        command = generic[generic.index("CMD=(") :]
        self.assertIn("--trainable_models dit", command)
        self.assertIn("--strict_resume_from_checkpoint", generic)
        self.assertIn("--initialize_model_on_cpu", generic)
        self.assertIn('FAIL_ON_NONFINITE_LOSS="${FAIL_ON_NONFINITE_LOSS:-1}"', generic)
        self.assertIn('TRUE_CONSTANT_LR="${TRUE_CONSTANT_LR:-1}"', generic)
        self.assertIn('LEARNING_RATE="${LEARNING_RATE:-1e-6}"', generic)
        self.assertIn('--max_train_steps "${MAX_TRAIN_STEPS}"', generic)
        self.assertIn("factor=1.0, total_iters=1", (REPO_ROOT / "diffsynth/diffusion/runner.py").read_text())
        self.assertIn("DEFAULT_OPTIMIZER_PARAM_GROUP_MAX_NUMEL=500000000", generic)
        self.assertIn('--optimizer_param_group_max_numel "${OPTIMIZER_PARAM_GROUP_MAX_NUMEL}"', generic)
        self.assertNotIn("--lora_base_model", command)
        self.assertNotIn("--lora_checkpoint", command)

    def test_curriculum_is_weights_only_and_training_state_is_disabled(self):
        curriculum = CURRICULUM_LAUNCHER.read_text()
        self.assertIn(
            "transition_semantics=full_weights_only_optimizer_scheduler_restart",
            curriculum,
        )
        self.assertIn('RESUME_FROM_CHECKPOINT="${warm_checkpoint}"', curriculum)
        self.assertIn("SAVE_TRAINING_STATE=0", curriculum)
        self.assertIn("exact_distributed_resume=disabled", curriculum)
        self.assertIn("ALLOW_UNVERIFIED_FP8_WITH_ZERO3", curriculum)
        self.assertIn('"learning_rate=1e-6"', curriculum)
        self.assertIn('"scheduler=true_constant_no_warmup"', curriculum)
        self.assertIn('FAIL_ON_NONFINITE_LOSS=1', curriculum)
    def test_curriculum_supervises_training_without_a_producer_pipe(self):
        curriculum = CURRICULUM_LAUNCHER.read_text()
        generic = GENERIC_LAUNCHER.read_text()

        self.assertIn(
            'exec >>"${ORCHESTRATOR_LOG}" 2>&1', curriculum,
        )
        self.assertIn(
            'setsid bash "${TRAIN}" >>"${stage_log}" 2>&1 &', curriculum,
        )
        self.assertNotIn('bash "${TRAIN}" 2>&1 | tee', curriculum)
        self.assertIn('kill -TERM -- "-${pgid}"', curriculum)
        self.assertIn('kill -KILL -- "-${pgid}"', curriculum)
        self.assertIn("trap 'handle_launcher_signal TERM 143' TERM", curriculum)
        self.assertIn('| tee -p -a "${stage_log}"', curriculum)
        self.assertIn('exec "${CMD[@]}"', generic)

    def test_curriculum_drains_clean_exit_and_guards_finalization_recovery(self):
        curriculum = CURRICULUM_LAUNCHER.read_text()

        self.assertIn("wait_for_active_training_group_exit", curriculum)
        self.assertIn('$2 !~ /^Z/', curriculum)
        self.assertIn('if (( training_status == 0 )); then', curriculum)
        self.assertNotIn(
            '(( training_status != 0 )) || training_status=1', curriculum,
        )
        self.assertIn(
            'FINALIZE_EXISTING_SUCCESSFUL_STAGE="${FINALIZE_EXISTING_SUCCESSFUL_STAGE:-0}"',
            curriculum,
        )
        self.assertIn(
            'Recovery requires an unfinalized stage with no final artifacts',
            curriculum,
        )
        self.assertIn(
            'grep -Fxq "training_metadata_sha256=${metadata_sha256}"',
            curriculum,
        )


    def test_dataset_guard_keeps_stage_loop_variables_local(self):
        curriculum = CURRICULUM_LAUNCHER.read_text()
        guard = curriculum.split(
            "assert_dataset_unchanged() {", 1,
        )[1].split("\n}", 1)[0]
        self.assertIn("local frame_limit expected", guard)
        self.assertIn("for frame_limit in 121 161 337", guard)

    def test_lora_curriculum_is_still_present(self):
        lora_launcher = (
            REPO_ROOT
            / "examples/wanvideo/biolab_lora/"
            "run_finebio_atomic_phase_wan22_step2_v5_512x384_length_curriculum_i2v_a14b_lora.sh"
        )
        self.assertTrue(lora_launcher.is_file())
        self.assertIn("--lora_checkpoint", lora_launcher.read_text())

    def test_stock_full_example_enables_checkpointing_before_offload(self):
        stock = (
            REPO_ROOT
            / "examples/wanvideo/model_training/full/Wan2.2-I2V-A14B.sh"
        ).read_text()
        self.assertEqual(stock.count("--use_gradient_checkpointing \\"), 2)
        self.assertEqual(stock.count("--use_gradient_checkpointing_offload"), 2)


if __name__ == "__main__":
    unittest.main()
