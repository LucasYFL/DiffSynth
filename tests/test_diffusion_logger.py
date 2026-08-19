from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from diffsynth.diffusion.logger import ModelLogger
from diffsynth.diffusion.parsers import add_output_config, add_training_config


class ModelLoggerProbeTests(unittest.TestCase):
    def test_disable_model_save_preserves_metrics_and_logger_close(self):
        accelerator = SimpleNamespace(
            is_main_process=True,
            wait_for_everyone=mock.Mock(),
            get_state_dict=mock.Mock(),
            unwrap_model=mock.Mock(),
            save=mock.Mock(),
        )
        metric_logger = mock.Mock()
        model = torch.nn.Linear(1, 1)

        with tempfile.TemporaryDirectory() as output_path:
            logger = ModelLogger(
                output_path=output_path,
                disable_model_save=True,
                enable_csv_log=True,
            )
            logger.loggers = [metric_logger]
            logger.loggers_initialized = True

            logger.on_step_end(
                accelerator,
                model,
                save_steps=1,
                train_loss=torch.tensor(2.5),
                step_time_seconds=4.0,
                samples_per_second=1.5,
                learning_rate=1e-6,
                gradient_norm=3.25,
                optimizer_step_skipped=0.0,
            )
            logger.on_epoch_end(accelerator, model, epoch_id=0)
            logger.on_training_end(accelerator, model, save_steps=2)
            self.assertEqual(list(Path(output_path).iterdir()), [])

        self.assertEqual(logger.num_steps, 1)
        self.assertEqual(
            metric_logger.log.call_args_list,
            [
                mock.call("loss", 2.5, 1),
                mock.call("train/loss", 2.5, 1),
                mock.call("train/step_time_seconds", 4.0, 1),
                mock.call("train/samples_per_second", 1.5, 1),
                mock.call("train/learning_rate", 1e-6, 1),
                mock.call("train/gradient_norm", 3.25, 1),
                mock.call("train/optimizer_step_skipped", 0.0, 1),
            ],
        )
        metric_logger.close.assert_called_once_with()
        accelerator.wait_for_everyone.assert_not_called()
        accelerator.get_state_dict.assert_not_called()
        accelerator.unwrap_model.assert_not_called()
        accelerator.save.assert_not_called()


class FiniteParameterGateTests(unittest.TestCase):
    def make_accelerator(self, gathered_statuses=None):
        def gather(value):
            if gathered_statuses is None:
                return value
            return torch.tensor(gathered_statuses, dtype=torch.int32)

        return SimpleNamespace(
            device=torch.device("cpu"),
            process_index=0,
            is_main_process=False,
            wait_for_everyone=mock.Mock(),
            gather=mock.Mock(side_effect=gather),
            get_state_dict=mock.Mock(),
            unwrap_model=mock.Mock(),
            save=mock.Mock(),
        )

    def test_finite_gate_runs_with_model_save_disabled_and_is_cached(self):
        accelerator = self.make_accelerator()
        logger = ModelLogger(
            output_path="/unused",
            disable_model_save=True,
            verify_trainable_parameters_finite=True,
        )
        logger.num_steps = 3
        model = torch.nn.Linear(2, 2)

        logger.on_training_end(accelerator, model)
        logger.save_model(accelerator, model, "unused.safetensors")

        self.assertEqual(logger.last_finite_verified_step, 3)
        accelerator.wait_for_everyone.assert_called_once_with()
        accelerator.gather.assert_called_once()
        accelerator.get_state_dict.assert_not_called()

    def test_finite_gate_rejects_nonfinite_standard_parameter(self):
        accelerator = self.make_accelerator()
        logger = ModelLogger(
            output_path="/unused",
            disable_model_save=True,
            verify_trainable_parameters_finite=True,
        )
        logger.num_steps = 4
        model = torch.nn.Linear(2, 2)
        model.weight.data[0, 0] = torch.nan

        with self.assertRaisesRegex(
            FloatingPointError,
            r"after step 4.*offending ranks=\[0\].*weight",
        ):
            logger.on_training_end(accelerator, model)

        accelerator.get_state_dict.assert_not_called()

    def test_finite_gate_uses_zero3_authoritative_ds_tensor(self):
        accelerator = self.make_accelerator()
        logger = ModelLogger(
            output_path="/unused",
            disable_model_save=True,
            verify_trainable_parameters_finite=True,
        )
        model = torch.nn.Linear(2, 2)
        model.weight.ds_tensor = torch.tensor([float("inf")])

        with self.assertRaisesRegex(FloatingPointError, "weight"):
            logger.on_training_end(accelerator, model)

    def test_finite_gate_reports_remote_nonfinite_rank(self):
        accelerator = self.make_accelerator([1, 0, 1])
        logger = ModelLogger(
            output_path="/unused",
            disable_model_save=True,
            verify_trainable_parameters_finite=True,
        )

        with self.assertRaisesRegex(
            FloatingPointError,
            r"offending ranks=\[1\]",
        ):
            logger.on_training_end(accelerator, torch.nn.Linear(1, 1))

    def test_empty_local_shard_still_participates_in_gather(self):
        accelerator = self.make_accelerator([0, 1])
        logger = ModelLogger(
            output_path="/unused",
            disable_model_save=True,
            verify_trainable_parameters_finite=True,
        )
        model = torch.nn.Linear(1, 1)
        model.requires_grad_(False)

        with self.assertRaisesRegex(
            FloatingPointError,
            "no local trainable parameter shards",
        ):
            logger.on_training_end(accelerator, model)

        accelerator.gather.assert_called_once()


class OutputParserTests(unittest.TestCase):
    def test_disable_model_save_is_opt_in(self):
        parser = add_output_config(argparse.ArgumentParser())

        self.assertFalse(parser.parse_args([]).disable_model_save)
        self.assertTrue(
            parser.parse_args(["--disable_model_save"]).disable_model_save,
        )


class TrainingParserTests(unittest.TestCase):
    def test_stability_controls_are_opt_in(self):
        parser = add_training_config(argparse.ArgumentParser())

        defaults = parser.parse_args([])
        self.assertFalse(defaults.fail_on_nonfinite_loss)
        self.assertFalse(defaults.true_constant_lr)
        self.assertIsNone(defaults.max_train_steps)
        self.assertIsNone(defaults.optimizer_param_group_max_numel)

        enabled = parser.parse_args([
            "--fail_on_nonfinite_loss",
            "--true_constant_lr",
            "--max_train_steps", "20",
            "--optimizer_param_group_max_numel", "500000000",
        ])
        self.assertTrue(enabled.fail_on_nonfinite_loss)
        self.assertTrue(enabled.true_constant_lr)
        self.assertEqual(enabled.max_train_steps, 20)
        self.assertEqual(enabled.optimizer_param_group_max_numel, 500_000_000)


if __name__ == "__main__":
    unittest.main()
