from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

import torch

import diffsynth.diffusion.training_module as training_module
from diffsynth.diffusion.training_module import DiffusionTrainingModule


class TinyTrainingModule(DiffusionTrainingModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 2, bias=False)


class ResumeFromCheckpointTests(unittest.TestCase):
    def test_non_zero3_resume_keeps_the_existing_load_path(self):
        module = TinyTrainingModule()
        checkpoint = {
            "layer.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        }

        with (
            mock.patch.object(
                training_module, "load_state_dict", return_value=checkpoint,
            ),
            mock.patch.object(
                training_module,
                "is_deepspeed_zero3_enabled",
                return_value=False,
            ),
        ):
            module.resume_from_checkpoint("weights.safetensors", None)

        torch.testing.assert_close(module.layer.weight, checkpoint["layer.weight"])

    def test_zero3_resume_gathers_and_loads_partitioned_parameters(self):
        module = TinyTrainingModule()
        checkpoint = {
            "weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        }
        gathered = []

        class GatheredParameters:
            def __init__(self, parameters, modifier_rank):
                gathered.append((list(parameters), modifier_rank))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

        fake_deepspeed = types.SimpleNamespace(
            zero=types.SimpleNamespace(GatheredParameters=GatheredParameters),
        )
        with (
            mock.patch.object(
                training_module, "load_state_dict", return_value=checkpoint,
            ),
            mock.patch.object(
                training_module,
                "is_deepspeed_zero3_enabled",
                return_value=True,
            ),
            mock.patch.object(torch.distributed, "get_rank", return_value=0),
            mock.patch.dict(sys.modules, {"deepspeed": fake_deepspeed}),
            mock.patch.object(
                module, "load_state_dict", side_effect=AssertionError(
                    "ordinary load_state_dict must not run under ZeRO-3",
                ),
            ),
        ):
            module.resume_from_checkpoint(
                "weights.safetensors", "layer.", strict_resume=True,
            )

        self.assertEqual(len(gathered), 1)
        self.assertEqual(gathered[0][1], 0)
        torch.testing.assert_close(module.layer.weight, checkpoint["weight"])

    def test_unexpected_keys_fail_before_loading(self):
        module = TinyTrainingModule()
        with mock.patch.object(
            training_module,
            "load_state_dict",
            return_value={"not_a_parameter": torch.tensor(1.0)},
        ):
            with self.assertRaisesRegex(ValueError, "1 keys are unexpected"):
                module.resume_from_checkpoint("weights.safetensors", None)

    def test_strict_resume_rejects_a_truncated_target_model(self):
        module = TinyTrainingModule()
        with mock.patch.object(
            training_module, "load_state_dict", return_value={},
        ):
            with self.assertRaisesRegex(
                ValueError, "1 target-model keys are missing",
            ):
                module.resume_from_checkpoint(
                    "weights.safetensors", "layer.", strict_resume=True,
                )

    def test_zero3_loader_errors_are_reported(self):
        module = TinyTrainingModule()
        checkpoint = {"layer.weight": torch.ones(3, 3)}

        class GatheredParameters:
            def __init__(self, parameters, modifier_rank):
                pass

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

        fake_deepspeed = types.SimpleNamespace(
            zero=types.SimpleNamespace(GatheredParameters=GatheredParameters),
        )
        with (
            mock.patch.object(
                training_module, "load_state_dict", return_value=checkpoint,
            ),
            mock.patch.object(
                training_module,
                "is_deepspeed_zero3_enabled",
                return_value=True,
            ),
            mock.patch.object(torch.distributed, "get_rank", return_value=0),
            mock.patch.dict(sys.modules, {"deepspeed": fake_deepspeed}),
        ):
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                module.resume_from_checkpoint("weights.safetensors", None)


if __name__ == "__main__":
    unittest.main()
