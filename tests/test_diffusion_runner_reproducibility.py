from __future__ import annotations

import ast
import copy
import json
import os
import random
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from accelerate import skip_first_batches
from accelerate.data_loader import prepare_data_loader

from diffsynth.diffusion.runner import (
    CachedShapeBatchSampler,
    EpochRandomSampler,
    OnlineFrameBucketSampler,
    _distributed_tqdm,
    _capture_rng_state,
    _restore_rng_state,
    _seed_dataloader_generator,
    _sha256_json,
    _validate_rank_cursor_agreement,
    build_run_contract,
    build_sized_optimizer_param_groups,
    nonfinite_loss_ranks,
    resolve_activation_checkpoint_cpu_offload,
    run_validation_task,
    save_training_args,
    sampler_state_for_manifest,
    validate_activation_checkpoint_offload_config,
    validate_frame_bucketed_inline_validation,
    validate_training_state_manifest,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
STEP2_LAUNCHER = (
    REPO_ROOT
    / "examples/wanvideo/biolab_lora/"
    "run_finebio_atomic_phase_wan22_step2_v5_i2v_a14b_lora.sh"
)
WAN_LAUNCHER = (
    REPO_ROOT
    / "examples/wanvideo/biolab_lora/train_wan22_i2v_a14b_lora.sh"
)


class MetadataDataset(torch.utils.data.Dataset):
    load_from_cache = False
    metadata_path = None
    repeat = 1

    def __init__(self, rows):
        self.data = rows
        self.decoded_indices = []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        self.decoded_indices.append(index)
        return index


def make_rows(count):
    return [
        {
            "clip_id": f"clip-{index:05d}",
            "num_frames": 81 + 4 * (index % 64),
        }
        for index in range(count)
    ]


class OnlineFrameBucketSamplerTests(unittest.TestCase):
    def test_authoritative_lengths_must_be_positive_4n_plus_1(self):
        for row, message in (
            ({"clip_id": "missing"}, "missing authoritative num_frames"),
            ({"clip_id": "zero", "num_frames": 0}, "positive 4n\\+1"),
            ({"clip_id": "invalid", "num_frames": 82}, "positive 4n\\+1"),
        ):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, message):
                    OnlineFrameBucketSampler(
                        MetadataDataset([row]), world_size=6, seed=17,
                    )

    def test_4895_rows_have_one_global_duplicate_and_816_per_rank(self):
        dataset = MetadataDataset(make_rows(4_895))
        sampler = OnlineFrameBucketSampler(dataset, world_size=6, seed=17)
        ledger = sampler.ledger()

        self.assertEqual(len(sampler), 4_896)
        self.assertEqual(
            ledger["per_rank_counts"],
            {str(rank): 816 for rank in range(6)},
        )
        self.assertEqual(len(ledger["padding_duplicates"]), 1)
        self.assertEqual(len(ledger["duplicated_clip_ids"]), 1)
        counts = Counter(sample["dataset_index"] for sample in ledger["samples"])
        self.assertEqual(sum(count > 1 for count in counts.values()), 1)
        self.assertEqual(sorted(counts.values()).count(2), 1)
        self.assertEqual(len(counts), 4_895)

    def test_seed_and_epoch_are_deterministic_and_distinct(self):
        dataset = MetadataDataset(make_rows(257))
        first = OnlineFrameBucketSampler(dataset, world_size=6, seed=17)
        second = OnlineFrameBucketSampler(dataset, world_size=6, seed=17)
        self.assertEqual(first.plan(), second.plan())
        self.assertEqual(first.plan_sha256, second.plan_sha256)

        first.set_epoch(1)
        second.set_epoch(1)
        self.assertEqual(first.plan(), second.plan())
        self.assertNotEqual(first.plan_sha256, OnlineFrameBucketSampler(
            dataset, world_size=6, seed=17,
        ).ledger()["plan_sha256"])
        different_seed = OnlineFrameBucketSampler(
            dataset, world_size=6, seed=18,
        )
        self.assertNotEqual(first.plan(), different_seed.plan())

    def test_remainders_are_similar_but_group_order_is_globally_shuffled(self):
        rows = []
        for bucket in range(49):
            for item in range(7):
                rows.append({
                    "clip_id": f"bucket-{bucket:02d}-{item}",
                    "num_frames": 81 + 4 * bucket,
                })
        sampler = OnlineFrameBucketSampler(
            MetadataDataset(rows), world_size=6, seed=17,
        )
        samples = sampler.ledger()["samples"]
        groups = [samples[start:start + 6] for start in range(0, len(samples), 6)]
        mixed_groups = [
            group for group in groups
            if len({sample["num_frames"] for sample in group}) > 1
        ]
        self.assertTrue(mixed_groups)
        self.assertTrue(all(
            max(sample["num_frames"] for sample in group)
            - min(sample["num_frames"] for sample in group)
            <= 20
            for group in mixed_groups
        ))
        group_minima = [min(sample["num_frames"] for sample in group) for group in groups]
        self.assertNotEqual(group_minima, sorted(group_minima))
        self.assertNotEqual(group_minima, sorted(group_minima, reverse=True))

    def test_accelerate_114_virtual_sharding_adds_no_hidden_duplicates(self):
        dataset = MetadataDataset(make_rows(4_895))
        sampler = OnlineFrameBucketSampler(dataset, world_size=6, seed=17)
        global_order = sampler.plan()
        per_rank = []
        for rank in range(6):
            dataloader = torch.utils.data.DataLoader(
                dataset, batch_size=1, sampler=sampler,
            )
            sharded = prepare_data_loader(
                dataloader,
                num_processes=6,
                process_index=rank,
                even_batches=False,
                put_on_device=False,
            )
            sharded.set_epoch(0)
            per_rank.append([
                int(batch.item()) for batch in sharded
            ])

        self.assertEqual([len(indices) for indices in per_rank], [816] * 6)
        reconstructed = [
            per_rank[rank][step]
            for step in range(816)
            for rank in range(6)
        ]
        self.assertEqual(reconstructed, global_order)
        self.assertEqual(
            sum(count - 1 for count in Counter(reconstructed).values()),
            1,
        )

    def test_skip_first_batches_does_not_decode_skipped_samples(self):
        dataset = MetadataDataset(make_rows(24))
        sampler = OnlineFrameBucketSampler(dataset, world_size=1, seed=17)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=1, sampler=sampler, num_workers=0,
        )
        prepared = prepare_data_loader(
            dataloader,
            num_processes=1,
            process_index=0,
            even_batches=False,
            put_on_device=False,
        )
        prepared.set_epoch(0)
        skipped = skip_first_batches(prepared, num_batches=7)
        skipped.set_epoch(0)
        remaining = [int(batch.item()) for batch in skipped]
        self.assertEqual(remaining, sampler.plan()[7:])
        self.assertEqual(dataset.decoded_indices, sampler.plan()[7:])


class AdaptiveActivationOffloadTests(unittest.TestCase):
    def test_wan_eval_uses_local_frames_without_synchronizing(self):
        train_path = (
            REPO_ROOT / "examples/wanvideo/model_training/train.py"
        )
        tree = ast.parse(train_path.read_text())
        wan_module = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "WanTrainingModule"
        )
        method = next(
            node for node in wan_module.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "get_pipeline_inputs"
        )
        synchronize = mock.Mock(return_value=9)
        namespace = {
            "synchronized_max_num_frames": synchronize,
            "resolve_activation_checkpoint_cpu_offload": (
                lambda enabled, offload, threshold, frames:
                enabled and offload and frames >= threshold
            ),
        }
        exec(compile(ast.Module([method], []), str(train_path), "exec"), namespace)
        module = SimpleNamespace(
            training=False,
            pipe=SimpleNamespace(device="cpu"),
            use_gradient_checkpointing=True,
            use_gradient_checkpointing_offload=True,
            gradient_checkpointing_offload_min_frames=9,
            _logged_activation_checkpoint_offload_modes={False},
            extra_inputs=[],
            max_timestep_boundary=1.0,
            min_timestep_boundary=0.0,
            parse_extra_inputs=lambda data, extra, shared: shared,
        )
        data = {
            "prompt": "test",
            "video": [SimpleNamespace(size=(16, 16)) for _ in range(5)],
        }

        inputs, _, _ = namespace["get_pipeline_inputs"](module, data)

        synchronize.assert_not_called()
        self.assertEqual(inputs["num_frames"], 5)
        self.assertFalse(inputs["use_gradient_checkpointing_offload"])

    def test_resolver_is_inclusive_and_none_preserves_static_offload(self):
        self.assertTrue(resolve_activation_checkpoint_cpu_offload(
            True, True, None, 81,
        ))
        self.assertFalse(resolve_activation_checkpoint_cpu_offload(
            True, True, 297, 289,
        ))
        self.assertTrue(resolve_activation_checkpoint_cpu_offload(
            True, True, 297, 297,
        ))
        self.assertFalse(resolve_activation_checkpoint_cpu_offload(
            True, False, None, 333,
        ))

    def test_invalid_activation_offload_combinations_fail_closed(self):
        for config, message in (
            ((False, True, None), "requires gradient checkpointing"),
            ((True, False, 297), "requires gradient checkpointing and"),
            ((False, False, 297), "requires gradient checkpointing and"),
            ((True, True, 0), "positive integer"),
            ((True, True, 1.5), "positive integer"),
        ):
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, message):
                    validate_activation_checkpoint_offload_config(*config)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            resolve_activation_checkpoint_cpu_offload(
                True, True, 297, 0,
            )

    def test_frame_bucketed_inline_validation_requires_even_rank_counts(self):
        validate_frame_bucketed_inline_validation(
            True, list(range(570)), 6,
        )
        with self.assertRaisesRegex(ValueError, "divisible"):
            validate_frame_bucketed_inline_validation(
                True, list(range(571)), 6,
            )
        validate_frame_bucketed_inline_validation(
            False, list(range(571)), 6,
        )


class LoaderRngResumeTests(unittest.TestCase):
    def make_loader(self, dataset, epoch):
        sampler = EpochRandomSampler(dataset, seed=17)
        sampler.set_epoch(epoch)
        generator = torch.Generator()
        _seed_dataloader_generator(generator, 17, epoch)
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            sampler=sampler,
            num_workers=0,
            generator=generator,
        )

    def test_recreated_skipped_iterator_does_not_shift_loss_rng(self):
        torch.manual_seed(1234)
        uninterrupted_dataset = MetadataDataset(make_rows(18))
        uninterrupted = [
            (int(batch.item()), float(torch.rand(())))
            for batch in self.make_loader(uninterrupted_dataset, epoch=2)
        ]

        torch.manual_seed(1234)
        first_dataset = MetadataDataset(make_rows(18))
        first_iterator = iter(self.make_loader(first_dataset, epoch=2))
        resumed = []
        for _ in range(7):
            batch = next(first_iterator)
            resumed.append((int(batch.item()), float(torch.rand(()))))
        saved_rng = _capture_rng_state()

        recreated_dataset = MetadataDataset(make_rows(18))
        recreated = self.make_loader(recreated_dataset, epoch=2)
        skipped = skip_first_batches(recreated, num_batches=7)
        _restore_rng_state(saved_rng)
        resumed.extend(
            (int(batch.item()), float(torch.rand(())))
            for batch in skipped
        )

        self.assertEqual(resumed, uninterrupted)
        self.assertEqual(
            recreated_dataset.decoded_indices,
            [index for index, _ in uninterrupted[7:]],
        )

    def test_cached_shape_epoch_plan_changes_when_set_explicitly(self):
        cached_paths = [f"sample-{index}.pth" for index in range(24)]

        class CachedDataset:
            cached_data = cached_paths

            def __len__(self):
                return len(self.cached_data)

        with mock.patch(
            "diffsynth.diffusion.runner.cached_tensor_storage_signature",
            return_value=(1,),
        ):
            sampler = CachedShapeBatchSampler(
                CachedDataset(), batch_size=2, shuffle=True, seed=17,
            )
            sampler.set_epoch(0)
            first_hash = sampler_state_for_manifest(sampler)["plan_sha256"]
            sampler.set_epoch(1)
            second_hash = sampler_state_for_manifest(sampler)["plan_sha256"]
        self.assertNotEqual(first_hash, second_hash)


class RandomValidationModel(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.child = torch.nn.Dropout()
        self.fail = fail

    def forward(self, data):
        random.random()
        np.random.random()
        torch.rand(())
        if self.fail:
            raise RuntimeError("validation failed")
        return torch.as_tensor(data).float().mean()


class ExplodingNonTtySink:
    def isatty(self):
        return False

    def write(self, _value):
        raise BrokenPipeError(32, "simulated closed output pipe")

    def flush(self):
        raise BrokenPipeError(32, "simulated closed output pipe")


class RecordingTtySink:
    def __init__(self):
        self.writes = []

    def isatty(self):
        return True

    def write(self, value):
        self.writes.append(value)

    def flush(self):
        return None


class ProgressBarSafetyTests(unittest.TestCase):
    def test_main_rank_does_not_write_to_non_tty_sink(self):
        sink = ExplodingNonTtySink()
        accelerator = SimpleNamespace(is_main_process=True)

        values = list(_distributed_tqdm(range(2), accelerator, file=sink))

        self.assertEqual(values, [0, 1])

    def test_main_rank_keeps_progress_for_interactive_tty(self):
        sink = RecordingTtySink()
        accelerator = SimpleNamespace(is_main_process=True)

        values = list(
            _distributed_tqdm(
                range(2), accelerator, file=sink, mininterval=0, miniters=1,
            ),
        )

        self.assertEqual(values, [0, 1])
        self.assertTrue(sink.writes)

    def test_non_main_rank_never_writes_even_to_tty(self):
        sink = RecordingTtySink()
        accelerator = SimpleNamespace(is_main_process=False)

        values = list(_distributed_tqdm(range(2), accelerator, file=sink))

        self.assertEqual(values, [0, 1])
        self.assertEqual(sink.writes, [])


class ValidationIsolationTests(unittest.TestCase):
    def setUp(self):
        self.accelerator = SimpleNamespace(
            is_main_process=False,
            gather_for_metrics=lambda value: value,
        )
        self.logger = SimpleNamespace(on_validation_end=lambda *args: None)

    def assert_rng_and_modes_restored(self, fail):
        random.seed(11)
        np.random.seed(12)
        torch.manual_seed(13)
        model = RandomValidationModel(fail=fail)
        model.train()
        model.child.eval()
        initial_modes = [module.training for module in model.modules()]
        initial_rng = _capture_rng_state()

        _restore_rng_state(initial_rng)
        expected = (random.random(), np.random.random(), torch.rand(()))
        _restore_rng_state(initial_rng)
        if fail:
            with self.assertRaisesRegex(RuntimeError, "validation failed"):
                run_validation_task(
                    self.accelerator, [torch.tensor([1.0])], model, self.logger,
                )
        else:
            run_validation_task(
                self.accelerator, [torch.tensor([1.0])], model, self.logger,
            )
        actual = (random.random(), np.random.random(), torch.rand(()))

        self.assertEqual(actual[0], expected[0])
        self.assertEqual(actual[1], expected[1])
        torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)
        self.assertEqual(
            [module.training for module in model.modules()],
            initial_modes,
        )

    def test_validation_restores_rng_and_mixed_train_eval_modes(self):
        self.assert_rng_and_modes_restored(fail=False)

    def test_validation_restores_rng_and_modes_on_exception(self):
        self.assert_rng_and_modes_restored(fail=True)


class TrainingStateCompatibilityTests(unittest.TestCase):
    def make_contract(self, **overrides):
        values = {
            "task": "sft",
            "model_paths": None,
            "model_id_with_origin_paths": (
                "Wan-AI/Wan2.2-I2V-A14B:"
                "high_noise_model/diffusion_pytorch_model*.safetensors"
            ),
            "tokenizer_path": "models/Wan-AI/Wan2.2-I2V-A14B/google/umt5-xxl",
            "audio_processor_path": None,
            "trainable_models": None,
            "lora_base_model": "dit",
            "lora_target_modules": "q,k,v,o,ffn.0,ffn.2",
            "lora_rank": 128,
            "lora_alpha": 128,
            "lora_dropout": 0.0,
            "preset_lora_path": None,
            "preset_lora_model": None,
            "fp8_models": None,
            "offload_models": None,
            "dataset_base_path": "/data/finebio-step2",
            "dataset_metadata_path": "/data/finebio-step2/metadata_train.csv",
            "validation_dataset_metadata_path": None,
            "dataset_repeat": 1,
            "data_file_keys": "video",
            "width": 832,
            "height": 480,
            "max_pixels": 399360,
            "num_frames": 337,
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "seed": 17,
            "data_seed": 17,
            "customized_optimizer": None,
            "learning_rate": 1e-4,
            "weight_decay": 0.01,
            "min_timestep_boundary": 0.0,
            "max_timestep_boundary": 0.358,
            "enable_model_cpu_offload": False,
            "enable_optimizer_cpu_offload": False,
            "cpu_offload_split_threshold": None,
            "use_gradient_checkpointing": True,
            "use_gradient_checkpointing_offload": True,
            "gradient_checkpointing_offload_min_frames": 297,
            "redirect_common_files": False,
            "frame_bucketed_sampling": True,
            "disable_inline_validation": True,
            "extra_inputs": "input_image",
            "output_path": "/outputs/original",
            "resume_training_state": None,
            "lora_checkpoint": None,
            "num_epochs": 1,
            "save_steps": 250,
            "save_training_state": True,
            "save_training_state_steps": 250,
            "enable_csv_log": True,
        }
        values.update(overrides)
        accelerator = SimpleNamespace(
            mixed_precision="bf16",
            distributed_type="MULTI_GPU",
        )
        return build_run_contract(
            SimpleNamespace(**values), accelerator, torch.optim.AdamW,
        )

    def test_v2_manifest_and_sampler_regeneration_fail_closed(self):
        dataset = MetadataDataset(make_rows(31))
        sampler = OnlineFrameBucketSampler(dataset, world_size=6, seed=17)
        sampler.set_epoch(3)
        expected = {
            "num_processes": 6,
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "train_seed": 17,
            "data_seed": 17,
            "metadata_fingerprint": sampler.metadata_fingerprint,
            "sampler": sampler_state_for_manifest(sampler),
            "prepared_dataloader_batches": 6,
            "run_contract": self.make_contract(),
        }
        manifest = {
            "format_version": 2,
            **copy.deepcopy(expected),
            "run_contract_sha256": _sha256_json(expected["run_contract"]),
        }
        validate_training_state_manifest(manifest, expected)

        regenerated = OnlineFrameBucketSampler(dataset, world_size=6, seed=17)
        regenerated.set_epoch(3)
        self.assertEqual(
            sampler_state_for_manifest(regenerated),
            expected["sampler"],
        )
        for key, bad_value in (
            ("num_processes", 5),
            ("batch_size", 2),
            ("gradient_accumulation_steps", 2),
            ("train_seed", 18),
            ("data_seed", 19),
            ("prepared_dataloader_batches", 7),
        ):
            incompatible = copy.deepcopy(manifest)
            incompatible[key] = bad_value
            with self.assertRaisesRegex(ValueError, key):
                validate_training_state_manifest(incompatible, expected)
        incompatible = copy.deepcopy(manifest)
        incompatible["sampler"]["plan_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "sampler"):
            validate_training_state_manifest(incompatible, expected)

    def test_run_contract_binds_recipe_drift_but_allows_extension(self):
        contract = self.make_contract()
        required_arguments = {
            "task",
            "model_id_with_origin_paths",
            "tokenizer_path",
            "lora_base_model",
            "lora_target_modules",
            "lora_rank",
            "lora_alpha",
            "lora_dropout",
            "dataset_base_path",
            "data_file_keys",
            "dataset_repeat",
            "width",
            "height",
            "max_pixels",
            "num_frames",
            "batch_size",
            "gradient_accumulation_steps",
            "seed",
            "data_seed",
            "learning_rate",
            "weight_decay",
            "min_timestep_boundary",
            "max_timestep_boundary",
            "enable_model_cpu_offload",
            "enable_optimizer_cpu_offload",
            "use_gradient_checkpointing",
            "use_gradient_checkpointing_offload",
            "gradient_checkpointing_offload_min_frames",
            "redirect_common_files",
        }
        self.assertTrue(
            required_arguments.issubset(contract["arguments"]),
            required_arguments - set(contract["arguments"]),
        )
        self.assertEqual(contract["accelerator"]["mixed_precision"], "bf16")
        self.assertEqual(contract["accelerator"]["distributed_type"], "MULTI_GPU")
        self.assertIn("AdamW", contract["optimizer_class"])

        extended = self.make_contract(
            output_path="/outputs/extension",
            resume_training_state="/states/step-750",
            lora_checkpoint="/states/step-750/lora.safetensors",
            num_epochs=2,
            save_steps=125,
            save_training_state_steps=125,
            enable_csv_log=False,
        )
        self.assertEqual(extended, contract)
        for overrides in (
            {"max_timestep_boundary": 1.0},
            {
                "model_id_with_origin_paths": (
                    "Wan-AI/Wan2.2-I2V-A14B:"
                    "low_noise_model/diffusion_pytorch_model*.safetensors"
                ),
            },
            {"lora_rank": 64, "lora_alpha": 64},
            {"gradient_checkpointing_offload_min_frames": 333},
            {"learning_rate": 2e-4},
        ):
            with self.subTest(overrides=overrides):
                self.assertNotEqual(self.make_contract(**overrides), contract)

    def test_manifest_rejects_contract_drift_and_hash_tampering(self):
        expected = {
            "num_processes": 6,
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "train_seed": 17,
            "data_seed": 17,
            "metadata_fingerprint": {"kind": "test", "sha256": "1" * 64},
            "sampler": {"policy": "test", "version": 1, "plan_sha256": "2" * 64},
            "prepared_dataloader_batches": 816,
            "run_contract": self.make_contract(),
        }
        manifest = {
            "format_version": 2,
            **copy.deepcopy(expected),
            "run_contract_sha256": _sha256_json(expected["run_contract"]),
        }
        drifted = copy.deepcopy(manifest)
        drifted["run_contract"] = self.make_contract(
            max_timestep_boundary=1.0,
            model_id_with_origin_paths=(
                "Wan-AI/Wan2.2-I2V-A14B:"
                "low_noise_model/diffusion_pytorch_model*.safetensors"
            ),
        )
        drifted["run_contract_sha256"] = _sha256_json(drifted["run_contract"])
        with self.assertRaisesRegex(ValueError, "run_contract"):
            validate_training_state_manifest(drifted, expected)

        tampered = copy.deepcopy(manifest)
        tampered["run_contract"]["arguments"]["learning_rate"] = 2e-4
        with self.assertRaisesRegex(ValueError, "run_contract_sha256"):
            validate_training_state_manifest(tampered, expected)

    def test_rank_cursor_disagreement_fails_closed(self):
        self.assertEqual(
            _validate_rank_cursor_agreement([7, 7, 7], "test"),
            [7, 7, 7],
        )
        with self.assertRaisesRegex(ValueError, "disagreement"):
            _validate_rank_cursor_agreement([7, 8, 7], "state save")

    def test_resume_args_do_not_overwrite_original_training_args(self):
        with tempfile.TemporaryDirectory() as output_path:
            original_path = Path(output_path) / "training_args.json"
            original_path.write_text('{"original": true}\n', encoding="utf-8")
            save_training_args(SimpleNamespace(
                output_path=output_path,
                resume_training_state="/states/step-250",
                learning_rate=1e-4,
            ))
            self.assertEqual(
                json.loads(original_path.read_text(encoding="utf-8")),
                {"original": True},
            )
            candidate_path = (
                Path(output_path) / "resume_candidate_training_args.json"
            )
            self.assertEqual(
                json.loads(candidate_path.read_text(encoding="utf-8"))[
                    "resume_training_state"
                ],
                "/states/step-250",
            )

    def test_step2_launchers_record_reproducible_defaults(self):
        step2 = STEP2_LAUNCHER.read_text(encoding="utf-8")
        generic = WAN_LAUNCHER.read_text(encoding="utf-8")
        for fragment in (
            'TRAIN_SEED="${TRAIN_SEED:-17}"',
            'DATA_SEED="${DATA_SEED:-${TRAIN_SEED}}"',
            'FRAME_BUCKETED_SAMPLING="${FRAME_BUCKETED_SAMPLING:-1}"',
            'DISABLE_INLINE_VALIDATION="${DISABLE_INLINE_VALIDATION:-1}"',
            'SAVE_TRAINING_STATE_STEPS="${SAVE_TRAINING_STATE_STEPS:-250}"',
            'DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-0}"',
            'GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES="${GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES:-297}"',
            "activation_checkpoint_cpu_offload_when_synchronized_global_max_frames>=",
            "flock -n",
            "no curriculum",
        ):
            self.assertIn(fragment, step2)
        for fragment in (
            'export PYTHONHASHSEED="${TRAIN_SEED}"',
            "--frame_bucketed_sampling",
            "--disable_inline_validation",
            "--save_training_state_steps",
            "--gradient_checkpointing_offload_min_frames",
            '--seed "${TRAIN_SEED}"',
            '--data_seed "${DATA_SEED}"',
            "activation_checkpoint_cpu_offload_min_frames=",
        ):
            self.assertIn(fragment, generic)

    def test_step2_dry_run_reports_seed_and_resume_policy(self):
        environment = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHON": "/bin/false",
            "DRY_RUN": "1",
            "DATASET_ROOT": "/tmp/finebio-step2-dry-run",
            "WIDTH": "832",
            "HEIGHT": "480",
            "NUM_FRAMES": "337",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5",
        }
        result = subprocess.run(
            ["bash", str(STEP2_LAUNCHER)],
            cwd=REPO_ROOT,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for fragment in (
            "seed=17 data_seed=17 pythonhashseed=17",
            "frame_bucketed_sampling=1",
            "save_training_state_steps=250",
            "disable_inline_validation=1 workers=0",
            "gradient_checkpointing_all_clips",
            "activation_checkpoint_cpu_offload_when_synchronized_global_max_frames>=297",
            "model_cpu_offload=disabled",
            "finalizer_rehash_media=skipped",
            "no curriculum",
            "_ts17_ds17_gc1_aco1_cut297_lr1e-4_e1_rep1",
        ):
            self.assertIn(fragment, result.stdout)

    def test_step2_launcher_rejects_invalid_hardening_inputs(self):
        base_environment = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHON": "/bin/false",
            "DRY_RUN": "1",
            "DATASET_ROOT": "/tmp/finebio-step2-dry-run",
            "WIDTH": "832",
            "HEIGHT": "480",
            "NUM_FRAMES": "337",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5",
        }
        for overrides, message in (
            ({"RUN_STAGES": " "}, "RUN_STAGES must not be empty"),
            (
                {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,4"},
                "duplicate GPU ID",
            ),
            (
                {"USE_GRADIENT_CHECKPOINTING": "0"},
                "requires gradient checkpointing",
            ),
            (
                {"GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES": "298"},
                "must satisfy 4n\\+1",
            ),
            (
                {"GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES": "341"},
                "exceeds NUM_FRAMES",
            ),
            ({"SAVE_STEPS": "0"}, "must be a positive integer"),
            ({"FRAME_BUCKETED_SAMPLING": "2"}, "must be 0 or 1"),
        ):
            with self.subTest(overrides=overrides):
                environment = {**base_environment, **overrides}
                result = subprocess.run(
                    ["bash", str(STEP2_LAUNCHER)],
                    cwd=REPO_ROOT,
                    env=environment,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertRegex(result.stderr, message)


class OptimizerParameterGroupTests(unittest.TestCase):
    def test_groups_are_ordered_bounded_and_fail_on_oversized_parameters(self):
        parameters = [
            torch.nn.Parameter(torch.empty(size))
            for size in (4, 3, 5, 2)
        ]

        groups = build_sized_optimizer_param_groups(parameters, max_numel=7)
        self.assertEqual(
            [sum(parameter.numel() for parameter in group["params"])
             for group in groups],
            [7, 7],
        )
        self.assertEqual(
            [parameter for group in groups for parameter in group["params"]],
            parameters,
        )
        with self.assertRaisesRegex(ValueError, "exceeds"):
            build_sized_optimizer_param_groups(parameters, max_numel=3)

class NonfiniteLossGateTests(unittest.TestCase):
    def test_reports_the_exact_offending_distributed_ranks(self):
        accelerator = SimpleNamespace(
            gather=lambda value: torch.tensor([True, False, True, False]),
        )

        self.assertEqual(
            nonfinite_loss_ranks(accelerator, torch.tensor(1.0)), [1, 3],
        )


if __name__ == "__main__":
    unittest.main()
