#!/usr/bin/env python3
"""CPU-only structural smoke tests for the additive Wan2.2 RDPO scripts."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from types import SimpleNamespace
from pathlib import Path

import torch
import prepare_finebio_atomic_phase_wan22_rdpo_pairs as pair_preparer

from run_finebio_atomic_phase_wan22_rdpo_production_pipeline import (
    EXPECTED_CHECKPOINT_CPU_OFFLOAD,
    EXPECTED_CHECKPOINT_CPU_OFFLOAD_MIN_FRAMES,
    IntegrityError as ProductionIntegrityError,
    validate_activation_checkpointing_contract,
)
from wan22_rdpo_common import (
    adapters_disabled,
    assert_fresh_lora_is_identity,
    atomic_write_json,
    flow_dpo_from_errors,
    reverse_steps_to_start_index,
    set_adapters_enabled,
    sha256_file,
    tensor_sha256,
    validate_pair_latents,
    validate_pair_record,
)
from train_finebio_atomic_phase_wan22_rdpo_lora import (
    RDPO_STATE_COMPLETE,
    RDPO_STATE_FORMAT_VERSION,
    RDPO_STATE_SCHEMA,
    EpochRandomSampler,
    ModelLogger,
    WanRDPOTrainingModule,
    advance_training_position,
    artifact_record,
    batches_from_cursor,
    canonical_json_sha256,
    epoch_loader_seed,
    initial_lora_record_for_contract,
    load_exact_training_state,
    optimizer_update,
    prune_exact_training_states,
    read_exact_state_bundle,
    reject_nonfinite_grad_norm,
    sampler_fingerprint,
    save_exact_training_state,
    training_position,
    validate_exact_state_manifest,
    validate_expected_initial_lineage,
    validate_model_provenance_manifest,
    validate_training_position,
    validate_unit_scale_lora,
)


def expect_error(error_type, function, *args, **kwargs) -> None:
    try:
        function(*args, **kwargs)
    except error_type:
        return
    raise AssertionError(f"expected {error_type.__name__} from {function.__name__}")


def test_reverse_step_mapping() -> None:
    assert reverse_steps_to_start_index(50, 42) == 8
    assert reverse_steps_to_start_index(50, 40) == 10
    assert reverse_steps_to_start_index(50, 50) == 0
    expect_error(ValueError, reverse_steps_to_start_index, 50, 0)
    expect_error(ValueError, reverse_steps_to_start_index, 50, 51)


def test_production_checkpoint_offload_gate() -> None:
    expected = {
        "activation_checkpointing": {
            "gradient_checkpointing": True,
            "cpu_offload": EXPECTED_CHECKPOINT_CPU_OFFLOAD,
            "cpu_offload_min_frames": EXPECTED_CHECKPOINT_CPU_OFFLOAD_MIN_FRAMES,
        }
    }
    validate_activation_checkpointing_contract(expected)
    disabled = json.loads(json.dumps(expected))
    disabled["activation_checkpointing"]["cpu_offload"] = False
    expect_error(
        ProductionIntegrityError, validate_activation_checkpointing_contract, disabled
    )
    obsolete_cutoff = json.loads(json.dumps(expected))
    obsolete_cutoff["activation_checkpointing"]["cpu_offload_min_frames"] = 337
    expect_error(
        ProductionIntegrityError,
        validate_activation_checkpointing_contract,
        obsolete_cutoff,
    )


def test_flow_dpo_identity_and_direction() -> None:
    policy_preferred = torch.tensor([1.0], requires_grad=True)
    policy_model = torch.tensor([1.0], requires_grad=True)
    reference_preferred = torch.tensor([1.0])
    reference_model = torch.tensor([1.0])
    loss, metrics = flow_dpo_from_errors(
        policy_preferred,
        policy_model,
        reference_preferred,
        reference_model,
        beta=2.0,
    )
    assert math.isclose(loss.item(), math.log(2), rel_tol=0, abs_tol=1e-6)
    assert metrics["rdpo/logit"].item() == 0
    loss.backward()
    assert policy_preferred.grad.item() > 0
    assert policy_model.grad.item() < 0

    better, _ = flow_dpo_from_errors(
        torch.tensor([0.0]),
        torch.tensor([2.0]),
        reference_preferred,
        reference_model,
        beta=2.0,
    )
    worse, _ = flow_dpo_from_errors(
        torch.tensor([2.0]),
        torch.tensor([0.0]),
        reference_preferred,
        reference_model,
        beta=2.0,
    )
    assert better < loss < worse


def test_sft_and_pair_input_image_boundary() -> None:
    from PIL import Image

    module = WanRDPOTrainingModule.__new__(WanRDPOTrainingModule)
    video_frame = Image.new("RGB", (16, 16), color=(1, 2, 3))
    pair_image = Image.new("RGB", (16, 16), color=(4, 5, 6))

    real_inputs = module.parse_extra_inputs(
        {"video": [video_frame], "input_image": "/metadata/path.png"},
        ["input_image"],
        {},
    )
    assert real_inputs["input_image"] is video_frame

    pair_inputs = module.parse_extra_inputs(
        {
            "video": [video_frame],
            "input_image": pair_image,
            "preferred_latents": torch.zeros(1),
        },
        ["input_image"],
        {},
    )
    assert pair_inputs["input_image"] is pair_image
    expect_error(
        TypeError,
        module.parse_extra_inputs,
        {
            "video": [video_frame],
            "input_image": "/not/loaded.png",
            "preferred_latents": torch.zeros(1),
        },
        ["input_image"],
        {},
    )


def test_adapter_reference_switch() -> None:
    from peft import LoraConfig, inject_adapter_in_model

    class Toy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(3, 3, bias=False)

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return self.proj(value)

    torch.manual_seed(0)
    model = inject_adapter_in_model(
        LoraConfig(r=2, lora_alpha=2, target_modules=["proj"]), Toy()
    )
    assert_fresh_lora_is_identity(model)
    sample = torch.randn(1, 3)
    initial_policy = model(sample)
    with adapters_disabled(model):
        reference = model(sample)
    assert torch.equal(initial_policy, reference)

    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.25)
    policy = model(sample)
    with adapters_disabled(model):
        fixed_reference = model(sample)
    assert not torch.equal(policy, fixed_reference)
    assert torch.equal(reference, fixed_reference)
    set_adapters_enabled(model, True)


def test_pair_integrity() -> None:
    from PIL import Image
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory(prefix="wan22-rdpo-smoke-") as directory:
        root = Path(directory)
        latent_path = root / "pair.safetensors"
        input_path = root / "input.png"
        real_path = root / "real.mp4"
        Image.new("RGB", (48, 48), color=(17, 31, 47)).save(input_path)
        real_path.write_bytes(b"smoke-video")
        tensors = {
            key: torch.zeros(1, 4, 2, 3, 3) for key in ("preferred", "model", "real")
        }
        save_file(tensors, str(latent_path))
        validate_pair_latents(tensors)
        compact = {key: tensors[key] for key in ("preferred", "model")}
        assert validate_pair_latents(compact, require_real=False) == (1, 4, 2, 3, 3)
        expect_error(ValueError, validate_pair_latents, compact)
        real_digest = tensor_sha256(tensors["real"])
        assert len(real_digest) == 64
        assert real_digest == tensor_sha256(tensors["real"].clone())
        changed_real = tensors["real"].clone()
        changed_real[0, 0, 0, 0, 0] = 1
        assert real_digest != tensor_sha256(changed_real)
        record = {
            "schema": "biolab-wan22-rdpo-pair",
            "schema_version": 1,
            "pair_id": "smoke__clip",
            "clip_id": "clip",
            "split": "train",
            "source_video_id": "source",
            "prompt": "test",
            "prompt_sha256": hashlib.sha256(b"test").hexdigest(),
            "input_image": str(input_path),
            "input_image_sha256": sha256_file(input_path),
            "real_video": str(real_path),
            "real_video_sha256": sha256_file(real_path),
            "latents_path": str(latent_path),
            "latents_sha256": sha256_file(latent_path),
            "num_frames": 5,
            "width": 48,
            "height": 48,
            "fps": 16.0,
            "total_steps": 50,
            "reverse_steps": 42,
            "start_index": 8,
            "start_timestep": 900.0,
            "start_sigma": 0.9,
            "candidate_count": 2,
            "candidate_seeds": [101, 102],
            "candidate_distances": [0.2, 0.1],
            "selected_candidate": 1,
            "selected_distance": 0.1,
            "stage": "smoke",
            "plan_fingerprint": "0" * 64,
            "negative_prompt": "",
            "rand_device": "cpu",
            "model_seed": 100,
            "source_metadata": {"split": "train", "clip_id": "clip"},
        }
        validate_pair_record(record, require_files=True)

        compact_path = root / "pair-compact.safetensors"
        save_file(compact, str(compact_path))
        compact_record = dict(record)
        compact_record.update(
            {
                "latents_path": str(compact_path),
                "latents_sha256": sha256_file(compact_path),
                "latent_payload_keys": ["preferred", "model"],
                "latent_shape": list(tensors["real"].shape),
                "latent_dtype": str(tensors["real"].dtype).removeprefix("torch."),
                "real_latent_provenance": {
                    "embedded": False,
                    "sha256": tensor_sha256(tensors["real"]),
                    "shape": list(tensors["real"].shape),
                    "dtype": str(tensors["real"].dtype).removeprefix("torch."),
                    "real_video_sha256": record["real_video_sha256"],
                },
            }
        )
        validate_pair_record(compact_record, require_files=True)
        bad_shape = json.loads(json.dumps(compact_record))
        bad_shape["real_latent_provenance"]["shape"][2] += 1
        expect_error(ValueError, validate_pair_record, bad_shape, require_files=False)
        bad_digest = json.loads(json.dumps(compact_record))
        bad_digest["real_latent_provenance"]["sha256"] = "z" * 64
        expect_error(ValueError, validate_pair_record, bad_digest, require_files=False)

        invalid = {key: value.clone() for key, value in tensors.items()}
        invalid["preferred"][0, 0, 0, 0, 0] = float("nan")
        expect_error(ValueError, validate_pair_latents, invalid)
        record["candidate_distances"][0] = float("nan")
        expect_error(ValueError, validate_pair_record, record, require_files=False)

        output = root / "strict.json"
        expect_error(ValueError, atomic_write_json, output, {"bad": float("nan")})


def test_orphan_recovery_and_decode_audit_name() -> None:
    from PIL import Image

    class Scheduler:
        timesteps = torch.tensor([1.0, 0.5])
        sigmas = torch.tensor([1.0, 0.5])

        @staticmethod
        def add_noise(real, noise, *, timestep):
            del timestep
            return real + noise

    class Pipe:
        scheduler = Scheduler()
        torch_dtype = torch.float32
        device = "cpu"

        @staticmethod
        def generate_noise(shape, *, seed, rand_device):
            del seed, rand_device
            return torch.zeros(shape)

    with tempfile.TemporaryDirectory(prefix="wan22-rdpo-audit-name-") as directory:
        root = Path(directory)
        input_path = root / "input.png"
        real_path = root / "real.mp4"
        Image.new("RGB", (16, 16), color=(1, 2, 3)).save(input_path)
        real_path.write_bytes(b"video")
        row = {
            "pair_id": "smoke__audit",
            "clip_id": "audit",
            "source_video_id": "source",
            "split": "train",
            "prompt": "audit test",
            "prompt_sha256": hashlib.sha256(b"audit test").hexdigest(),
            "input_image": str(input_path),
            "input_image_sha256": sha256_file(input_path),
            "real_video": str(real_path),
            "real_video_sha256": sha256_file(real_path),
            "num_frames": 1,
            "width": 16,
            "height": 16,
            "fps": 16.0,
            "source_metadata": {"split": "train", "clip_id": "audit"},
        }
        args = SimpleNamespace(
            pair_root=root,
            force=False,
            width=16,
            height=16,
            seed=17,
            total_steps=2,
            reverse_steps=1,
            candidate_count=1,
            rand_device="cpu",
            cfg_scale=1.0,
            sigma_shift=5.0,
            switch_dit_boundary=0.9,
            stage="smoke",
            decode_audit=True,
            fps=16.0,
            audit_quality=9,
            tile_size=(1, 1),
            tile_stride=(1, 1),
            negative_prompt="",
        )
        config = {
            "fingerprint": "f" * 64,
            "generation": {"store_real_latent": False},
        }
        record_path, latent_path = pair_preparer.pair_artifact_paths(
            root, row["pair_id"]
        )
        latent_path.parent.mkdir(parents=True)
        latent_path.write_bytes(b"orphan")
        latent = torch.zeros(1, 4, 1, 1, 1)
        originals = {
            name: getattr(pair_preparer, name)
            for name in (
                "make_video_operator",
                "prepare_pipeline_inputs",
                "denoise_from_index",
                "decode_audit_video",
            )
        }
        pair_preparer.make_video_operator = lambda args, num_frames: (
            lambda path: [path] * num_frames
        )
        pair_preparer.prepare_pipeline_inputs = (
            lambda pipe, row, video, image, args, model_seed: (
                {"input_latents": latent, "latents": latent},
                {},
                {},
            )
        )
        pair_preparer.denoise_from_index = (
            lambda pipe, initial, shared, positive, negative, **kwargs: (
                initial.clone(),
                initial.clone(),
            )
        )

        def fake_decode(pipe, latents, destination, args):
            del pipe, latents, args
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"audit")

        pair_preparer.decode_audit_video = fake_decode
        try:
            pair_preparer.generate_one(Pipe(), row, args, config)
        finally:
            for name, value in originals.items():
                setattr(pair_preparer, name, value)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        assert record["audit"] is not None
        safe_name = latent_path.stem
        assert Path(record["audit"]["preferred_video"]).name == f"{safe_name}.mp4"
        assert Path(record["audit"]["model_video"]).name == f"{safe_name}.mp4"
        assert record["latent_payload_keys"] == ["preferred", "model"]


def test_exact_resume_cursor_and_contract() -> None:
    microsteps = 2
    position = training_position(
        epoch=0, cycle=0, next_objective="sft", microsteps=microsteps
    )
    validate_training_position(
        position, microsteps=microsteps, steps_per_epoch=3, global_step=0
    )
    position = advance_training_position(position, microsteps=microsteps)
    assert position == {
        "epoch": 0,
        "cycle": 0,
        "next_objective": "rdpo",
        "real_microbatch_cursor": 2,
        "pair_microbatch_cursor": 0,
    }
    validate_training_position(
        position, microsteps=microsteps, steps_per_epoch=3, global_step=1
    )
    position = advance_training_position(position, microsteps=microsteps)
    assert position["next_objective"] == "sft"
    assert position["cycle"] == 1
    assert position["real_microbatch_cursor"] == 2
    assert position["pair_microbatch_cursor"] == 2
    validate_training_position(
        position, microsteps=microsteps, steps_per_epoch=3, global_step=2
    )
    drifted = dict(position)
    drifted["pair_microbatch_cursor"] += 1
    expect_error(
        ValueError,
        validate_training_position,
        drifted,
        microsteps=microsteps,
        steps_per_epoch=3,
        global_step=2,
    )

    contract = {"schema": "smoke-contract", "immutable": {"seed": 17}}
    samplers = {
        "real_sft": {"epoch": 0, "plan_sha256": "a" * 64},
        "rdpo_pair": {"epoch": 0, "plan_sha256": "b" * 64},
    }
    manifest = {
        "run_contract": contract,
        "run_contract_sha256": canonical_json_sha256(contract),
        "num_processes": 1,
        "batch_size": 1,
        "gradient_accumulation_steps": microsteps,
        "cycles_per_epoch": 3,
        "prepared_dataloader_batches": {"real_sft": 5, "rdpo_pair": 6},
        "seeds": {"train": 17, "real_data": 17, "pair_data": 18},
        "samplers": samplers,
        "rank_positions": [position],
        "global_step": 2,
    }
    assert (
        validate_exact_state_manifest(
            manifest,
            run_contract=contract,
            num_processes=1,
            microsteps=microsteps,
            steps_per_epoch=3,
            local_real_batches=5,
            local_pair_batches=6,
            train_seed=17,
            real_data_seed=17,
            pair_data_seed=18,
            samplers=samplers,
        )
        == position
    )
    changed = json.loads(json.dumps(manifest))
    changed["seeds"]["pair_data"] = 19
    expect_error(
        ValueError,
        validate_exact_state_manifest,
        changed,
        run_contract=contract,
        num_processes=1,
        microsteps=microsteps,
        steps_per_epoch=3,
        local_real_batches=5,
        local_pair_batches=6,
        train_seed=17,
        real_data_seed=17,
        pair_data_seed=18,
        samplers=samplers,
    )


def test_automatic_resume_initial_lineage() -> None:
    with tempfile.TemporaryDirectory(prefix="wan22-rdpo-lineage-") as directory:
        root = Path(directory)
        initial = root / "iter1-final.safetensors"
        initial.write_bytes(b"adapter-lineage")
        saved = {
            "path": str(initial.resolve()),
            "sha256": sha256_file(initial),
        }
        fresh_record = initial_lora_record_for_contract(
            resume_training_state=None,
            saved_initial_record=None,
            lora_checkpoint=initial,
        )
        assert fresh_record == saved
        assert (
            initial_lora_record_for_contract(
                resume_training_state=root / "training_state-step-3",
                saved_initial_record=None,
                lora_checkpoint=root / "training_state-step-3/lora.safetensors",
            )
            is None
        )
        assert (
            initial_lora_record_for_contract(
                resume_training_state=root / "training_state-step-3",
                saved_initial_record=saved,
                lora_checkpoint=root / "training_state-step-3/lora.safetensors",
            )
            == saved
        )
        validate_expected_initial_lineage(saved, initial)
        validate_expected_initial_lineage(saved, None)
        expect_error(ValueError, validate_expected_initial_lineage, None, initial)

        same_bytes_wrong_path = root / "wrong-path.safetensors"
        same_bytes_wrong_path.write_bytes(initial.read_bytes())
        expect_error(
            ValueError,
            validate_expected_initial_lineage,
            saved,
            same_bytes_wrong_path,
        )
        initial.write_bytes(b"tampered-lineage")
        expect_error(ValueError, validate_expected_initial_lineage, saved, initial)


def test_exact_state_integrity_and_retention() -> None:
    def make_state(root: Path, step: int) -> Path:
        state = root / f"training_state-step-{step}"
        state.mkdir()
        for name, payload in (
            ("lora.safetensors", f"lora-{step}".encode()),
            ("optimizer_scheduler.pt", f"optimizer-{step}".encode()),
            ("rank_state_0.pt", f"rank-{step}".encode()),
        ):
            (state / name).write_bytes(payload)
        contract = {"schema": "smoke-contract", "step_invariant": True}
        manifest = {
            "schema": RDPO_STATE_SCHEMA,
            "format_version": RDPO_STATE_FORMAT_VERSION,
            "num_processes": 1,
            "run_contract": contract,
            "run_contract_sha256": canonical_json_sha256(contract),
            "artifacts": {
                name: artifact_record(state / name)
                for name in (
                    "lora.safetensors",
                    "optimizer_scheduler.pt",
                    "rank_state_0.pt",
                )
            },
        }
        atomic_write_json(state / "manifest.json", manifest)
        atomic_write_json(
            state / RDPO_STATE_COMPLETE,
            {
                "schema": RDPO_STATE_SCHEMA,
                "complete": True,
                "manifest_sha256": sha256_file(state / "manifest.json"),
            },
        )
        return state

    with tempfile.TemporaryDirectory(prefix="wan22-rdpo-state-smoke-") as directory:
        root = Path(directory)
        states = [make_state(root, step) for step in (1, 2, 3)]
        read_exact_state_bundle(states[0], verify_artifacts=True)
        (states[0] / "lora.safetensors").write_bytes(b"tampered")
        expect_error(
            ValueError,
            read_exact_state_bundle,
            states[0],
            verify_artifacts=True,
        )
        states[0].rename(root / "tampered-state")
        states[0] = make_state(root, 1)
        malformed = root / "training_state-step-0"
        malformed.mkdir()
        (malformed / "user-data").write_text("preserve", encoding="utf-8")

        removed = prune_exact_training_states(
            root, keep=2, protected=(states[0], states[2])
        )
        assert removed == [states[1]]
        assert states[0].is_dir() and states[2].is_dir()
        assert malformed.is_dir()
        removed = prune_exact_training_states(root, keep=1, protected=(states[2],))
        assert removed == [states[0]]
        assert states[2].is_dir() and malformed.is_dir()


def test_prepared_loader_cursor_reconstruction() -> None:
    from itertools import islice

    import accelerate

    class IndexDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 7

        def __getitem__(self, index: int) -> int:
            return index

    dataset = IndexDataset()
    sampler = EpochRandomSampler(dataset, seed=17)
    generator = torch.Generator()
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        generator=generator,
    )
    accelerator = accelerate.Accelerator(cpu=True)
    loader = accelerator.prepare(loader)
    epoch = 3

    def reset() -> None:
        sampler.set_epoch(epoch)
        generator.manual_seed(epoch_loader_seed(17, epoch))
        loader.set_epoch(epoch)

    reset()
    full = [int(value.item()) for value in loader]
    reset()
    skipped = [
        int(value.item())
        for value in batches_from_cursor(
            accelerator,
            loader,
            epoch=epoch,
            cursor=2,
            repeat=False,
        )
    ]
    assert skipped == full[2:]

    cursor = len(loader) + 2
    take = len(loader) + 2
    reset()
    repeated = [
        int(value.item())
        for value in islice(
            batches_from_cursor(
                accelerator,
                loader,
                epoch=epoch,
                cursor=cursor,
                repeat=True,
            ),
            take,
        )
    ]
    expected = [full[(cursor + offset) % len(full)] for offset in range(take)]
    assert repeated == expected


def test_exact_state_save_load_roundtrip() -> None:
    from safetensors.torch import save_file

    class TinyDataset(torch.utils.data.Dataset):
        load_from_cache = False
        repeat = 1
        data = [{"clip_id": f"clip-{index}", "num_frames": 5} for index in range(4)]

        def __len__(self) -> int:
            return len(self.data)

        def __getitem__(self, index: int) -> torch.Tensor:
            return torch.tensor(index)

    class ToyLoRA(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_weight = torch.nn.Parameter(torch.tensor([1.0]))

        def forward(self) -> torch.Tensor:
            return self.lora_weight.square().sum()

        def export_trainable_state_dict(self, state_dict, remove_prefix=None):
            return {"lora_weight": state_dict["lora_weight"]}

    class SingleProcessAccelerator:
        device = torch.device("cpu")
        is_main_process = True
        num_processes = 1
        process_index = 0
        scaler = None

        @staticmethod
        def gather(value):
            return value

        @staticmethod
        def wait_for_everyone() -> None:
            return None

        @staticmethod
        def get_state_dict(model):
            return model.state_dict()

        @staticmethod
        def unwrap_model(model):
            return model

        @staticmethod
        def save(state_dict, path, safe_serialization=True) -> None:
            assert safe_serialization
            save_file(state_dict, path)

    with tempfile.TemporaryDirectory(prefix="wan22-rdpo-roundtrip-") as directory:
        dataset = TinyDataset()
        real_sampler = EpochRandomSampler(dataset, seed=17)
        pair_sampler = EpochRandomSampler(dataset, seed=18)
        real_sampler.set_epoch(0)
        pair_sampler.set_epoch(0)
        real_sampler.plan()
        pair_sampler.plan()
        real_generator = torch.Generator().manual_seed(17)
        pair_generator = torch.Generator().manual_seed(18)
        real_loader = torch.utils.data.DataLoader(
            dataset, batch_size=1, sampler=real_sampler, generator=real_generator
        )
        pair_loader = torch.utils.data.DataLoader(
            dataset, batch_size=1, sampler=pair_sampler, generator=pair_generator
        )
        model = ToyLoRA()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        model().backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        model_logger = ModelLogger(directory)
        model_logger.num_steps = 1
        position = training_position(
            epoch=0, cycle=0, next_objective="rdpo", microsteps=1
        )
        contract = {"schema": "roundtrip", "immutable": True}
        accelerator = SingleProcessAccelerator()
        state_path = save_exact_training_state(
            accelerator=accelerator,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            model_logger=model_logger,
            position=position,
            run_contract=contract,
            steps_per_epoch=2,
            microsteps=1,
            real_sampler=real_sampler,
            pair_sampler=pair_sampler,
            real_loader=real_loader,
            pair_loader=pair_loader,
            real_generator=real_generator,
            pair_generator=pair_generator,
            train_seed=17,
            real_data_seed=17,
            pair_data_seed=18,
            max_training_states=2,
        )
        manifest = read_exact_state_bundle(state_path, verify_artifacts=True)
        sampler_plans = {
            "real_sft": sampler_fingerprint(
                real_sampler, prepared_batches=len(real_loader)
            ),
            "rdpo_pair": sampler_fingerprint(
                pair_sampler, prepared_batches=len(pair_loader)
            ),
        }
        resumed_position = validate_exact_state_manifest(
            manifest,
            run_contract=contract,
            num_processes=1,
            microsteps=1,
            steps_per_epoch=2,
            local_real_batches=len(real_loader),
            local_pair_batches=len(pair_loader),
            train_seed=17,
            real_data_seed=17,
            pair_data_seed=18,
            samplers=sampler_plans,
        )
        expected_lr = optimizer.param_groups[0]["lr"]
        optimizer.param_groups[0]["lr"] = 9.0
        model_logger.num_steps = 0
        rank_state = load_exact_training_state(
            accelerator=accelerator,
            optimizer=optimizer,
            scheduler=scheduler,
            model_logger=model_logger,
            state_path=state_path,
            manifest=manifest,
            position=resumed_position,
        )
        assert optimizer.param_groups[0]["lr"] == expected_lr
        assert model_logger.num_steps == 1
        assert rank_state["position"] == position


def test_optimizer_safety_guards() -> None:
    validate_unit_scale_lora(128, 128)
    expect_error(ValueError, validate_unit_scale_lora, 128, 256)
    reject_nonfinite_grad_norm(torch.tensor(1.0), objective="rdpo")
    expect_error(
        FloatingPointError,
        reject_nonfinite_grad_norm,
        torch.tensor(float("nan")),
        objective="rdpo",
    )
    expect_error(
        FloatingPointError,
        reject_nonfinite_grad_norm,
        torch.tensor(float("inf")),
        objective="sft",
    )

    class ToyObjective(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, batch, *, objective):
            assert batch == {}
            assert objective == "rdpo"
            return self.weight.square(), {}

    class NonfiniteAccelerator:
        device = torch.device("cpu")

        @staticmethod
        def backward(loss) -> None:
            loss.backward()

        @staticmethod
        def clip_grad_norm_(_parameters, _max_grad_norm):
            return torch.tensor(float("inf"))

    class RecordingOptimizer:
        def __init__(self) -> None:
            self.param_groups = [{"lr": 1e-3}]
            self.step_called = False

        @staticmethod
        def zero_grad(set_to_none=True) -> None:
            assert set_to_none

        def step(self) -> None:
            self.step_called = True

    class RecordingScheduler:
        def __init__(self) -> None:
            self.step_called = False

        def step(self) -> None:
            self.step_called = True

    model = ToyObjective()
    optimizer = RecordingOptimizer()
    scheduler = RecordingScheduler()
    expect_error(
        FloatingPointError,
        optimizer_update,
        objective="rdpo",
        batches=iter([{}]),
        microsteps=1,
        accelerator=NonfiniteAccelerator(),
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        max_grad_norm=1.0,
    )
    assert not optimizer.step_called
    assert not scheduler.step_called


def test_model_provenance_binding() -> None:
    with tempfile.TemporaryDirectory(prefix="wan22-rdpo-provenance-") as directory:
        root = Path(directory).resolve()
        artifact_a = root / "a.bin"
        artifact_b = root / "b.bin"
        artifact_a.write_bytes(b"first model artifact")
        artifact_b.write_bytes(b"second model artifact")
        payload = {
            "schema": "biolab-wan22-rdpo-model-provenance",
            "schema_version": 1,
            "complete": True,
            "model_id": "Wan-AI/Wan2.2-I2V-A14B",
            "model_root": str(root),
            "artifacts": [
                {
                    "role": "a",
                    "path": str(artifact_a),
                    "size_bytes": artifact_a.stat().st_size,
                    "sha256": sha256_file(artifact_a),
                },
                {
                    "role": "b",
                    "path": str(artifact_b),
                    "size_bytes": artifact_b.stat().st_size,
                    "sha256": sha256_file(artifact_b),
                },
            ],
        }
        payload["content_fingerprint"] = canonical_json_sha256(payload)
        manifest = root / "MODEL_PROVENANCE_MANIFEST.json"
        atomic_write_json(manifest, payload)
        manifest_sha256 = sha256_file(manifest)

        record = validate_model_provenance_manifest(manifest, manifest_sha256)
        assert record == {
            "path": str(manifest),
            "sha256": manifest_sha256,
            "content_fingerprint": payload["content_fingerprint"],
        }
        expect_error(
            ValueError,
            validate_model_provenance_manifest,
            manifest,
            "0" * 64,
        )

        corrupt_fingerprint = dict(payload)
        corrupt_fingerprint["content_fingerprint"] = "0" * 64
        atomic_write_json(manifest, corrupt_fingerprint)
        expect_error(
            ValueError,
            validate_model_provenance_manifest,
            manifest,
            sha256_file(manifest),
        )

        unsorted_payload = dict(payload)
        unsorted_payload["artifacts"] = list(reversed(payload["artifacts"]))
        unsorted_payload.pop("content_fingerprint", None)
        unsorted_payload["content_fingerprint"] = canonical_json_sha256(
            unsorted_payload
        )
        atomic_write_json(manifest, unsorted_payload)
        expect_error(
            ValueError,
            validate_model_provenance_manifest,
            manifest,
            sha256_file(manifest),
        )


def main() -> None:
    tests = (
        test_reverse_step_mapping,
        test_production_checkpoint_offload_gate,
        test_flow_dpo_identity_and_direction,
        test_sft_and_pair_input_image_boundary,
        test_optimizer_safety_guards,
        test_model_provenance_binding,
        test_adapter_reference_switch,
        test_pair_integrity,
        test_orphan_recovery_and_decode_audit_name,
        test_exact_resume_cursor_and_contract,
        test_automatic_resume_initial_lineage,
        test_exact_state_integrity_and_retention,
        test_prepared_loader_cursor_reconstruction,
        test_exact_state_save_load_roundtrip,
    )
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(json.dumps({"passed": len(tests), "device": "cpu"}))


if __name__ == "__main__":
    main()
