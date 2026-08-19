import os, json, torch, importlib, zipfile, random, hashlib, time
from tqdm import tqdm
from accelerate import Accelerator
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger
from diffsynth.core import OffloadTrainingManager


FRAME_BUCKET_SAMPLER_POLICY = "online_frame_bucket_global_groups"
FRAME_BUCKET_SAMPLER_VERSION = 1
PLAIN_SHUFFLE_SAMPLER_POLICY = "epoch_random_shuffle"
PLAIN_SHUFFLE_SAMPLER_VERSION = 1
CACHED_SHAPE_SAMPLER_POLICY = "cached_shape_batch"
CACHED_SHAPE_SAMPLER_VERSION = 1


def _distributed_tqdm(iterable, accelerator: Accelerator, **kwargs):
    """Keep progress bars interactive without writing to non-TTY log pipes."""
    return tqdm(
        iterable,
        disable=True if not accelerator.is_main_process else None,
        **kwargs,
    )


def _canonical_json_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str,
    ).encode("utf-8")


def _sha256_json(value):
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _write_json_atomic(value, path):
    temporary_path = f"{path}.tmp-{os.getpid()}"
    with open(temporary_path, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(temporary_path, path)


def dataset_metadata_fingerprint(dataset):
    metadata_path = getattr(dataset, "metadata_path", None)
    if metadata_path is not None and os.path.isfile(metadata_path):
        digest = hashlib.sha256()
        with open(metadata_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return {
            "kind": "metadata_file_sha256",
            "sha256": digest.hexdigest(),
        }
    if not getattr(dataset, "load_from_cache", False):
        return {
            "kind": "metadata_rows_sha256",
            "sha256": _sha256_json(getattr(dataset, "data", [])),
        }
    cached_data = [
        (os.path.basename(path), os.path.getsize(path))
        for path in getattr(dataset, "cached_data", [])
    ]
    return {
        "kind": "cached_file_listing_sha256",
        "sha256": _sha256_json(cached_data),
    }


def _epoch_seed(seed, epoch):
    return (int(seed) + 1_000_003 * int(epoch)) % (2 ** 63 - 1)


def _seed_dataloader_generator(generator, seed, epoch):
    generator.manual_seed(_epoch_seed(seed, epoch))


def validate_activation_checkpoint_offload_config(
    use_gradient_checkpointing,
    use_gradient_checkpointing_offload,
    gradient_checkpointing_offload_min_frames,
):
    if (
        use_gradient_checkpointing_offload
        and not use_gradient_checkpointing
    ):
        raise ValueError(
            "Activation-checkpoint CPU offload requires gradient checkpointing."
        )
    if gradient_checkpointing_offload_min_frames is not None:
        if (
            isinstance(gradient_checkpointing_offload_min_frames, bool)
            or not isinstance(gradient_checkpointing_offload_min_frames, int)
            or gradient_checkpointing_offload_min_frames <= 0
        ):
            raise ValueError(
                "gradient_checkpointing_offload_min_frames must be a positive integer."
            )
        if not (
            use_gradient_checkpointing
            and use_gradient_checkpointing_offload
        ):
            raise ValueError(
                "gradient_checkpointing_offload_min_frames requires gradient "
                "checkpointing and activation-checkpoint CPU offload."
            )
    return gradient_checkpointing_offload_min_frames


def resolve_activation_checkpoint_cpu_offload(
    use_gradient_checkpointing,
    use_gradient_checkpointing_offload,
    gradient_checkpointing_offload_min_frames,
    synchronized_max_num_frames,
):
    threshold = validate_activation_checkpoint_offload_config(
        use_gradient_checkpointing,
        use_gradient_checkpointing_offload,
        gradient_checkpointing_offload_min_frames,
    )
    if (
        isinstance(synchronized_max_num_frames, bool)
        or not isinstance(synchronized_max_num_frames, int)
        or synchronized_max_num_frames <= 0
    ):
        raise ValueError("synchronized_max_num_frames must be a positive integer.")
    return bool(
        use_gradient_checkpointing
        and use_gradient_checkpointing_offload
        and (
            threshold is None
            or synchronized_max_num_frames >= threshold
        )
    )


def validate_frame_bucketed_inline_validation(
    frame_bucketed_sampling,
    validation_dataset,
    world_size,
):
    if (
        frame_bucketed_sampling
        and validation_dataset is not None
        and len(validation_dataset) % int(world_size)
    ):
        raise ValueError(
            "Frame-bucketed inline validation requires validation dataset "
            "length to be divisible by the distributed world size when "
            "even_batches=False."
        )


class EpochRandomSampler(torch.utils.data.Sampler):
    """A plain random shuffle whose order can be regenerated for any epoch."""

    policy_name = PLAIN_SHUFFLE_SAMPLER_POLICY
    policy_version = PLAIN_SHUFFLE_SAMPLER_VERSION

    def __init__(self, dataset, seed=0):
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0
        self.generator = torch.Generator()
        self._indices = None
        self.plan_sha256 = None

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self._indices = None
        self.plan_sha256 = None

    def plan(self):
        if self._indices is None:
            self.generator.manual_seed(_epoch_seed(self.seed, self.epoch))
            self._indices = torch.randperm(
                len(self.dataset), generator=self.generator,
            ).tolist()
            self.plan_sha256 = _sha256_json({
                "policy": self.policy_name,
                "version": self.policy_version,
                "seed": self.seed,
                "epoch": self.epoch,
                "indices": self._indices,
            })
        return self._indices

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        yield from self.plan()


class OnlineFrameBucketSampler(torch.utils.data.Sampler):
    """Build global, length-aware groups before Accelerate shards singleton batches."""

    policy_name = FRAME_BUCKET_SAMPLER_POLICY
    policy_version = FRAME_BUCKET_SAMPLER_VERSION

    def __init__(self, dataset, world_size, seed=0):
        if getattr(dataset, "load_from_cache", False):
            raise ValueError("Frame bucketing is available only for non-cached datasets.")
        if int(world_size) < 1:
            raise ValueError(f"world_size must be positive, got {world_size}.")
        if not getattr(dataset, "data", None):
            raise ValueError("Frame bucketing requires loaded metadata rows.")
        if len(dataset) < 1:
            raise ValueError("Frame bucketing requires at least one dataset sample.")
        self.dataset = dataset
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.epoch = 0
        self.generator = torch.Generator()
        self.metadata_fingerprint = dataset_metadata_fingerprint(dataset)
        self._samples = []
        self._indices = None
        self._ledger = None
        self.plan_sha256 = None
        self._validate_metadata()

    def _metadata_row(self, dataset_index):
        return self.dataset.data[dataset_index % len(self.dataset.data)]

    def _validate_metadata(self):
        seen_clip_ids = set()
        for dataset_index in range(len(self.dataset)):
            row = self._metadata_row(dataset_index)
            if "clip_id" not in row or not str(row["clip_id"]):
                raise ValueError(
                    f"Metadata row {dataset_index % len(self.dataset.data)} "
                    "is missing the authoritative clip_id."
                )
            if "num_frames" not in row:
                raise ValueError(
                    f"Metadata clip {row['clip_id']} is missing authoritative num_frames."
                )
            value = row["num_frames"]
            if isinstance(value, bool):
                raise ValueError(
                    f"Metadata clip {row['clip_id']} has num_frames={value!r}; "
                    "expected a positive 4n+1 integer."
                )
            try:
                num_frames = int(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(
                    f"Metadata clip {row['clip_id']} has invalid num_frames={value!r}."
                ) from error
            try:
                is_integral = float(value) == num_frames
            except (TypeError, ValueError, OverflowError):
                is_integral = False
            if not is_integral or num_frames <= 0 or (num_frames - 1) % 4:
                raise ValueError(
                    f"Metadata clip {row['clip_id']} has num_frames={value!r}; "
                    "expected a positive 4n+1 integer."
                )
            clip_id = str(row["clip_id"])
            if getattr(self.dataset, "repeat", 1) == 1 and clip_id in seen_clip_ids:
                raise ValueError(f"Duplicate clip_id in metadata: {clip_id}")
            seen_clip_ids.add(clip_id)

    def _sample(self, dataset_index, is_padding_duplicate=False):
        row = self._metadata_row(dataset_index)
        return {
            "dataset_index": int(dataset_index),
            "clip_id": str(row["clip_id"]),
            "num_frames": int(row["num_frames"]),
            "is_padding_duplicate": bool(is_padding_duplicate),
        }

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self._indices = None
        self._samples = []
        self._ledger = None
        self.plan_sha256 = None

    def _build_plan(self):
        self.generator.manual_seed(_epoch_seed(self.seed, self.epoch))
        buckets = {}
        for dataset_index in range(len(self.dataset)):
            num_frames = int(self._metadata_row(dataset_index)["num_frames"])
            buckets.setdefault(num_frames, []).append(dataset_index)

        groups = []
        remainders = []
        for num_frames in sorted(buckets):
            bucket = buckets[num_frames]
            order = torch.randperm(
                len(bucket), generator=self.generator,
            ).tolist()
            shuffled = [bucket[position] for position in order]
            full_count = len(shuffled) - len(shuffled) % self.world_size
            groups.extend([
                [(index, False) for index in shuffled[start:start + self.world_size]]
                for start in range(0, full_count, self.world_size)
            ])
            remainders.extend(shuffled[full_count:])

        padding_count = (-len(self.dataset)) % self.world_size
        if padding_count:
            partial_count = len(remainders) % self.world_size
            duplicate_candidates = (
                remainders[-partial_count:] if partial_count else remainders
            )
            if not duplicate_candidates:
                duplicate_candidates = list(range(len(self.dataset)))
            for _ in range(padding_count):
                position = int(torch.randint(
                    len(duplicate_candidates), (1,), generator=self.generator,
                ).item())
                remainders.append((duplicate_candidates[position], True))

        normalized_remainders = [
            item if isinstance(item, tuple) else (item, False)
            for item in remainders
        ]
        groups.extend([
            normalized_remainders[start:start + self.world_size]
            for start in range(0, len(normalized_remainders), self.world_size)
        ])
        if any(len(group) != self.world_size for group in groups):
            raise RuntimeError("Frame-bucket plan did not produce complete global groups.")

        group_order = torch.randperm(
            len(groups), generator=self.generator,
        ).tolist()
        groups = [groups[position] for position in group_order]
        self._samples = [
            self._sample(index, is_padding_duplicate)
            for group in groups
            for index, is_padding_duplicate in group
        ]
        self._indices = [sample["dataset_index"] for sample in self._samples]
        plan_payload = {
            "sampler_policy": self.policy_name,
            "sampler_version": self.policy_version,
            "data_seed": self.seed,
            "epoch": self.epoch,
            "world_size": self.world_size,
            "metadata_fingerprint": self.metadata_fingerprint,
            "samples": self._samples,
        }
        self.plan_sha256 = _sha256_json(plan_payload)
        duplicated_samples = [
            sample for sample in self._samples if sample["is_padding_duplicate"]
        ]
        self._ledger = {
            **plan_payload,
            "plan_sha256": self.plan_sha256,
            "num_metadata_samples": len(self.dataset),
            "num_global_samples": len(self._samples),
            "per_rank_counts": {
                str(rank): len(self._samples[rank::self.world_size])
                for rank in range(self.world_size)
            },
            "duplicated_clip_ids": [
                sample["clip_id"] for sample in duplicated_samples
            ],
            "padding_duplicates": duplicated_samples,
        }

    def plan(self):
        if self._indices is None:
            self._build_plan()
        return self._indices

    def ledger(self):
        self.plan()
        return self._ledger

    def write_ledger(self, output_path):
        ledger_path = os.path.join(
            output_path, f"epoch_sample_ledger_epoch_{self.epoch:04d}.json",
        )
        os.makedirs(output_path, exist_ok=True)
        ledger = self.ledger()
        if os.path.isfile(ledger_path):
            with open(ledger_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if existing != ledger:
                raise ValueError(f"Existing epoch sample ledger drift: {ledger_path}")
        else:
            _write_json_atomic(ledger, ledger_path)
        return ledger_path

    def __len__(self):
        return len(self.dataset) + (-len(self.dataset)) % self.world_size

    def __iter__(self):
        yield from self.plan()


def collate_cached_batch(samples):
    """Merge cached samples whose tensors already include a batch dimension."""
    if len(samples) == 1:
        return samples[0]
    first = samples[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(samples, dim=0)
    if isinstance(first, dict):
        return {key: collate_cached_batch([sample[key] for sample in samples]) for key in first}
    if isinstance(first, tuple):
        return tuple(collate_cached_batch(list(values)) for values in zip(*samples))
    if isinstance(first, list):
        return [collate_cached_batch(list(values)) for values in zip(*samples)]
    if first is None:
        return None
    if isinstance(first, (str, int, float, bool)):
        if all(sample == first for sample in samples):
            return first
        raise ValueError(f"Cached scalar values differ for type {type(first).__name__}.")
    if all(type(sample) is type(first) for sample in samples):
        return first
    raise ValueError(f"Cannot collate cached values of type {type(first).__name__}.")


def cached_tensor_storage_signature(path):
    """Return a cheap tensor-shape proxy for one torch.save cache archive."""
    try:
        with zipfile.ZipFile(path) as archive:
            storage_sizes = []
            for info in archive.infolist():
                parts = info.filename.split("/")
                if len(parts) >= 3 and parts[-2] == "data" and parts[-1].isdigit():
                    storage_sizes.append((int(parts[-1]), info.file_size))
            if storage_sizes:
                return tuple(size for _, size in sorted(storage_sizes))
    except zipfile.BadZipFile:
        pass

    sample = torch.load(path, map_location="cpu", weights_only=False)

    def tensor_shapes(value):
        if isinstance(value, torch.Tensor):
            return ((tuple(value.shape), str(value.dtype)),)
        if isinstance(value, dict):
            return tuple((key, tensor_shapes(item)) for key, item in value.items())
        if isinstance(value, (tuple, list)):
            return tuple(tensor_shapes(item) for item in value)
        return ()

    return tensor_shapes(sample)


class CachedShapeBatchSampler(torch.utils.data.BatchSampler):
    """Shuffle cached samples while batching only matching tensor shapes."""

    policy_name = CACHED_SHAPE_SAMPLER_POLICY
    policy_version = CACHED_SHAPE_SAMPLER_VERSION

    def __init__(self, dataset, batch_size, shuffle=True, seed=0):
        super().__init__(torch.utils.data.SequentialSampler(dataset), batch_size, drop_last=False)
        self.shuffle = shuffle
        self.seed = int(seed)
        self.epoch = 0
        self.generator = torch.Generator()
        self.plan_sha256 = None
        self._batches = None
        buckets = {}
        base_signatures = [cached_tensor_storage_signature(path) for path in dataset.cached_data]
        for index in range(len(dataset)):
            signature = base_signatures[index % len(base_signatures)]
            buckets.setdefault(signature, []).append(index)
        self.buckets = list(buckets.values())
        self.num_batches = sum(
            (len(bucket) + batch_size - 1) // batch_size for bucket in self.buckets
        )

    def __len__(self):
        return self.num_batches

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.plan_sha256 = None
        self._batches = None

    def plan(self):
        if self._batches is not None:
            return self._batches
        batches = []
        self.generator.manual_seed(_epoch_seed(self.seed, self.epoch))
        for bucket in self.buckets:
            if self.shuffle:
                order = torch.randperm(
                    len(bucket), generator=self.generator,
                ).tolist()
                indices = [bucket[index] for index in order]
            else:
                indices = list(bucket)
            remainder = len(indices) % self.batch_size
            if remainder:
                padding = self.batch_size - remainder
                indices.extend(indices[:padding])
            batches.extend(
                indices[start:start + self.batch_size]
                for start in range(0, len(indices), self.batch_size)
            )
        if self.shuffle:
            order = torch.randperm(
                len(batches), generator=self.generator,
            ).tolist()
            batches = [batches[index] for index in order]
        self._batches = batches
        self.plan_sha256 = _sha256_json({
            "policy": self.policy_name,
            "version": self.policy_version,
            "seed": self.seed,
            "epoch": self.epoch,
            "batches": batches,
        })
        return self._batches

    def __iter__(self):
        yield from self.plan()


def get_optimizer_class(customized_optimizer=None):
    if customized_optimizer is None:
        return torch.optim.AdamW
    else:
        module_name, class_name = customized_optimizer.rsplit(".", 1)
        module = importlib.import_module(module_name)
        print(f"Customized opimizer `{customized_optimizer}` imported.")
        return getattr(module, class_name)

def build_sized_optimizer_param_groups(parameters, max_numel=None):
    parameters = list(parameters)
    if max_numel is None:
        return parameters
    if max_numel <= 0:
        raise ValueError("optimizer_param_group_max_numel must be positive when set.")
    groups = []
    current = []
    current_numel = 0
    for parameter in parameters:
        parameter_numel = parameter.numel()
        if parameter_numel > max_numel:
            raise ValueError(f"A parameter with {parameter_numel} elements exceeds the optimizer group limit {max_numel}.")
        if current and current_numel + parameter_numel > max_numel:
            groups.append({"params": current})
            current = []
            current_numel = 0
        current.append(parameter)
        current_numel += parameter_numel
    if current:
        groups.append({"params": current})
    return groups


def save_training_args(args):
    output_path = getattr(args, "output_path", None) if args is not None else None
    if output_path is None:
        return
    try:
        os.makedirs(args.output_path, exist_ok=True)
        filename = (
            "resume_candidate_training_args.json"
            if getattr(args, "resume_training_state", None) is not None
            else "training_args.json"
        )
        save_path = os.path.join(args.output_path, filename)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=4, ensure_ascii=False, default=str)
        print(f"Training arguments saved to `{save_path}`.")
    except Exception as e:
        print(f"Warning: failed to save training arguments: {e}")


def _atomic_torch_save(value, path):
    temporary_path = f"{path}.tmp-{os.getpid()}"
    torch.save(value, temporary_path)
    os.replace(temporary_path, path)


def _capture_rng_state():
    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    try:
        import numpy
        state["numpy"] = numpy.random.get_state()
    except ImportError:
        pass
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def _restore_rng_state(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "numpy" in state:
        import numpy
        numpy.random.set_state(state["numpy"])
    if "cuda" in state and torch.cuda.is_available():
        if isinstance(state["cuda"], (tuple, list)):
            torch.cuda.set_rng_state_all(state["cuda"])
        else:
            torch.cuda.set_rng_state(state["cuda"])


def sampler_state_for_manifest(sampler):
    if hasattr(sampler, "plan"):
        sampler.plan()
    return {
        "policy": getattr(sampler, "policy_name", type(sampler).__name__),
        "version": getattr(sampler, "policy_version", 1),
        "plan_sha256": getattr(sampler, "plan_sha256", None),
    }


RUN_CONTRACT_EXCLUDED_ARGS = frozenset({
    "output_path",
    "resume_training_state",
    "resume_from_checkpoint",
    "lora_checkpoint",
    "num_epochs",
    "save_steps",
    "save_training_state",
    "save_training_state_steps",
    "validation_steps",
    "validation_num_batches",
    "enable_csv_log",
    "enable_tensorboard_log",
    "enable_swanlab_log",
    "swanlab_project",
    "enable_wandb_log",
    "wandb_project",
})


def build_run_contract(args, accelerator, optimizer_class):
    if args is None:
        raise ValueError("A canonical run contract requires parsed training arguments.")
    arguments = {
        key: value
        for key, value in vars(args).items()
        if key not in RUN_CONTRACT_EXCLUDED_ARGS
    }
    if arguments.get("data_seed") is None:
        arguments["data_seed"] = arguments.get("seed")
    if arguments.get("lora_alpha") is None:
        arguments["lora_alpha"] = arguments.get("lora_rank")
    mixed_precision = getattr(accelerator, "mixed_precision", None)
    distributed_type = getattr(accelerator, "distributed_type", None)
    return {
        "schema_version": 1,
        "arguments": arguments,
        "optimizer_class": (
            f"{optimizer_class.__module__}.{optimizer_class.__qualname__}"
        ),
        "accelerator": {
            "mixed_precision": (
                getattr(mixed_precision, "value", mixed_precision)
            ),
            "distributed_type": (
                getattr(distributed_type, "value", str(distributed_type))
            ),
        },
    }


def _validate_rank_cursor_agreement(cursors, context):
    normalized = [int(cursor) for cursor in cursors]
    if not normalized or len(set(normalized)) != 1:
        raise ValueError(
            f"Rank batch cursor disagreement during {context}: {normalized!r}."
        )
    return normalized


def validate_training_state_manifest(manifest, expected):
    """Fail closed when a V2 state cannot reproduce the current run."""
    if manifest.get("format_version") != 2:
        raise ValueError("Exact compatibility validation requires training-state format v2.")
    saved_contract = manifest.get("run_contract")
    saved_contract_sha256 = manifest.get("run_contract_sha256")
    if not isinstance(saved_contract, dict):
        raise ValueError("Training-state compatibility check failed: missing run_contract.")
    if saved_contract_sha256 != _sha256_json(saved_contract):
        raise ValueError(
            "Training-state compatibility check failed: saved "
            "run_contract_sha256 is invalid."
        )
    expected_contract = expected["run_contract"]
    expected_contract_sha256 = _sha256_json(expected_contract)
    checks = {
        "num_processes": expected["num_processes"],
        "batch_size": expected["batch_size"],
        "gradient_accumulation_steps": expected["gradient_accumulation_steps"],
        "train_seed": expected["train_seed"],
        "data_seed": expected["data_seed"],
        "metadata_fingerprint": expected["metadata_fingerprint"],
        "sampler": expected["sampler"],
        "prepared_dataloader_batches": expected["prepared_dataloader_batches"],
        "run_contract": expected_contract,
        "run_contract_sha256": expected_contract_sha256,
    }
    mismatches = [
        f"{key}: saved={manifest.get(key)!r}, current={value!r}"
        for key, value in checks.items()
        if manifest.get(key) != value
    ]
    if mismatches:
        raise ValueError(
            "Training-state compatibility check failed:\n- "
            + "\n- ".join(mismatches)
        )


def read_training_state_manifest(state_path):
    manifest_path = os.path.join(state_path, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Missing training-state manifest: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("format_version") not in (1, 2):
        raise ValueError(f"Unsupported training-state format in {manifest_path}.")
    return manifest


def save_training_state(
    accelerator: Accelerator,
    model: DiffusionTrainingModule,
    optimizer,
    scheduler,
    model_logger: ModelLogger,
    *,
    current_epoch: int,
    batch_cursor: int,
    prepared_dataloader_batches: int,
    train_sampler,
    metadata_fingerprint,
    train_seed,
    data_seed,
    batch_size: int,
    gradient_accumulation_steps: int,
    run_contract,
):
    cursor_tensor = torch.tensor(
        [int(batch_cursor)], device=accelerator.device, dtype=torch.int64,
    )
    local_batch_cursors = _validate_rank_cursor_agreement(
        accelerator.gather(cursor_tensor).detach().cpu().tolist(),
        "state save",
    )
    state_name = f"training_state-step-{model_logger.num_steps}"
    state_path = os.path.join(model_logger.output_path, state_name)
    if accelerator.is_main_process:
        os.makedirs(state_path, exist_ok=False)
    accelerator.wait_for_everyone()

    model_logger.save_model(accelerator, model, os.path.join(state_name, "lora.safetensors"))
    rank_state_path = os.path.join(
        state_path, f"rank_state_{accelerator.process_index}.pt",
    )
    _atomic_torch_save({
        "rng": _capture_rng_state(),
        "batch_cursor": int(batch_cursor),
    }, rank_state_path)

    if accelerator.is_main_process:
        payload = {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": accelerator.scaler.state_dict() if accelerator.scaler is not None else None,
        }
        _atomic_torch_save(payload, os.path.join(state_path, "optimizer_scheduler.pt"))
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        manifest = {
            "format_version": 2,
            "current_epoch": int(current_epoch),
            "local_batch_cursors": local_batch_cursors,
            "prepared_dataloader_batches": int(prepared_dataloader_batches),
            "global_step": model_logger.num_steps,
            "num_processes": accelerator.num_processes,
            "batch_size": int(batch_size),
            "gradient_accumulation_steps": int(gradient_accumulation_steps),
            "train_seed": train_seed,
            "data_seed": data_seed,
            "sampler": sampler_state_for_manifest(train_sampler),
            "metadata_fingerprint": metadata_fingerprint,
            "run_contract": run_contract,
            "run_contract_sha256": _sha256_json(run_contract),
            "lora_checkpoint": "lora.safetensors",
            "optimizer_scheduler": "optimizer_scheduler.pt",
            "rank_state_pattern": "rank_state_{process_index}.pt",
        }
        manifest_path = os.path.join(state_path, "manifest.json")
        _write_json_atomic(manifest, manifest_path)
        print(f"Complete training state saved to `{state_path}`.", flush=True)
    accelerator.wait_for_everyone()


def load_training_state(
    accelerator: Accelerator,
    optimizer,
    scheduler,
    model_logger: ModelLogger,
    state_path: str,
    *,
    dataloader,
    train_sampler,
    metadata_fingerprint,
    train_seed,
    data_seed,
    batch_size,
    gradient_accumulation_steps,
    num_workers,
    train_loader_generator,
    run_contract,
):
    payload_path = os.path.join(state_path, "optimizer_scheduler.pt")
    if not os.path.isfile(payload_path):
        raise FileNotFoundError(f"Incomplete training state: {state_path}")
    manifest = read_training_state_manifest(state_path)

    if manifest["format_version"] == 1:
        resume_position = {
            "format_version": 1,
            "epoch": int(manifest["completed_epochs"]),
            "batch_cursor": 0,
        }
        if accelerator.is_main_process:
            saved_processes = int(manifest["num_processes"])
            if saved_processes != accelerator.num_processes:
                print(
                    f"Warning: training state used {saved_processes} processes; "
                    f"resuming with {accelerator.num_processes}.",
                    flush=True,
                )
            print(
                "V1 training state resumes at an epoch boundary only; exact "
                "mid-epoch resume starts with format v2.",
                flush=True,
            )
    else:
        current_epoch = int(manifest["current_epoch"])
        train_sampler.set_epoch(current_epoch)
        _seed_dataloader_generator(
            train_loader_generator, data_seed, current_epoch,
        )
        dataloader.set_epoch(current_epoch)
        expected = {
            "num_processes": accelerator.num_processes,
            "batch_size": int(batch_size),
            "gradient_accumulation_steps": int(gradient_accumulation_steps),
            "train_seed": train_seed,
            "data_seed": data_seed,
            "metadata_fingerprint": metadata_fingerprint,
            "sampler": sampler_state_for_manifest(train_sampler),
            "prepared_dataloader_batches": len(dataloader),
            "run_contract": run_contract,
        }
        validate_training_state_manifest(manifest, expected)
        saved_cursors = _validate_rank_cursor_agreement(
            manifest.get("local_batch_cursors", []), "state load manifest",
        )
        if len(saved_cursors) != accelerator.num_processes:
            raise ValueError(
                "V2 manifest rank cursor count does not match num_processes."
            )
        rank_states = []
        for process_index in range(accelerator.num_processes):
            rank_state_path = os.path.join(
                state_path, f"rank_state_{process_index}.pt",
            )
            if not os.path.isfile(rank_state_path):
                raise FileNotFoundError(
                    f"Missing per-rank training state: {rank_state_path}"
                )
            rank_states.append(torch.load(
                rank_state_path, map_location="cpu", weights_only=False,
            ))
        rank_state_cursors = _validate_rank_cursor_agreement(
            [state["batch_cursor"] for state in rank_states],
            "state load rank files",
        )
        if rank_state_cursors != saved_cursors:
            raise ValueError(
                "Per-rank batch cursors do not match the V2 manifest."
            )
        rank_state = rank_states[accelerator.process_index]
        batch_cursor = int(rank_state["batch_cursor"])
        if batch_cursor < 0 or batch_cursor > len(dataloader):
            raise ValueError(
                f"Saved batch cursor {batch_cursor} is outside 0..{len(dataloader)}."
            )
        if batch_cursor not in (0, len(dataloader)) and num_workers != 0:
            raise ValueError(
                "Exact mid-epoch resume requires --dataset_num_workers 0."
            )
        resume_position = {
            "format_version": 2,
            "epoch": current_epoch,
            "batch_cursor": batch_cursor,
            "rng": rank_state["rng"],
        }

    payload = torch.load(payload_path, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    if payload.get("scaler") is not None:
        if accelerator.scaler is None:
            raise ValueError("Checkpoint contains a mixed-precision scaler, but this run does not.")
        accelerator.scaler.load_state_dict(payload["scaler"])
    elif manifest["format_version"] == 2 and accelerator.scaler is not None:
        raise ValueError("This run has a mixed-precision scaler, but the checkpoint does not.")

    model_logger.num_steps = int(manifest["global_step"])
    if accelerator.is_main_process:
        print(
            f"Resumed optimizer, scheduler, counters, and RNG from `{state_path}` "
            f"at epoch {resume_position['epoch']}, "
            f"batch {resume_position['batch_cursor']}, "
            f"step {model_logger.num_steps}.",
            flush=True,
        )
    accelerator.wait_for_everyone()
    if manifest["format_version"] == 1:
        rng_path = os.path.join(
            state_path, f"rng_state_rank_{accelerator.process_index}.pt",
        )
        if os.path.isfile(rng_path):
            _restore_rng_state(torch.load(
                rng_path, map_location="cpu", weights_only=False,
            ))
        elif accelerator.is_main_process:
            print(
                "Warning: V1 has no RNG state for this process; it remains an "
                "epoch-boundary compatibility resume, not an exact mid-epoch resume.",
                flush=True,
            )
    else:
        _restore_rng_state(resume_position.pop("rng"))
    return resume_position


def mean_loss_across_processes(accelerator: Accelerator, loss: torch.Tensor):
    gathered_loss = accelerator.gather_for_metrics(loss.detach().float().reshape(1))
    return gathered_loss.mean()


def nonfinite_loss_ranks(accelerator: Accelerator, loss: torch.Tensor):
    local_finite = torch.isfinite(loss.detach()).reshape(1)
    gathered_finite = accelerator.gather(local_finite).detach().cpu().tolist()
    return [
        rank
        for rank, is_finite in enumerate(gathered_finite)
        if not bool(is_finite)
    ]


def run_validation_task(
    accelerator: Accelerator,
    validation_dataloader,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    load_from_cache: bool = False,
    max_batches: int = 0,
):
    if validation_dataloader is None:
        return None

    rng_state = _capture_rng_state()
    module_training_states = [
        (module, module.training) for module in model.modules()
    ]
    try:
        model.eval()
        losses = []
        max_batches = 0 if max_batches is None else max_batches
        iterator = _distributed_tqdm(
            validation_dataloader,
            accelerator,
            desc="validation",
        )
        for batch_id, data in enumerate(iterator):
            if max_batches > 0 and batch_id >= max_batches:
                break
            with torch.no_grad():
                if load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
            losses.append(mean_loss_across_processes(accelerator, loss))

        if not losses:
            if accelerator.is_main_process:
                print(
                    "Validation skipped: no validation batches were available.",
                    flush=True,
                )
            return None

        val_loss = torch.stack(losses).mean()
        model_logger.on_validation_end(accelerator, val_loss)
        return val_loss
    finally:
        for module, was_training in module_training_states:
            module.training = was_training
        _restore_rng_state(rng_state)


def launch_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    enable_model_cpu_offload: bool = False,
    enable_optimizer_cpu_offload: bool = False,
    cpu_offload_split_threshold: int = None,
    customized_optimizer: str = None,
    validation_dataset: torch.utils.data.Dataset = None,
    validation_steps: int = None,
    validation_num_batches: int = 0,
    batch_size: int = 1,
    seed: int = 0,
    data_seed: int = None,
    frame_bucketed_sampling: bool = False,
    disable_inline_validation: bool = False,
    save_training_state_steps: int = None,
    optimizer_param_group_max_numel: int = None,
    args = None,
    **kwargs,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        enable_model_cpu_offload = args.enable_model_cpu_offload
        enable_optimizer_cpu_offload = args.enable_optimizer_cpu_offload
        cpu_offload_split_threshold = args.cpu_offload_split_threshold
        customized_optimizer = args.customized_optimizer
        optimizer_param_group_max_numel = args.optimizer_param_group_max_numel
        validation_steps = args.validation_steps
        validation_num_batches = args.validation_num_batches
        batch_size = args.batch_size
        save_complete_training_state = args.save_training_state
        save_training_state_steps = args.save_training_state_steps
        resume_training_state = args.resume_training_state
        seed = args.seed
        data_seed = args.data_seed
        frame_bucketed_sampling = args.frame_bucketed_sampling
        disable_inline_validation = args.disable_inline_validation
        gradient_accumulation_steps = args.gradient_accumulation_steps
        fail_on_nonfinite_loss = args.fail_on_nonfinite_loss
        true_constant_lr = args.true_constant_lr
        max_train_steps = args.max_train_steps
    else:
        save_complete_training_state = False
        resume_training_state = None
        gradient_accumulation_steps = accelerator.gradient_accumulation_steps
        fail_on_nonfinite_loss = False
        true_constant_lr = False
        max_train_steps = None

    if optimizer_param_group_max_numel is not None and optimizer_param_group_max_numel <= 0:
        raise ValueError(
            "--optimizer_param_group_max_numel must be positive when set."
        )

    if data_seed is None:
        data_seed = seed
    if disable_inline_validation:
        validation_dataset = None
    if save_training_state_steps is not None and save_training_state_steps <= 0:
        raise ValueError("--save_training_state_steps must be positive when set.")
    if max_train_steps is not None and max_train_steps <= 0:
        raise ValueError(
            f"--max_train_steps must be positive when set, got {max_train_steps}."
        )
    if (
        args is None
        and (save_complete_training_state or save_training_state_steps is not None)
    ):
        raise ValueError(
            "Complete training-state saves require parsed args for the run contract."
        )

    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}.")
    if batch_size > 1 and not dataset.load_from_cache:
        raise ValueError("batch_size > 1 is supported only for cached training data.")
    if frame_bucketed_sampling and (dataset.load_from_cache or batch_size != 1):
        raise ValueError(
            "Frame-bucketed sampling requires non-cached data and batch_size=1."
        )
    if frame_bucketed_sampling and getattr(accelerator, "even_batches", True):
        raise ValueError(
            "Frame-bucketed sampling requires Accelerator "
            "DataLoaderConfiguration(even_batches=False)."
        )
    validate_frame_bucketed_inline_validation(
        frame_bucketed_sampling,
        validation_dataset,
        accelerator.num_processes,
    )
    if enable_model_cpu_offload and accelerator.num_processes > 1:
        raise ValueError("Model CPU offload is not supported for DDP training.")

    if accelerator.is_main_process:
        save_training_args(args)

    optimizer_class = get_optimizer_class(customized_optimizer)
    run_contract = (
        build_run_contract(args, accelerator, optimizer_class)
        if args is not None else None
    )
    optimizer_parameters = build_sized_optimizer_param_groups(
        model.trainable_modules(), optimizer_param_group_max_numel,
    )
    if optimizer_param_group_max_numel is not None and accelerator.is_main_process:
        group_sizes = [
            sum(parameter.numel() for parameter in group["params"])
            for group in optimizer_parameters
        ]
        print(
            "Optimizer parameters split into "
            f"{len(group_sizes)} groups; max_numel={max(group_sizes)} ",
            f"configured_limit={optimizer_param_group_max_numel}.",
            flush=True,
        )
    optimizer = optimizer_class(
        optimizer_parameters, lr=learning_rate, weight_decay=weight_decay,
    )
    if true_constant_lr:
        scheduler = torch.optim.lr_scheduler.ConstantLR(
            optimizer, factor=1.0, total_iters=1,
        )
    else:
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    collate_fn = collate_cached_batch if dataset.load_from_cache else lambda x: x[0]
    train_loader_generator = torch.Generator()
    _seed_dataloader_generator(train_loader_generator, data_seed, 0)
    if dataset.load_from_cache and batch_size > 1:
        train_sampler = CachedShapeBatchSampler(
            dataset, batch_size=batch_size, shuffle=True, seed=data_seed,
        )
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_sampler=train_sampler,
            collate_fn=collate_fn,
            num_workers=num_workers,
            generator=train_loader_generator,
        )
    else:
        if frame_bucketed_sampling:
            train_sampler = OnlineFrameBucketSampler(
                dataset,
                world_size=accelerator.num_processes,
                seed=data_seed,
            )
        else:
            train_sampler = EpochRandomSampler(dataset, seed=data_seed)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            collate_fn=collate_fn,
            num_workers=num_workers,
            generator=train_loader_generator,
        )
    metadata_fingerprint = dataset_metadata_fingerprint(dataset)
    validation_dataloader = None
    validation_load_from_cache = False
    if validation_dataset is not None:
        validation_loader_generator = torch.Generator()
        _seed_dataloader_generator(validation_loader_generator, data_seed, 0)
        validation_load_from_cache = validation_dataset.load_from_cache
        validation_collate_fn = collate_cached_batch if validation_dataset.load_from_cache else lambda x: x[0]
        if validation_load_from_cache and batch_size > 1:
            validation_batch_sampler = CachedShapeBatchSampler(
                validation_dataset,
                batch_size=batch_size,
                shuffle=False,
                seed=data_seed,
            )
            validation_dataloader = torch.utils.data.DataLoader(
                validation_dataset, batch_sampler=validation_batch_sampler,
                collate_fn=validation_collate_fn, num_workers=num_workers,
                generator=validation_loader_generator,
            )
        else:
            validation_dataloader = torch.utils.data.DataLoader(
                validation_dataset, batch_size=batch_size, shuffle=False,
                collate_fn=validation_collate_fn, num_workers=num_workers,
                generator=validation_loader_generator,
            )

    if enable_model_cpu_offload:
        if validation_dataloader is None:
            optimizer, dataloader, scheduler = accelerator.prepare(optimizer, dataloader, scheduler)
        else:
            optimizer, dataloader, validation_dataloader, scheduler = accelerator.prepare(optimizer, dataloader, validation_dataloader, scheduler)
        model.pipe.device = accelerator.device
        offload_manager = OffloadTrainingManager(model, accelerator.device, enable_optimizer_cpu_offload, cpu_offload_split_threshold)
    else:
        model.to(device=accelerator.device)
        if validation_dataloader is None:
            model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)
        else:
            model, optimizer, dataloader, validation_dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, validation_dataloader, scheduler)

    initialize_deepspeed_gradient_checkpointing(accelerator)
    resume_position = {
        "format_version": 2,
        "epoch": 0,
        "batch_cursor": 0,
    }
    if resume_training_state is not None:
        resume_position = load_training_state(
            accelerator,
            optimizer,
            scheduler,
            model_logger,
            resume_training_state,
            dataloader=dataloader,
            train_sampler=train_sampler,
            metadata_fingerprint=metadata_fingerprint,
            train_seed=seed,
            data_seed=data_seed,
            batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            num_workers=num_workers,
            train_loader_generator=train_loader_generator,
            run_contract=run_contract,
        )
    start_epoch = resume_position["epoch"]
    start_batch_cursor = resume_position["batch_cursor"]
    if start_batch_cursor == len(dataloader):
        start_epoch += 1
        start_batch_cursor = 0
    if start_epoch >= num_epochs:
        raise ValueError(
            f"Training state already reached epoch {start_epoch}, but --num_epochs={num_epochs}. "
            "Set --num_epochs to the new total epoch count."
        )

    last_training_state_step = None
    optimizer_step_started_at = None
    stop_training = False
    for epoch_id in range(start_epoch, num_epochs):
        train_sampler.set_epoch(epoch_id)
        _seed_dataloader_generator(
            train_loader_generator, data_seed, epoch_id,
        )
        dataloader.set_epoch(epoch_id)
        if isinstance(train_sampler, OnlineFrameBucketSampler):
            train_sampler.plan()
            if accelerator.is_main_process:
                ledger_path = train_sampler.write_ledger(model_logger.output_path)
                print(f"Epoch sample ledger saved to `{ledger_path}`.", flush=True)
            accelerator.wait_for_everyone()
        local_batch_cursor = (
            start_batch_cursor if epoch_id == start_epoch else 0
        )
        epoch_dataloader = dataloader
        if local_batch_cursor:
            epoch_dataloader = accelerator.skip_first_batches(
                dataloader, local_batch_cursor,
            )
            if hasattr(epoch_dataloader, "set_epoch"):
                epoch_dataloader.set_epoch(epoch_id)
        iterator = _distributed_tqdm(
            epoch_dataloader,
            accelerator,
            total=len(dataloader) - local_batch_cursor,
        )
        for local_batch_cursor, data in enumerate(
            iterator, start=local_batch_cursor + 1,
        ):
            if optimizer_step_started_at is None:
                optimizer_step_started_at = time.perf_counter()
            with accelerator.accumulate(model):
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                if fail_on_nonfinite_loss:
                    offending_ranks = nonfinite_loss_ranks(accelerator, loss)
                    if offending_ranks:
                        raise FloatingPointError(
                            "Non-finite loss before backward at optimizer step "
                            f"{model_logger.num_steps + 1}; offending ranks={offending_ranks}."
                        )
                learning_rate_used = float(optimizer.param_groups[0]["lr"])
                gradient_norm = None
                accelerator.backward(loss)
                if (
                    fail_on_nonfinite_loss
                    and accelerator.sync_gradients
                ):
                    gradient_norm = accelerator.clip_grad_norm_(
                        model.parameters(), 1.0,
                    )
                if enable_model_cpu_offload:
                    offload_manager.after_backward()
                optimizer.step()
                optimizer_step_skipped = bool(getattr(optimizer, "step_was_skipped", False))
                scheduler.step()
                optimizer.zero_grad()
                if accelerator.sync_gradients:
                    step_time_seconds = time.perf_counter() - optimizer_step_started_at
                    optimizer_step_started_at = None
                    samples_per_second = (
                        batch_size
                        * accelerator.num_processes
                        * gradient_accumulation_steps
                        / step_time_seconds
                    )
                    train_loss = mean_loss_across_processes(accelerator, loss) if model_logger.has_loggers_enabled() else loss.detach()
                    model_logger.on_step_end(
                        accelerator,
                        model,
                        save_steps,
                        train_loss=train_loss,
                        step_time_seconds=step_time_seconds,
                        samples_per_second=samples_per_second,
                        learning_rate=learning_rate_used if fail_on_nonfinite_loss else None,
                        gradient_norm=gradient_norm if fail_on_nonfinite_loss else None,
                        optimizer_step_skipped=float(optimizer_step_skipped) if fail_on_nonfinite_loss else None,
                    )
                    if fail_on_nonfinite_loss and optimizer_step_skipped:
                        raise FloatingPointError(
                            "DeepSpeed skipped optimizer step "
                            f"{model_logger.num_steps} after gradient overflow."
                        )
                    if (
                        max_train_steps is not None
                        and model_logger.num_steps >= max_train_steps
                    ):
                        stop_training = True
                        if accelerator.is_main_process:
                            print(
                                f"Reached bounded max_train_steps={max_train_steps}.",
                                flush=True,
                            )
                        break
                    if (
                        validation_dataloader is not None
                        and validation_steps is not None
                        and validation_steps > 0
                        and model_logger.num_steps % validation_steps == 0
                    ):
                        run_validation_task(
                            accelerator,
                            validation_dataloader,
                            model,
                            model_logger,
                            load_from_cache=validation_load_from_cache,
                            max_batches=validation_num_batches,
                        )
                    if (
                        save_training_state_steps is not None
                        and model_logger.num_steps % save_training_state_steps == 0
                    ):
                        save_training_state(
                            accelerator,
                            model,
                            optimizer,
                            scheduler,
                            model_logger,
                            current_epoch=epoch_id,
                            batch_cursor=local_batch_cursor,
                            prepared_dataloader_batches=len(dataloader),
                            train_sampler=train_sampler,
                            metadata_fingerprint=metadata_fingerprint,
                            train_seed=seed,
                            data_seed=data_seed,
                            batch_size=batch_size,
                            gradient_accumulation_steps=gradient_accumulation_steps,
                            run_contract=run_contract,
                        )
                        last_training_state_step = model_logger.num_steps
        if stop_training:
            break
        if validation_dataloader is not None:
            run_validation_task(
                accelerator,
                validation_dataloader,
                model,
                model_logger,
                load_from_cache=validation_load_from_cache,
                max_batches=validation_num_batches,
            )
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)
        if (
            save_complete_training_state
            and last_training_state_step != model_logger.num_steps
        ):
            save_training_state(
                accelerator,
                model,
                optimizer,
                scheduler,
                model_logger,
                current_epoch=epoch_id,
                batch_cursor=local_batch_cursor,
                prepared_dataloader_batches=len(dataloader),
                train_sampler=train_sampler,
                metadata_fingerprint=metadata_fingerprint,
                train_seed=seed,
                data_seed=data_seed,
                batch_size=batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                run_contract=run_contract,
            )
            last_training_state_step = model_logger.num_steps

    model_logger.on_training_end(accelerator, model, save_steps)

def launch_data_process_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args = None,
    **kwargs,
):
    if args is not None:
        num_workers = args.dataset_num_workers
        enable_model_cpu_offload = args.enable_model_cpu_offload
        enable_optimizer_cpu_offload = args.enable_optimizer_cpu_offload
        cpu_offload_split_threshold = args.cpu_offload_split_threshold
        
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0], num_workers=num_workers)
    if enable_model_cpu_offload:
        dataloader = accelerator.prepare(dataloader)
        offload_manager = OffloadTrainingManager(model, accelerator.device, enable_optimizer_cpu_offload, cpu_offload_split_threshold)
        model.pipe.device = accelerator.device
    else:
        model.to(device=accelerator.device)
        model, dataloader = accelerator.prepare(model, dataloader)
    
    for data_id, data in enumerate(tqdm(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                data = model(data)
                torch.save(data, save_path)
                if enable_model_cpu_offload:
                    offload_manager.after_backward()

def initialize_deepspeed_gradient_checkpointing(accelerator: Accelerator):
    if getattr(accelerator.state, "deepspeed_plugin", None) is not None:
        ds_config = accelerator.state.deepspeed_plugin.deepspeed_config
        if "activation_checkpointing" in ds_config:
            import deepspeed
            act_config = ds_config["activation_checkpointing"]
            deepspeed.checkpointing.configure(
                mpu_=None, 
                partition_activations=act_config.get("partition_activations", False),
                checkpoint_in_cpu=act_config.get("cpu_checkpointing", False),
                contiguous_checkpointing=act_config.get("contiguous_memory_optimization", False)
            )
        else:
            print("Do not find activation_checkpointing config in deepspeed config, skip initializing deepspeed gradient checkpointing.")
