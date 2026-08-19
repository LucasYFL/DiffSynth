import torch, os, argparse, accelerate, warnings
from diffsynth.core import UnifiedDataset
from diffsynth.core.data.operators import LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.diffusion import *
from diffsynth.diffusion.runner import (
    resolve_activation_checkpoint_cpu_offload,
    validate_activation_checkpoint_offload_config,
    validate_frame_bucketed_inline_validation,
)
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def synchronized_max_num_frames(local_num_frames, device):
    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    ):
        frame_count = torch.tensor(
            local_num_frames, device=device, dtype=torch.int64,
        )
        torch.distributed.all_reduce(
            frame_count, op=torch.distributed.ReduceOp.MAX,
        )
        return int(frame_count.item())
    return int(local_num_frames)


class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None, audio_processor_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_alpha=None, lora_dropout=0.0, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        gradient_checkpointing_offload_min_frames=None,
        allow_disable_gradient_checkpointing=False,
        redirect_common_files=True,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        resume_from_checkpoint=None, remove_prefix_in_ckpt=None, strict_resume_from_checkpoint=False,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
    ):
        super().__init__()
        validate_activation_checkpoint_offload_config(
            use_gradient_checkpointing,
            use_gradient_checkpointing_offload,
            gradient_checkpointing_offload_min_frames,
        )
        # Warning
        if not use_gradient_checkpointing and not allow_disable_gradient_checkpointing:
            warnings.warn("Gradient checkpointing is detected as disabled. To prevent out-of-memory errors, the training framework will forcibly enable gradient checkpointing.")
            use_gradient_checkpointing = True

        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
        tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/") if tokenizer_path is None else ModelConfig(tokenizer_path)
        audio_processor_config = self.parse_path_or_model_id(audio_processor_path)
        self.pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config, audio_processor_config=audio_processor_config, redirect_common_files=redirect_common_files)
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)
        self.resume_from_checkpoint(resume_from_checkpoint, remove_prefix_in_ckpt, strict_resume_from_checkpoint)
        
        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe,
            trainable_models=trainable_models,
            lora_base_model=lora_base_model,
            lora_target_modules=lora_target_modules,
            lora_rank=lora_rank,
            lora_checkpoint=lora_checkpoint,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            preset_lora_path=preset_lora_path,
            preset_lora_model=preset_lora_model,
            task=task,
        )
        
        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.gradient_checkpointing_offload_min_frames = (
            gradient_checkpointing_offload_min_frames
        )
        self._logged_activation_checkpoint_offload_modes = set()
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
        }
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        
    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        for extra_input in extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                inputs_shared[extra_input] = data[extra_input][0]
            else:
                inputs_shared[extra_input] = data[extra_input]
        if inputs_shared.get("framewise_decoding", False):
            # WanToDance global model
            inputs_shared["num_frames"] = 4 * (len(data["video"]) - 1) + 1
        return inputs_shared
    
    def get_pipeline_inputs(self, data):
        local_num_frames = len(data["video"])
        global_max_num_frames = local_num_frames
        if self.training:
            global_max_num_frames = synchronized_max_num_frames(
                local_num_frames, self.pipe.device,
            )
        activation_checkpoint_cpu_offload = (
            resolve_activation_checkpoint_cpu_offload(
                self.use_gradient_checkpointing,
                self.use_gradient_checkpointing_offload,
                self.gradient_checkpointing_offload_min_frames,
                global_max_num_frames,
            )
        )
        if (
            activation_checkpoint_cpu_offload
            not in self._logged_activation_checkpoint_offload_modes
        ):
            if (
                not torch.distributed.is_available()
                or not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0
            ):
                print(
                    "Activation-checkpoint CPU offload "
                    f"{'enabled' if activation_checkpoint_cpu_offload else 'disabled'} "
                    f"for synchronized max {global_max_num_frames} frames "
                    f"(threshold={self.gradient_checkpointing_offload_min_frames}).",
                    flush=True,
                )
            self._logged_activation_checkpoint_offload_modes.add(
                activation_checkpoint_cpu_offload
            )
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {}
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": local_num_frames,
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": activation_checkpoint_cpu_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega
    
    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


def wan_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument("--audio_processor_path", type=str, default=None, help="Path to the audio processor. If provided, the processor will be used for Wan2.2-S2V model.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    parser.add_argument("--framewise_decoding", default=False, action="store_true", help="Enable it if this model is a WanToDance global model.")
    parser.add_argument("--allow_disable_gradient_checkpointing", default=False, action="store_true", help="Allow experiments that truly disable gradient checkpointing instead of forcing it back on.")
    parser.add_argument("--gradient_checkpointing_offload_min_frames", type=int, default=None, help="Enable activation-checkpoint CPU offload only when the synchronized global maximum decoded clip length is at least this positive frame count. None preserves static offload.")
    parser.add_argument("--redirect_common_files", dest="redirect_common_files", default=True, action="store_true", help="Redirect shared Wan common files to DiffSynth converted safetensors.")
    parser.add_argument("--no_redirect_common_files", dest="redirect_common_files", action="store_false", help="Use the exact common files requested in model_id_with_origin_paths/model_paths.")
    return parser


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()
    if args.data_seed is None:
        args.data_seed = args.seed
    validate_activation_checkpoint_offload_config(
        args.use_gradient_checkpointing,
        args.use_gradient_checkpointing_offload,
        args.gradient_checkpointing_offload_min_frames,
    )
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    accelerate.utils.set_seed(args.seed, device_specific=False)
    if args.resume_training_state is not None:
        resume_lora_path = os.path.join(args.resume_training_state, "lora.safetensors")
        if not os.path.isfile(resume_lora_path):
            raise FileNotFoundError(f"Missing LoRA weights in training state: {resume_lora_path}")
        if args.lora_checkpoint is not None and os.path.abspath(args.lora_checkpoint) != os.path.abspath(resume_lora_path):
            raise ValueError("--lora_checkpoint conflicts with --resume_training_state.")
        args.lora_checkpoint = resume_lora_path
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_config=accelerate.DataLoaderConfiguration(
            even_batches=not args.frame_bucketed_sampling,
        ),
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    if args.enable_model_cpu_offload and accelerator.num_processes > 1:
        raise ValueError("--enable_model_cpu_offload is not supported with DDP.")
    data_file_keys = args.data_file_keys.split(",")
    special_operator_map = {
        "animate_face_video": ToAbsolutePath(args.dataset_base_path) >> LoadVideo(args.num_frames, 4, 1, frame_processor=ImageCropAndResize(512, 512, None, 16, 16)),
        "wantodance_music_path": ToAbsolutePath(args.dataset_base_path),
    }
    if "input_audio" in data_file_keys:
        special_operator_map["input_audio"] = ToAbsolutePath(args.dataset_base_path) >> LoadAudio(sr=16000)
    main_data_operator = UnifiedDataset.default_video_operator(
        base_path=args.dataset_base_path,
        max_pixels=args.max_pixels,
        height=args.height,
        width=args.width,
        height_division_factor=16,
        width_division_factor=16,
        num_frames=args.num_frames,
        time_division_factor=4 if not args.framewise_decoding else 1,
        time_division_remainder=1 if not args.framewise_decoding else 0,
    )
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=data_file_keys,
        main_data_operator=main_data_operator,
        special_operator_map=special_operator_map,
    )
    validation_dataset = None
    if (
        not args.disable_inline_validation
        and args.validation_dataset_metadata_path is not None
    ):
        validation_dataset = UnifiedDataset(
            base_path=args.dataset_base_path,
            metadata_path=args.validation_dataset_metadata_path,
            repeat=1,
            data_file_keys=data_file_keys,
            main_data_operator=main_data_operator,
            special_operator_map=special_operator_map,
        )
    validate_frame_bucketed_inline_validation(
        args.frame_bucketed_sampling,
        validation_dataset,
        accelerator.num_processes,
    )
    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        audio_processor_path=args.audio_processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        gradient_checkpointing_offload_min_frames=args.gradient_checkpointing_offload_min_frames,
        allow_disable_gradient_checkpointing=args.allow_disable_gradient_checkpointing,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        resume_from_checkpoint=args.resume_from_checkpoint,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        strict_resume_from_checkpoint=args.strict_resume_from_checkpoint,
        task=args.task,
        device="cpu" if (args.initialize_model_on_cpu or args.enable_model_cpu_offload) else accelerator.device,
        redirect_common_files=args.redirect_common_files,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
    )
    if args.resume_training_state is None:
        accelerate.utils.set_seed(args.seed, device_specific=True)
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        disable_model_save=args.disable_model_save,
        verify_trainable_parameters_finite=args.fail_on_nonfinite_loss,
        enable_csv_log=args.enable_csv_log,
        enable_tensorboard_log=args.enable_tensorboard_log,
        enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project,
        enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project,
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
        "direct_distill": launch_training_task,
        "direct_distill:train": launch_training_task,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, validation_dataset=validation_dataset, args=args)
