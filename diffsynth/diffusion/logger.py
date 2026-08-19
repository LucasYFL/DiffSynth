import csv, os, torch
from accelerate import Accelerator


class TensorBoardLogger:
    def __init__(self, log_dir):
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir=log_dir)
        print(f"TensorBoard is enabled. Run `tensorboard --logdir={log_dir}` to visualize the training progress.")

    def log(self, key, value, step):
        self.writer.add_scalar(key, value, step)

    def close(self):
        if self.writer is not None:
            self.writer.close()


class CSVLogger:
    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        self.path = os.path.join(log_dir, "metrics.csv")
        self.file = open(self.path, "a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        if os.path.getsize(self.path) == 0:
            self.writer.writerow(["step", "key", "value"])
            self.file.flush()
        print(f"CSV metric logging is enabled at `{self.path}`.")

    def log(self, key, value, step):
        self.writer.writerow([step, key, value])
        self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


class SwanLabLogger:
    def __init__(self, project_name="DiffSynth-Studio", log_dir=None):
        import swanlab
        project_name = os.environ.get("SWANLAB_PROJECT", project_name)
        self.swanlab = swanlab
        self.swanlab.init(project=project_name, logdir=log_dir)
        print(f"SwanLab is enabled. Project: {project_name}")

    def log(self, key, value, step):
        self.swanlab.log({key: value}, step=step)

    def close(self):
        self.swanlab.finish()


class WandbLogger:
    def __init__(self, project_name="DiffSynth-Studio", log_dir=None):
        import wandb
        project_name = os.environ.get("WANDB_PROJECT", project_name)
        self.wandb = wandb
        self.run = self.wandb.init(project=project_name, dir=log_dir)
        print(f"Wandb is enabled. Project: {project_name}")

    def log(self, key, value, step):
        self.wandb.log({key: value}, step=step)

    def close(self):
        self.wandb.finish()


class ModelLogger:
    def __init__(
        self, output_path, remove_prefix_in_ckpt=None, state_dict_converter=lambda x: x,
        disable_model_save=False,
        verify_trainable_parameters_finite=False,
        enable_csv_log=False,
        enable_tensorboard_log=False,
        enable_swanlab_log=False, swanlab_project="DiffSynth-Studio",
        enable_wandb_log=False, wandb_project="DiffSynth-Studio",
    ):
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        self.disable_model_save = disable_model_save
        self.verify_trainable_parameters_finite = verify_trainable_parameters_finite
        self.last_finite_verified_step = None
        self.num_steps = 0
        # Loggers
        self.enable_csv_log = enable_csv_log
        self.enable_tensorboard_log = enable_tensorboard_log
        self.enable_swanlab_log = enable_swanlab_log
        self.swanlab_project = swanlab_project
        self.enable_wandb_log = enable_wandb_log
        self.wandb_project = wandb_project
        self.loggers = []
        self.loggers_initialized = False

    def init_loggers(self):
        if self.enable_csv_log:
            self.loggers.append(CSVLogger(os.path.join(self.output_path, "csv_log")))
        if self.enable_tensorboard_log:
            self.loggers.append(TensorBoardLogger(os.path.join(self.output_path, "tensorboard_log")))
        if self.enable_swanlab_log:
            self.loggers.append(SwanLabLogger(project_name=self.swanlab_project, log_dir=os.path.join(self.output_path, "swanlab_log")))
        if self.enable_wandb_log:
            self.loggers.append(WandbLogger(project_name=self.wandb_project, log_dir=os.path.join(self.output_path, "wandb_log")))
        self.loggers_initialized = True

    def has_loggers_enabled(self):
        return self.enable_csv_log or self.enable_tensorboard_log or self.enable_swanlab_log or self.enable_wandb_log

    def metric_value(self, value):
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().item()
        return float(value)

    def log_metrics(self, accelerator: Accelerator, metrics, step=None, print_metrics=False):
        if not accelerator.is_main_process:
            return
        if not self.loggers_initialized:
            self.init_loggers()
        if step is None:
            step = self.num_steps
        cleaned_metrics = {key: self.metric_value(value) for key, value in metrics.items() if value is not None}
        for key, value in cleaned_metrics.items():
            for logger in self.loggers:
                logger.log(key, value, step)
        if print_metrics and cleaned_metrics:
            message = ", ".join(f"{key}={value:.6f}" for key, value in cleaned_metrics.items())
            print(f"Metrics at step {step}: {message}", flush=True)

    def assert_trainable_parameters_finite(
        self, accelerator: Accelerator, model: torch.nn.Module,
    ):
        if not self.verify_trainable_parameters_finite:
            return
        if self.last_finite_verified_step == self.num_steps:
            return

        accelerator.wait_for_everyone()
        finite_checks = []
        checked_numel = 0
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            tensor = getattr(parameter, "ds_tensor", None)
            if tensor is None:
                tensor = parameter
            if tensor.numel() == 0:
                continue
            tensor = tensor.detach()
            finite_checks.append((name, torch.isfinite(tensor).all()))
            checked_numel += tensor.numel()

        if finite_checks:
            checks_by_device = {}
            for _, check in finite_checks:
                checks_by_device.setdefault(check.device, []).append(check)
            device_checks = [
                torch.stack(checks).all().to(accelerator.device)
                for checks in checks_by_device.values()
            ]
            local_ok = torch.stack(device_checks).all().to(dtype=torch.int32)
        else:
            local_ok = torch.zeros((), dtype=torch.int32, device=accelerator.device)
        gathered = accelerator.gather(local_ok.reshape(1))
        statuses = gathered.detach().cpu().reshape(-1).tolist()
        offending_ranks = [rank for rank, status in enumerate(statuses) if not status]
        if offending_ranks:
            local_bad = [
                name for name, check in finite_checks
                if not bool(check.detach().cpu().item())
            ]
            if not finite_checks:
                local_bad = ["<no local trainable parameter shards>"]
            rank = getattr(accelerator, "process_index", 0)
            raise FloatingPointError(
                f"Non-finite trainable parameters after step {self.num_steps}; "
                f"offending ranks={offending_ranks}; rank {rank} first={local_bad[:8]}."
            )

        self.last_finite_verified_step = self.num_steps
        if accelerator.is_main_process:
            print(
                f"Verified trainable parameters finite at step {self.num_steps}; "
                f"local_numel={checked_numel}.",
                flush=True,
            )

    def on_step_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None, **kwargs):
        self.num_steps += 1
        train_loss = kwargs.get("train_loss", kwargs.get("loss"))
        if self.has_loggers_enabled():
            metrics = {}
            if train_loss is not None:
                metrics.update({"loss": train_loss, "train/loss": train_loss})
            for key in (
                "step_time_seconds", "samples_per_second", "learning_rate",
                "gradient_norm", "optimizer_step_skipped",
            ):
                if kwargs.get(key) is not None:
                    metrics[f"train/{key}"] = kwargs[key]
            if metrics:
                self.log_metrics(accelerator, metrics, step=self.num_steps)
        if save_steps is not None and self.num_steps % save_steps == 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")

    def on_validation_end(self, accelerator: Accelerator, val_loss, prefix="val"):
        self.log_metrics(accelerator, {f"{prefix}/loss": val_loss}, step=self.num_steps, print_metrics=True)

    def on_epoch_end(self, accelerator: Accelerator, model: torch.nn.Module, epoch_id):
        self.save_model(accelerator, model, f"epoch-{epoch_id}.safetensors")

    def on_training_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None):
        try:
            self.assert_trainable_parameters_finite(accelerator, model)
            if save_steps is not None and self.num_steps % save_steps != 0:
                self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")
        finally:
            for logger in self.loggers:
                logger.close()

    def save_model(self, accelerator: Accelerator, model: torch.nn.Module, file_name):
        self.assert_trainable_parameters_finite(accelerator, model)
        if self.disable_model_save:
            return
        accelerator.wait_for_everyone()
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            accelerator.save(state_dict, path, safe_serialization=True)
