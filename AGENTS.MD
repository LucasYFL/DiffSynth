# BioLab Wan2.2 LoRA Agent Notes

Last updated: 2026-07-16
Active checkout: `/workspace/yifu/code/DiffSynth`

## Active Server: Runpod H200

The changes in this checkout were updated for the Runpod server, not the older Slurm cluster.

- Do not use Slurm commands (`sbatch`, `srun`, queue nodes) on this server.
- This Runpod has 6 NVIDIA H200 GPUs indexed `0..5`.
- The server is shared. If `CUDA_VISIBLE_DEVICES` is unset, the BioLab launchers default to the last GPU via `nvidia-smi`; on this host that is GPU `5`.
- Override manually when coordinating with other users, for example `CUDA_VISIBLE_DEVICES=4` or `CUDA_VISIBLE_DEVICES=3,4,5`.
- Python environment manager is `uv`; default env prefix is `.venv-biolab-wan`.
- Dataset roots on this server:
  - FineBio: `/workspace/shilong/data/finebio` (currently a symlink to `/workspace/shilong/data/cong-lab__finebio`)
  - LSV: `/workspace/shilong/data/cong-lab__lsv`

## Server Profiles

Shared BioLab scripts source `examples/wanvideo/biolab_lora/biolab_profile.sh`.

- `BIOLAB_SERVER_PROFILE=auto` defaults to `runpod` when `/workspace/shilong/data` exists; otherwise it falls back to `slurm`.
- Runpod profile defaults: `BIOLAB_ENV_MANAGER=uv`, `ENV_PREFIX=.venv-biolab-wan`, FineBio `/workspace/shilong/data/finebio`, LSV `/workspace/shilong/data/cong-lab__lsv`, and default `CUDA_VISIBLE_DEVICES` to the last GPU.
- Slurm profile defaults: `BIOLAB_ENV_MANAGER=conda`, `ENV_PREFIX=.conda/envs/diffsynth-biolab-wan`, FineBio `/scratch/gpfs/MENGDIW/yl5928/LabOS/finebio`, and LSV `/scratch/gpfs/MENGDIW/yl5928/LabOS/LSV_slim/LSV`.
- Force Slurm behavior with `BIOLAB_SERVER_PROFILE=slurm BIOLAB_ENV_MANAGER=conda`.
- Force custom paths with `ENV_PREFIX`, `FINEBIO_ROOT`, `LSV_ROOT`, `DATASET_ROOT`, and `DIFFSYNTH_MODEL_BASE_PATH`.

## Core Training Decisions

- Target first-frame-conditioned Wan2.2 LoRA training.
- First-frame conditioning is mandatory for BioLab runs.
- Use `examples/wanvideo/model_training/train.py` with `--extra_inputs input_image`; DiffSynth's Wan trainer conditions on `data["video"][0]`.
- Current preferred model is Wan2.2 I2V A14B (`Wan-AI/Wan2.2-I2V-A14B`). It trains as two LoRA runs: high-noise timesteps `0..0.358` and low-noise timesteps `0.358..1`.
- Wan2.2 TI2V 5B remains a smaller smoke/debug option, but it is no longer the preferred BioLab target.
- Stage model files into repo-local `models/` with `hf download --local-dir` or `huggingface-cli download --local-dir`.
- FineBio: use only first-person videos, identified as `finebio/videos/<video_id>.mp4` without `_T#`.
- LSV: use only `aligned=true` FPV-like rows from `data/clips.parquet`, preferring `video_640_path`. The prep default is `--lsv-view-roles fpv`, where normalized FPV includes native `fpv`, DJI `tpv`, and multiview `HD` / `Head` rows; use `--lsv-view-roles all` only for explicit mixed-view ablations.
- The completed FineBio atomic-phase A14B run used LoRA rank 128 on
  `q,k,v,o,ffn.0,ffn.2`. The pending, not-yet-launched review recipe uses rank
  256, alpha 256, dropout 0.05, and one epoch. Rank 64 remains the verified safer fallback.

## Runpod Commands

Prepare the uv environment:

```bash
bash examples/wanvideo/biolab_lora/setup_env.sh
```

Download Wan2.2 and tokenizer files:

```bash
bash examples/wanvideo/biolab_lora/download_wan22_ti2v_5b_models.sh
```

Prepare a small runpod smoke dataset:

```bash
.venv-biolab-wan/bin/python examples/wanvideo/biolab_lora/prepare_biolab_wan_dataset.py \
  --sources lsv \
  --max-lsv-rows 2 \
  --max-clips 2 \
  --output-root data/biolab_wan_lora_split_smoke \
  --overwrite
```

Run the 1-GPU smoke. If `CUDA_VISIBLE_DEVICES` is unset, this uses GPU `5` on the current runpod host:

```bash
bash examples/wanvideo/biolab_lora/smoke_train_1gpu_with_mem.sh
```

Run a direct 1-GPU train command:

```bash
export CUDA_VISIBLE_DEVICES=5
export DATASET_ROOT=data/biolab_wan_lora_split_smoke
export OUTPUT_PATH=models/train/biolab_wan22_ti2v_5b_lora_smoke_1gpu_runpod
export NUM_EPOCHS=1 DATASET_REPEAT=1 SAVE_STEPS=1000000
bash examples/wanvideo/biolab_lora/train_wan22_ti2v_5b_lora.sh
```

## Slurm-Compatible Commands

Use the same scripts, but force the Slurm profile and scheduler-managed GPU visibility:

```bash
BIOLAB_SERVER_PROFILE=slurm BIOLAB_ENV_MANAGER=conda bash examples/wanvideo/biolab_lora/setup_env.sh
```

For Slurm jobs, let the scheduler set visible GPUs, or pass a job-local value explicitly:

```bash
export BIOLAB_SERVER_PROFILE=slurm BIOLAB_ENV_MANAGER=conda
export CUDA_VISIBLE_DEVICES=0,1,2,3
export ACCELERATE_CONFIG=examples/wanvideo/biolab_lora/accelerate_config_4gpu.yaml
export LORA_RANK=64 LORA_TARGET_MODULES=q,k,v,o,ffn.0,ffn.2
export GRADIENT_ACCUMULATION_STEPS=1 DATASET_NUM_WORKERS=0 SAVE_STEPS=500
bash examples/wanvideo/biolab_lora/train_wan22_ti2v_5b_lora.sh
```

## Files Added For BioLab

- `examples/wanvideo/biolab_lora/biolab_profile.sh`
- `examples/wanvideo/biolab_lora/prepare_biolab_wan_dataset.py`
- `examples/wanvideo/biolab_lora/setup_env.sh`
- `examples/wanvideo/biolab_lora/download_wan22_ti2v_5b_models.sh`
- `examples/wanvideo/biolab_lora/download_wan22_i2v_a14b_models.sh`
- `examples/wanvideo/biolab_lora/train_wan22_ti2v_5b_lora.sh`
- `examples/wanvideo/biolab_lora/train_wan22_i2v_a14b_lora.sh`
- `examples/wanvideo/biolab_lora/accelerate_config_single_gpu.yaml`
- `examples/wanvideo/biolab_lora/accelerate_config_4gpu.yaml`
- `examples/wanvideo/biolab_lora/accelerate_config_6gpu.yaml`
- `examples/wanvideo/biolab_lora/smoke_train_1gpu_with_mem.sh`
- `examples/wanvideo/biolab_lora/smoke_train_wan22_i2v_a14b_1gpu_with_mem.sh`
- `examples/wanvideo/biolab_lora/sweep_lora_smoke_1gpu.sh`
- `examples/wanvideo/biolab_lora/sweep_wan22_i2v_a14b_frames_1gpu.sh`
- `examples/wanvideo/biolab_lora/summarize_lora_checkpoint.py`
- `examples/wanvideo/biolab_lora/generate_test_comparison.py`
- `examples/wanvideo/biolab_lora/generate_test_comparison.sh`
- `examples/wanvideo/biolab_lora/generate_test_base.sh`
- `examples/wanvideo/biolab_lora/generate_test_finetuned.sh`
- `examples/wanvideo/biolab_lora/README.md`


## Wan2.2 I2V A14B Notes

- Full A14B I2V model payload is about `126 GB` decimal, shown as `118G` by `du -sh`, plus temporary download overhead.
- Repo-local A14B model path on this runpod: `models/Wan-AI/Wan2.2-I2V-A14B`.
- Required files: six high-noise DiT shards, six low-noise DiT shards, `models_t5_umt5-xxl-enc-bf16.pth`, `Wan2.1_VAE.pth`, and tokenizer files under `google/umt5-xxl`.
- A14B trains as two LoRA runs: high-noise timesteps `0..0.358` and low-noise timesteps `0.358..1`.
- Rank-64 smoke batch size was `1` clip per optimizer step: one GPU process, DataLoader default `batch_size=1`, and `GRADIENT_ACCUMULATION_STEPS=1`. Each clip was 49 frames at 480x832, and `DATASET_REPEAT=1` produced 2 optimizer steps from the 2-row smoke dataset.

A14B download command:

```bash
bash examples/wanvideo/biolab_lora/download_wan22_i2v_a14b_models.sh
```

Rank-64 smoke commands:

```bash
export DATASET_ROOT=data/biolab_wan_lora_runpod_smoke_1gpu
export LORA_RANK=64
export WAN_NOISE_STAGE=high
export OUTPUT_PATH=models/train/biolab_wan22_i2v_a14b_high_noise_lora_runpod_smoke_1gpu_r64
bash examples/wanvideo/biolab_lora/smoke_train_wan22_i2v_a14b_1gpu_with_mem.sh

export WAN_NOISE_STAGE=low
export OUTPUT_PATH=models/train/biolab_wan22_i2v_a14b_low_noise_lora_runpod_smoke_1gpu_r64
bash examples/wanvideo/biolab_lora/smoke_train_wan22_i2v_a14b_1gpu_with_mem.sh
```

A14B frame/rank sweep command. The sweep prepares full-step smoke clips with `--window-duration 0`, compresses each step to the requested frame cap, and refuses to start if the selected GPU appears busy unless `ALLOW_BUSY_GPU=1` is set:

```bash
export CUDA_VISIBLE_DEVICES=5
export FRAME_SWEEP=81,121,161,241
export RANK_SWEEP=64,128
export WAN_NOISE_STAGE=high
export SMOKE_CLIPS=1
bash examples/wanvideo/biolab_lora/sweep_wan22_i2v_a14b_frames_1gpu.sh
```

Current high-noise rank-128, 6-GPU, 401-frame launch template. Use a persistent terminal, tmux, or a detached session. Keep the venv bin first on `PATH` so the launcher uses `.venv-biolab-wan/bin/accelerate`.

```bash
cd /workspace/yifu/code/DiffSynth
export PATH="${PWD}/.venv-biolab-wan/bin:${PATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export ACCELERATE_CONFIG=examples/wanvideo/biolab_lora/accelerate_config_6gpu.yaml
export DATASET_ROOT=data/biolab_wan_lora_bucket_8fps_17f401_832x480
export OUTPUT_PATH=models/train/biolab_wan22_i2v_a14b_rank128_6gpu_1epoch_401f_high_gc_offload
export WAN_NOISE_STAGE=high
export NUM_FRAMES=401 HEIGHT=480 WIDTH=832
export LORA_RANK=128 LORA_TARGET_MODULES=q,k,v,o,ffn.0,ffn.2
export NUM_EPOCHS=1 DATASET_REPEAT=1
export GRADIENT_ACCUMULATION_STEPS=1 DATASET_NUM_WORKERS=0
export SAVE_STEPS=1000000 VALIDATION_NUM_BATCHES=8 ENABLE_CSV_LOG=1
export USE_GRADIENT_CHECKPOINTING=1 USE_GRADIENT_CHECKPOINTING_OFFLOAD=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_NVLS_ENABLE=0
bash examples/wanvideo/biolab_lora/train_wan22_i2v_a14b_lora.sh
```

## Test-Split Visual Comparison

- Use `generate_test_base.sh` and `generate_test_finetuned.sh` to run the original and completed two-expert LoRA models separately. Both use the shared deterministic comparison driver, so identical arguments select the same test rows, prompts, first frames, seeds, and generation settings.
- The shared `generate_test_comparison.sh` launcher is pinned to uv and `.venv-biolab-wan` via `uv run --active --no-sync --offline`.
- Dry runs write `manifest.csv`, per-example `metadata.json`, symlinked `input.jpg`/`target.mp4`, and `index.html` without importing the Wan pipeline or using GPU.
- The finetuned wrapper loads the completed high-noise `step-613.safetensors` into `pipe.dit` and low-noise `step-613.safetensors` into `pipe.dit2`. Override with `HIGH_LORA` and `LOW_LORA` when needed.
- Defaults: `metadata_test.csv` from `data/biolab_wan_lora_bucket_8fps_17f401_832x480`, the first 10 FineBio plus first 10 LSV rows, output `outputs/biolab_wan22_i2v_a14b_test_compare`, and each row's full ground-truth `num_frames`. Each review card includes the original clip. A positive `--max-num-frames` is only for intentionally capped previews.

No-GPU manifest check:

```bash
bash examples/wanvideo/biolab_lora/generate_test_base.sh --dry-run
bash examples/wanvideo/biolab_lora/generate_test_finetuned.sh --dry-run
```

Generate matching original and finetuned outputs. Either command may run first:

```bash
bash examples/wanvideo/biolab_lora/generate_test_base.sh
bash examples/wanvideo/biolab_lora/generate_test_finetuned.sh
```

Pass the same explicit selection arguments to both commands when overriding defaults, for example `--row-indices 0,17,42,99`.

## Known Dataset Behavior

- `prepare_biolab_wan_dataset.py` writes `metadata.csv`, `metadata_train.csv`, `metadata_test.csv`, and `stats.json`.
- `prepare_biolab_wan_dataset.py` supports `--extract-workers N` for parallel ffmpeg clip extraction. `1` keeps the original sequential behavior.
- Train/test split is deterministic and grouped by `source_dataset,source_video_id` by default.
- By default, each annotated protocol step remains one clip (`--window-duration 0`). Use `--frame-count-mode bucket` for variable-length Wan clips rounded down to `4n+1`; current full-run settings are 8 fps, 832x480 padded output, `17 <= num_frames <= 401`, and too-long discard above `401 * 2 = 802` raw frames. Set training `NUM_FRAMES=401` for this bucketed dataset.
- Current bucketed full dataset: `data/biolab_wan_lora_bucket_8fps_17f401_832x480`. It has 4074 clips and is about `9.4G`: 3470 FineBio and 604 normalized-FPV LSV, split into 3676 train and 398 test rows. Skipped counts were 89 too short, 19 nonpositive duration, and 10 too long above the 2x cap cutoff. Frame actions: 4006 rounded down to the nearest `4n+1`, 68 capped to 401. Every generated clip is 17..401 frames and satisfies `4n+1`.
- The previous 241-frame dataset was `data/biolab_wan_lora_bucket_8fps_17f241_832x480` with 4078 clips, but it is no longer the active prepared dataset and may have been removed locally.
- Current processed duration at 8 fps is about 13.549 h from FineBio and 2.481 h from LSV.
- Current LSV processed clips include DJI, XM/glass, and multiview HD/head sources: 337 DJI clips, 214 XM clips, and 53 MV clips. All MV source basenames in the current dataset include `HD`.
- FineBio rich protocols live in `standardized/protocols_rich/*.json` and include step text plus `t_start`/`t_end`.
- LSV `data/clips.parquet` contains `aligned`, `video_640_path`, and embedded `protocol_json` with timed demonstrated steps.
- LSV `not_demonstrated` protocol steps are not treated as failures because they do not correspond to a usable demonstrated clip. Missing-time and nonpositive-duration problems are skipped; the diagnostic CSV is `data/biolab_wan_lora_step_length_analysis/missing_or_nonpositive_protocol_steps.csv`.
- Prompt design uses three templates: `rich_step` for step-level materials/equipment/visible objects, `protocol_card` for protocol-level materials/equipment, and `sparse` when only step text/context are available. All templates are FPV-first and explicitly state that the provided first frame is the conditioning image and exact frame 0; they teach viewpoint, gloved hands, camera motion, object interaction, and visual outcome. LSV prompts use the normalized training view role, so DJI `tpv` and multiview `HD` / `Head` clips are prompted as first-person. Scientific unit text is normalized to ASCII (`uL`, `CO2`, `37 degrees C`).

## Training And Logging Behavior

- Training supports optional validation loss through `--validation_dataset_metadata_path`, `--validation_steps`, and `--validation_num_batches`. The A14B launcher auto-uses `${DATASET_ROOT}/metadata_test.csv` when present.
- Dependency-free CSV metric logging is available with `--enable_csv_log`; launcher default is `ENABLE_CSV_LOG=1`. Metrics are written under `${OUTPUT_PATH}/csv_log/metrics.csv` and include training loss and validation loss.
- `examples/wanvideo/model_training/train.py` defaults to gradient checkpointing. Use `USE_GRADIENT_CHECKPOINTING=0` plus `--allow_disable_gradient_checkpointing` only for explicit no-GC probes. Use `USE_GRADIENT_CHECKPOINTING_OFFLOAD=1` for GC CPU offload.
- A previous rank-128, 6-GPU, 241-frame high-noise run hit CUDA OOM without enough memory margin. A GC-offload 6-GPU run was launched later and then killed by request before completion.
- `NCCL_NVLS_ENABLE=0` is required on the current Runpod H200 container for 6-GPU NCCL. A minimal NCCL all-reduce fails in `transport/nvls.cc` with `Cuda failure 1 invalid argument` when NVLS is enabled, and passes when NVLS is disabled. The A14B launcher now defaults this on Runpod unless explicitly overridden.
- `nohup` launches for the 401-frame rank-128 GC-offload run exited before training and only wrote the BioLab profile line. Use a persistent terminal, tmux, or detached `setsid -f` launch, and verify with `pgrep` plus `nvidia-smi`. The `nvls0` retry launched at 2026-07-09 05:06 reached the training loop and started CSV logging.

## Verification Log

- 2026-07-08: Updated scripts/docs for the Runpod H200 server while preserving the Slurm profile. Verified 6 H200 GPUs are visible and idle at edit time; runpod default GPU is `5`.
- 2026-07-08: Confirmed FineBio path `/workspace/shilong/data/finebio` exists as a symlink and LSV path `/workspace/shilong/data/cong-lab__lsv/data/clips.parquet` exists.
- 2026-07-08: Built the runpod uv env at `.venv-biolab-wan` with Python 3.10, PyTorch `2.6.0+cu124`, DiffSynth editable install, `pyarrow 24.0.0`, `accelerate 1.14.0`, and Hugging Face tooling.
- 2026-07-08: Staged Wan2.2 TI2V 5B under `models/Wan-AI/Wan2.2-TI2V-5B` plus Wan tokenizer files under `models/Wan-AI/Wan2.1-T2V-1.3B`.
- 2026-07-08: Prepared runpod smoke dataset at `data/biolab_wan_lora_runpod_smoke_1gpu`: 2 LSV train clips, 49 frames each at 832x480.
- 2026-07-08: Ran a successful 1-GPU LoRA smoke on runpod GPU `5` with Wan2.2 TI2V 5B, first-frame conditioning, 49 frames, 480x832, LoRA rank 32, `q,k,v,o,ffn.0,ffn.2`, effective batch size 1, gradient accumulation 1, dataset repeat 1, and 2 train rows. Output: `models/train/biolab_wan22_ti2v_5b_lora_runpod_smoke_1gpu/step-2.safetensors`; peak sampled memory was `29212 MiB`.
- 2026-07-08: LoRA smoke checkpoint summary: 600 tensors, 80609280 trainable params, approx bf16 size `153.8 MiB`.
- 2026-07-08: Staged complete Wan2.2 I2V A14B under repo-local `models/Wan-AI/Wan2.2-I2V-A14B`; `du -sh` reports `118G`.
- 2026-07-08: Ran successful A14B I2V rank-64 high-noise and low-noise 1-GPU LoRA smokes on runpod GPU `5`. High output: `models/train/biolab_wan22_i2v_a14b_high_noise_lora_runpod_smoke_1gpu_r64/step-2.safetensors`, peak `63644 MiB`. Low output: `models/train/biolab_wan22_i2v_a14b_low_noise_lora_runpod_smoke_1gpu_r64/step-2.safetensors`, peak `64008 MiB`. Each checkpoint has 800 tensors, 306708480 trainable params, approx bf16 size `585.0 MiB`.
- 2026-07-08: Updated the A14B launcher to pass the local offline tokenizer path. On runpod this defaults to `models/Wan-AI/Wan2.2-I2V-A14B/google/umt5-xxl`, with a Wan2.1 tokenizer fallback for other servers.
- 2026-07-08: Added `sweep_wan22_i2v_a14b_frames_1gpu.sh` for A14B frame/rank probes with a shared-GPU guard. Completed high-noise full-step one-GPU smokes on GPU `5` for 81, 121, 161, and 241 frames at LoRA ranks 64 and 128. Combined summary: `models/train/biolab_wan22_i2v_a14b_frame_sweep_summary_20260708.tsv`. Peak sampled memory: 81f/r64 `75270 MiB`, 81f/r128 `74288 MiB`, 121f/r64 `90064 MiB`, 121f/r128 `88302 MiB`, 161f/r64 `103738 MiB`, 161f/r128 `101444 MiB`, 241f/r64 `134826 MiB`, 241f/r128 `133368 MiB`. The 241-frame cap covers about 89.9% of currently usable protocol-step clips but is tight on one H200; do not push to 321 frames without offload, lower resolution, or more memory margin.
- 2026-07-09: Analyzed protocol-step clip durations and wrote missing/nonpositive diagnostics to `data/biolab_wan_lora_step_length_analysis/missing_or_nonpositive_protocol_steps.csv`. Usable raw protocol-step duration before fixed frame caps was about 13.55 h FineBio plus 2.48 h LSV for the current cleaned pool.
- 2026-07-09: Implemented FPV-first prompt templates in `prepare_biolab_wan_dataset.py`, including explicit first-frame conditioning, gloved hands, camera motion, object interaction, and expected visual outcome. DJI `tpv` and multiview `HD`/`Head` LSV rows are normalized to FPV prompts.
- 2026-07-09: Added validation loss support and CSV metric logging plumbing across `diffsynth/diffusion/parsers.py`, `diffsynth/diffusion/runner.py`, `diffsynth/diffusion/logger.py`, and `examples/wanvideo/model_training/train.py`. The A14B launcher now wires validation metadata, `ENABLE_CSV_LOG`, `USE_GRADIENT_CHECKPOINTING`, and `USE_GRADIENT_CHECKPOINTING_OFFLOAD`.
- 2026-07-09: Added `--extract-workers` multiprocessing to `prepare_biolab_wan_dataset.py`. Smoke-tested with 2 workers on 4 clips, then regenerated the active dataset with 8 workers.
- 2026-07-09: Removed stale/partial generated data and prepared `data/biolab_wan_lora_bucket_8fps_17f401_832x480` with 8 fps, 832x480 padded output, `17 <= num_frames <= 401`, and too-long discard above 802 raw frames. Final stats: 4074 clips, 3676 train, 398 test, 3470 FineBio, 604 LSV, 4006 rounded down, 68 capped to 401, skipped 89 too short, 19 nonpositive duration, 10 too long.
- 2026-07-09: Verified the active 401-frame dataset includes LSV DJI, XM/glass, and multiview HD/head clips; all metadata frame counts are 17..401 and satisfy `4n+1`.
- 2026-07-09: Attempted to launch high-noise A14B rank-128, 6-GPU, 401-frame training with GC offload and CSV/validation logging. `nohup` launches exited before training and only logged the profile line; a foreground traced diagnostic reached A14B model loading. The first detached `setsid` run failed at DDP setup because NCCL NVLS produced `Cuda failure 1 invalid argument`.
- 2026-07-09: Confirmed a minimal 6-GPU NCCL all-reduce fails with default NVLS and passes with `NCCL_NVLS_ENABLE=0`, including with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Relaunched the full high-noise A14B rank-128 6-GPU 401-frame run with `NCCL_NVLS_ENABLE=0`; output path is `models/train/biolab_wan22_i2v_a14b_rank128_6gpu_1epoch_401f_high_gc_offload_nvls0`, log is `logs/biolab_lora/wan22_i2v_a14b_rank128_6gpu_1epoch_401f_high_gc_offload_nvls0_20260709_0506.log`. It reached the training loop and wrote first CSV metrics.
- 2026-07-10: Added `generate_test_comparison.py` and `generate_test_comparison.sh` for no-GPU test-split manifest preparation and later base-vs-LoRA Wan2.2 I2V visual generation. Verified `--help`, `--dry-run --sample-count 2`, and a post-edit dry run through `bash examples/wanvideo/biolab_lora/generate_test_comparison.sh` using uv with `.venv-biolab-wan`; no Wan pipeline was imported and no GPU generation was started.

## LTX-2.3 BioLab Training

- BioLab LTX-2.3 scripts live under `examples/ltx2/biolab_lora/`. The preferred FineBio dataset is prepared directly from original videos by `prepare_finebio_ltx23_dataset.py`; the older Wan-prepared media remains a legacy/debug option.
- The current processed BioLab MP4s contain no audio stream. The BioLab LTX workflow is strictly video-only and does not require `torchaudio`.
- LTX-2.3 requires spatial dimensions divisible by 32 and frame counts satisfying `8n+1`. The default launcher uses 480x832, 121 frames, and the prepared dataset's 8 fps timeline.
- Training is split into a cache phase (Gemma plus the video VAE encoder) and a DiT-only LoRA phase. Train and validation splits use separate cache roots. Do not reuse a cache across different frame size, frame rate, or conditioning inputs.
- Default LoRA target modules follow the stock LTX example: `to_k,to_q,to_v,to_out.0`, rank 32, alpha equal to rank, and dropout 0.
- Model staging uses the public ModelScope mirrors because the split DiffSynth repackage is not published on Hugging Face.
- Verified original FineBio geometry on 2026-07-15: all 226 base first-person videos selected by the preparer are 1920x1440 with square pixels and 4:3 display aspect ratio. The 1110 excluded `_T#` third-person videos are 1920x1080 (16:9).
- Preferred LTX preparation defaults: FineBio only, original `videos/` sources, 1024x768, 8 fps, CRF 15, and native `8n+1` frame buckets from 17 through 401. Long steps are capped rather than discarded. Default output: `data/biolab_ltx23_finebio_bucket_8fps_17f401_1024x768`.
- Full-dataset planning found 3530 annotated specs and 3471 usable clips: 3425 rounded-down clips, 46 clips capped to 401, 49 distinct buckets, 57 clips rejected below the 17-frame minimum, and 2 rejected below the one-second duration minimum. No tensor cache is read or produced by data preparation.
- A real two-clip extraction from `/workspace/shilong/data/finebio/videos/P01_01_01.mp4` passed: both MP4s were 1024x768, SAR 1:1, DAR 4:3, 8 fps, with exact decoded counts 153 and 137; metadata and stats recorded frame divisor 8 and original, non-`videos_w640` source paths.

Setup and stage models:

```bash
bash examples/ltx2/biolab_lora/setup_env.sh
bash examples/ltx2/biolab_lora/download_ltx23_models.sh
```

Preview cache and training commands without loading models:

```bash
DRY_RUN=1 LTX_TRAIN_STAGE=all \
  DATASET_ROOT=data/biolab_ltx23_finebio_bucket_8fps_17f401_1024x768 \
  NUM_FRAMES=401 HEIGHT=768 WIDTH=1024 FRAME_RATE=8 BATCH_SIZE=1 \
  bash examples/ltx2/biolab_lora/train_ltx23_i2v_lora.sh
```

Run the one-GPU smoke after preparing `data/biolab_ltx23_smoke`:

```bash
CUDA_VISIBLE_DEVICES=5 bash examples/ltx2/biolab_lora/smoke_train_ltx23_i2v_1gpu_with_mem.sh
```

Verification status as of 2026-07-15: shell syntax, Python compilation, dry-run construction, video-only guardrails, safetensors header checks, and `git diff --check` pass. The workflow imports and trains without `torchaudio`.

- Downloaded the public ModelScope LTX-2.3 repackage and Gemma snapshot under repo-local `models/`; verified all Gemma shard headers/index and all required LTX headers.
- Successful 1-GPU smoke on GPU 5 with 9 frames at 256x256, rank 8, one train row, one validation row, and one optimizer step; peak sampled memory was `38008 MiB`.
- Successful 6-GPU DDP smoke on GPUs 0-5 using the same cache and settings. All six ranks completed one step. Smoke checkpoints and caches were removed after production verification.

### 1024x768 Batch-Capacity Retest (2026-07-15)

- Test configuration: two original FineBio clips encoded at 1024x768, 401 frames, 8 fps; LTX-2.3 video-only I2V, LoRA rank 128, targets `to_k,to_q,to_v,to_out.0`, batch size 2 per GPU, and gradient checkpointing plus CPU offload.
- Untiled VAE caching OOMed at cache batch 1: a convolution attempted a 126.88 GiB allocation with 84.86 GiB already resident. `examples/ltx2/model_training/train.py` and the launcher now expose spatial VAE tiling. A retry with 256-pixel tiles and 64-pixel overlap cached both 401-frame clips successfully. Use `CACHE_VAE_TILED=1 CACHE_VAE_TILE_SIZE=256 CACHE_VAE_TILE_OVERLAP=64` for full-resolution cache construction.
- One-GPU result on GPU 5: six consecutive optimizer steps passed, peak sampled memory 107664 MiB, approximately 51.4 seconds per step.
- Six-GPU DDP result: three consecutive optimizer steps passed on GPUs 0-5, approximately 51.9 seconds per step. Peak sampled memory was 110480, 110528, 110528, 110528, 110528, and 110288 MiB on GPUs 0-5 respectively, leaving about 32 GiB physical memory per H200.
- Conclusion: batch size 2 per GPU fits the quality-first 1024x768, 401-frame, rank-128 configuration and remains recommended. Temporary capacity checkpoints, cache, and logs were removed after the completed production run.
- The launcher now defaults `FIND_UNUSED_PARAMETERS=1` for video-only DDP, while retaining an opt-out. The one-GPU memory wrapper now forwards `BATCH_SIZE` correctly.

### Previous 480x832 FineBio LTX-2.3 Run (2026-07-15)

- Production dataset view: `data/biolab_ltx23_finebio_401f`. It contains exactly 3104 FineBio training rows from the prepared 8 fps dataset, with no LSV rows; `videos/` and `input_images/` symlink to the existing prepared media.
- Training configuration: LTX-2.3 video-only I2V LoRA, 480x832, 401 frames, rank 128, targets `to_k,to_q,to_v,to_out.0`, dropout 0, batch size 2 per GPU, 6-GPU DDP, global batch up to 12, gradient accumulation 1, and one epoch. Shape bucketing produces 1563 batches across 49 length buckets, or 261 six-GPU steps.
- The old 480x832 cache, failed output directories, logs, and PID files were removed after the successful 1024x768 production run.
- Video-only LTX LoRA leaves audio-path adapter parameters unused. Multi-step DDP therefore requires `--find_unused_parameters`; the BioLab LTX launcher now enables it by default through `FIND_UNUSED_PARAMETERS=1`.
- Capacity/throughput result used for this launch: batch 2 per GPU was the fastest tested 401-frame rank-128 setting. It used about 76 GiB on one H200 and about 81 GiB per H200 under six-GPU DDP. A three-step six-GPU validation completed at about 18.5 seconds per step.
- The first production attempt completed all 3104 cache files, then failed before step 1 because random batch-size-2 collation mixed variable cached sequence lengths (for example 1950 and 3120 tokens). The cache remains valid.
- `diffsynth/diffusion/runner.py` now uses `CachedShapeBatchSampler` for cached batches larger than 1. It groups torch-save archives by serialized tensor-storage sizes, shuffles within and across compatible buckets, and prevents variable-length concatenation without padding or recaching.
- Bucket validation passed on all 3104 production cache files: 49 shape buckets, 1563 batches, and 22 singleton tail batches. Synthetic mixed-length collation, Python compilation, and `git diff --check` also passed.
- The restart completed optimizer steps 1-3 with losses `0.312110`, `0.335631`, and `0.173313`, confirming variable-length bucket collation and multi-step DDP unused-parameter handling at 480x832 before its artifacts were removed.

### Completed 1024x768 FineBio Production Run (2026-07-15)

- Launcher: `examples/ltx2/biolab_lora/run_ltx23_finebio_1024x768_r128_b2_6gpu_1epoch.sh`. It completed original-video preparation, fresh tiled train/validation caching, all 263 six-GPU training steps, and epoch-end validation. No process remains.
- Dataset: `data/biolab_ltx23_finebio_bucket_8fps_17f401_1024x768`, with 3471 clips split into 3127 train and 344 test rows. The retained resumable cache is `models/train/cache/biolab_ltx23_finebio_401f_768x1024_8fps` (120G; 3127 train plus 344 validation archives).
- Final model: `models/train/biolab_ltx23_finebio_401f_1024x768_r128_b2_6gpu_1epoch/step-263.safetensors` (1711594408 bytes). Training metrics are in the adjacent `csv_log/metrics.csv`; final train loss was `0.317733` and validation loss was `0.504320`.
- Preserved combined log: `logs/biolab_lora/ltx23_finebio_401f_1024x768_r128_b2_6gpu_1epoch_20260715_0725.log`.
- Training settings: LTX-2.3 video-only I2V, 1024x768, 401-frame cap, 8 fps, LoRA rank/alpha 128, targets `to_k,to_q,to_v,to_out.0`, dropout 0, batch size 2 per GPU, global batch up to 12, gradient accumulation 1, dataset repeat 1, one epoch, learning rate 1e-4, gradient checkpointing plus CPU offload, CSV logging, eight validation batches, `FIND_UNUSED_PARAMETERS=1`, and `NCCL_NVLS_ENABLE=0`.
- Cache settings: no reuse of the previous 480x832 cache; spatial VAE tiling used 256-pixel tiles and 64-pixel overlap for both train and test cache construction.
- Cleanup after completion preserved only this LTX production output/cache/log and the completed Wan high-/low-noise production outputs/logs. LTX smoke, benchmark, capacity, failed 480x832 artifacts, the failed Wan output, old/test caches, stale PID/status files, and diagnostic/generation logs were removed.

## LTX-2.3 Quality Audit And Git Attribution (2026-07-16)

The blurry LTX base output, random subtitle-like text, and only modest LoRA improvement were audited against the official `Lightricks/LTX-2` implementation and across three local Git states: parent `3f5fa52`, last commit `35734f8` (`Yifu lora WIP`), and the current worktree. The audit itself was read-only; this section records its conclusions.

### Git Boundary

- Commit `35734f8` changed no LTX pipeline, LTX loss, LTX training entry point, or `examples/ltx2/` file. Its only shared LTX-relevant code change added LoRA alpha/dropout plumbing; the production values `alpha=rank` and `dropout=0` preserve the previous effective defaults and are not a quality regression.
- All BioLab LTX integration and comparison files under `examples/ltx2/biolab_lora/` are current-worktree additions. The worktree change in `diffsynth/pipelines/ltx2_audio_video.py` only fixes timestep tensor shapes for batch size greater than one; it is not implicated in blur or subtitles.
- LTX training and inference support predates the last commit: the audio/video SFT loss originated in `586ac9d`, LTX-2.3 inference in `73b13f4`, I2V training in `b272253`, the two-stage refactor in `d922807`, and stage-two LoRA loading in `8c9ddc9`.

### Inherent Before The Last Commit

- `FlowMatchSFTAudioVideoLoss` computes video MSE over every token. I2V replaces the conditioned first-frame tokens and sets their denoising timestep to zero, but this audio/video loss does not exclude those conditioned tokens. This defect existed before `35734f8`; neither the last commit nor the worktree changes `diffsynth/diffusion/loss.py`.
- The loss samples one shared discrete timestep with `torch.randint(..., (1,))` and applies DiffSynth scheduler weighting. This predates the last commit and differs from the official LTX training recipe's sample-wise shifted/logit-normal timestep sampling.
- DiffSynth's LTX inference pipeline has ordinary classifier-free guidance but lacks the official implementation's STG, variance rescaling, and multimodal guidance behavior. This is an inherited framework limitation.
- The pipeline creates and denoises an audio branch even when the caller only retains video. The custom `video_only` comparison function skips audio decoding, not joint audio denoising. This is inherited behavior and was not proven to be the direct cause of blur or subtitles.
- The trainer has long used `data.get("frame_rate", 24)` for model coordinates, independently of the command-line frame rate used by the video loader. This unsafe silent fallback was introduced before the last commit.

### Introduced Or Activated By The Last Commit And Worktree

- The actual training mismatch was created by the current integration: FineBio metadata records `processed_fps=8` but no `frame_rate` field. The loader samples at 8 fps while cached LTX positional coordinates silently use the inherited 24 fps fallback. Inference then supplies 8 fps, producing a threefold train/inference temporal-coordinate mismatch.
- The untracked exact-comparison script selects the low-memory E5M2 FP8 storage path for Gemma, the DiT, text post-modules, and both video VAEs despite running on H200 GPUs. Older low-VRAM DiffSynth examples demonstrate this option, but choosing it for the quality comparison is a current-worktree decision; normal pre-last-commit examples use BF16.
- The comparison performs direct one-stage generation at 1024x768 with `use_two_stage_pipeline=False`. Its downloader did not stage the spatial upscaler or stage-two distilled LoRA. This is not forced by the older repo: its existing LTX-2.3 two-stage example already loads both assets and performs the supported two-stage path.
- The comparison saves LTX videos with `quality=5` although the shared helper defaults to 9. The observed 1024x768, 8 fps sample was encoded correctly, so this may slightly worsen presentation but is not considered the primary blur source.
- Commit `35734f8` first introduced structured BioLab prompts containing labels such as `Protocol:` and the positive-prompt phrase `No subtitles, no text overlays`. The current worktree expanded these into roughly 228-251-word prompts with `Action:`, `Materials:`, `Visible items:`, and `no artificial subtitles, captions, text overlays`, then reused them unchanged for LTX. Mentioning subtitle/text concepts inside the positive prompt can prime text generation despite the negation. The exact prompt and its use for LTX are worktree behavior; the original prompt pattern began in the last commit.
- Rank 128, the broad `to_k,to_q,to_v,to_out.0` targets, 401-frame cap, 8 fps data, batch size 2 per GPU, and one epoch/263 optimizer steps are current experiment choices. They may leave a 22B model under-adapted, but they cannot explain blur already visible in the base model.
- Shape-bucketed batch-size-2 loading pads odd bucket tails, so an epoch includes a small number of repeated samples. This is current-worktree batching behavior, not an inherited LTX quality defect.

### Audit Conclusion

- The blurry base output is primarily attributable to the current comparison setup: direct high-resolution one-stage inference, missing two-stage assets, blanket FP8 storage, and lower output encoding quality, compounded by older DiffSynth guidance limitations. Because the base result does not load the trained LoRA, its blur cannot originate in LoRA training.
- Subtitle-like generations are most plausibly associated with the BioLab positive-prompt design introduced in `35734f8` and expanded/applied to LTX in the worktree, not with the older core LTX implementation.
- The production LoRA has a current-worktree 8-fps-versus-24-fps positional mismatch and only 263 updates. It is additionally affected by inherited conditioned-token-loss and timestep-sampling defects.
- Reverting only the current worktree would remove most of the faulty comparison configuration and the concrete FPS integration error, but it would not correct the older DiffSynth loss, timestep, guidance, or always-active audio-branch limitations.
