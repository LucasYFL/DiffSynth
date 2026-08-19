# BioLab Wan2.2 LoRA

This folder prepares FineBio and LSV wet-lab clips for first-frame-conditioned Wan2.2 LoRA training with DiffSynth's stock Wan trainer.

The additive full-weight FineBio path lives in
[`../biolab_full/README.md`](../biolab_full/README.md). It uses separate
launchers and output roots and does not replace any LoRA workflow here.

## Server Profiles

The helper scripts auto-detect the current server through `biolab_profile.sh`.

- Runpod is selected when `/workspace/shilong/data` exists. It uses `uv`, `.venv-biolab-wan`, FineBio at `/workspace/shilong/data/finebio`, LSV at `/workspace/shilong/data/cong-lab__lsv`, and defaults to the last GPU if `CUDA_VISIBLE_DEVICES` is unset.
- Slurm is still supported with `BIOLAB_SERVER_PROFILE=slurm BIOLAB_ENV_MANAGER=conda`; it keeps the previous GPFS dataset roots and conda env prefix.

Override any default with `ENV_PREFIX`, `FINEBIO_ROOT`, `LSV_ROOT`, `DATASET_ROOT`, `DIFFSYNTH_MODEL_BASE_PATH`, or `CUDA_VISIBLE_DEVICES`.

## Prepare The Environment

Runpod default:

```bash
bash examples/wanvideo/biolab_lora/setup_env.sh
```

Slurm-compatible setup:

```bash
BIOLAB_SERVER_PROFILE=slurm BIOLAB_ENV_MANAGER=conda bash examples/wanvideo/biolab_lora/setup_env.sh
```

Download model files into the repo-local model cache:

```bash
bash examples/wanvideo/biolab_lora/download_wan22_ti2v_5b_models.sh
```

## Prepare Clips

Runpod smoke test:

```bash
.venv-biolab-wan/bin/python examples/wanvideo/biolab_lora/prepare_biolab_wan_dataset.py \
  --sources lsv \
  --max-lsv-rows 2 \
  --max-clips 2 \
  --output-root data/biolab_wan_lora_split_smoke \
  --overwrite
```

Full FineBio FPV plus aligned LSV FPV-like views:

```bash
.venv-biolab-wan/bin/python examples/wanvideo/biolab_lora/prepare_biolab_wan_dataset.py --overwrite
```

Visually review the original LSV annotations without computing metrics:

```bash
.venv-biolab-wan/bin/python examples/wanvideo/biolab_lora/visualize_lsv_annotations.py \
  --output-root data/lsv_annotation_review \
  --overwrite
```

The report links the original annotation JSONs to the corresponding LSV videos, preferring `videos640/<clip_id>.mp4`. Open `data/lsv_annotation_review/index.html` in a browser to inspect dense scene segments, action intervals, error intervals, and parsed source timestamp markers on separate click-to-seek timelines. Use `--clip-ids`, `--subsets`, and `--max-videos` for smaller review batches. If the browser does not display the source MP4s, regenerate with `--video-mode h264` to create browser-compatible proxy videos.

To review the LSV `data/clips.parquet` `protocol_json` steps used by dataset preparation and prompt construction, use the parquet viewer:

```bash
.venv-biolab-wan/bin/python examples/wanvideo/biolab_lora/visualize_lsv_parquet_annotations.py \
  --aligned-only \
  --output-root data/lsv_parquet_annotation_review \
  --overwrite
```

This report shows the demonstrated protocol-step intervals that become training clips/prompts, plus skipped or untimed protocol steps in the table. Use `--video-mode h264` here too if the browser cannot play the source MP4s.

The metadata contains an `input_image` column for auditing the extracted first frame. During training, DiffSynth conditions on `data["video"][0]` when `--extra_inputs input_image` is enabled. Prompts explicitly state that this provided first frame is the conditioning image and exact frame 0, so generation should preserve viewpoint, visible hands, workspace layout, tools, containers, lighting, scale, and object identities while continuing the same shot.

Prompt design uses three consistent templates: `rich_step` for step-level materials/equipment/visible objects, `protocol_card` for protocol-level materials/equipment, and `sparse` when only step text/context are available. All templates teach first-person viewpoint, gloved hand motion, camera motion, object interaction, and the visual outcome of the step. FineBio uses first-person base videos. LSV defaults to `--lsv-view-roles fpv`, where normalized FPV includes native `fpv` rows, DJI `tpv` rows, and multiview rows ending in `HD` / `Head`; use `--lsv-view-roles all` only for explicit mixed-view ablations. Scientific units are normalized for ASCII prompts, for example `uL`, `CO2`, and `37 degrees C`.

By default, each annotated protocol step remains one clip (`--window-duration 0`). For variable-length Wan training, use `--frame-count-mode bucket` with 4n+1 frame buckets; the current full local dataset uses 8 fps, 832x480 padded output, and `17 <= num_frames <= 241`. The prep script writes `metadata.csv`, `metadata_train.csv`, `metadata_test.csv`, and `stats.json`; the split is deterministic and grouped by `source_dataset,source_video_id` unless overridden.


Current bucketed full dataset on this runpod:

```bash
.venv-biolab-wan/bin/python examples/wanvideo/biolab_lora/prepare_biolab_wan_dataset.py \
  --sources finebio,lsv \
  --output-root data/biolab_wan_lora_bucket_8fps_17f241_832x480 \
  --frame-count-mode bucket \
  --min-bucket-frames 17 \
  --max-bucket-frames 241 \
  --output-fps 8 \
  --output-width 832 \
  --output-height 480 \
  --scale-mode pad \
  --window-duration 0 \
  --min-duration 0 \
  --test-fraction 0.1 \
  --split-seed biolab-wan-lora-v1
```

This produced 4078 clips: 3471 FineBio and 607 normalized-FPV LSV, with 3679 train and 399 test rows. Skipped clips: 91 too short, 19 nonpositive duration, and 6 too long above the 4x cap cutoff. For training on this variable-length dataset, set `NUM_FRAMES=241` so DiffSynth loads each clip up to the prepared cap.

## Train

First-frame conditioning is required. The launcher sets `EXTRA_INPUTS=input_image` by default, refuses values that omit `input_image`, and appends `--extra_inputs` after user-supplied args so this requirement is not accidentally overridden.

Runpod one-GPU smoke with memory sampling. On this 6-H200 server, unset `CUDA_VISIBLE_DEVICES` defaults to GPU `5`:

```bash
bash examples/wanvideo/biolab_lora/smoke_train_1gpu_with_mem.sh
```

Verified on 2026-07-08 with `DATASET_ROOT=data/biolab_wan_lora_runpod_smoke_1gpu`: the run completed 2 steps on GPU `5`, wrote `models/train/biolab_wan22_ti2v_5b_lora_runpod_smoke_1gpu/step-2.safetensors`, and peaked at `29212 MiB`.

Direct one-GPU train command:

```bash
export CUDA_VISIBLE_DEVICES=5
export DATASET_ROOT=data/biolab_wan_lora_split_smoke
export OUTPUT_PATH=models/train/biolab_wan22_ti2v_5b_lora_smoke_1gpu_runpod
export NUM_EPOCHS=1 DATASET_REPEAT=1 SAVE_STEPS=1000000
bash examples/wanvideo/biolab_lora/train_wan22_ti2v_5b_lora.sh
```

The trainer processes one clip per GPU process. Use GPU count and `GRADIENT_ACCUMULATION_STEPS` to control effective global batch size.

The launchers auto-use `${DATASET_ROOT}/metadata_test.csv` for validation when it exists. Validation runs at epoch end, and also every `VALIDATION_STEPS` when set; by default `VALIDATION_STEPS` follows `SAVE_STEPS`. `VALIDATION_NUM_BATCHES=8` keeps validation cheap; set it to `0` for the full validation split. CSV metric logging is enabled by default and writes `loss`, `train/loss`, and `val/loss` to `${OUTPUT_PATH}/csv_log/metrics.csv`. TensorBoard, SwanLab, and W&B are opt-in via `ENABLE_TENSORBOARD_LOG=1`, `ENABLE_SWANLAB_LOG=1`, or `ENABLE_WANDB_LOG=1`.

LoRA knobs:

- `LORA_RANK`: adapter rank. Default launcher value is 32; use 64 for the first full BioLab run.
- `LORA_TARGET_MODULES`: default is `q,k,v,o,ffn.0,ffn.2`.
- `LORA_ALPHA`: defaults to rank. Set explicitly to lower adapter scale, for example `LORA_RANK=64 LORA_ALPHA=32`.
- `LORA_DROPOUT`: defaults to `0.0`. Try `0.05` only if validation clips show overfitting.

Runpod multi-GPU training is the same script with a coordinated visible-GPU list:

```bash
export CUDA_VISIBLE_DEVICES=2,3,4,5
export ACCELERATE_CONFIG=examples/wanvideo/biolab_lora/accelerate_config_4gpu.yaml
export LORA_RANK=64 LORA_TARGET_MODULES=q,k,v,o,ffn.0,ffn.2
export GRADIENT_ACCUMULATION_STEPS=1 DATASET_NUM_WORKERS=0 SAVE_STEPS=500
bash examples/wanvideo/biolab_lora/train_wan22_ti2v_5b_lora.sh
```

Useful overrides:

```bash
export DATASET_ROOT=/path/to/prepared/data
export DATASET_REPEAT=20 NUM_EPOCHS=1
export OUTPUT_PATH=models/train/biolab_smoke SAVE_STEPS=100
bash examples/wanvideo/biolab_lora/train_wan22_ti2v_5b_lora.sh
```

## Wan2.2 I2V A14B

The preferred BioLab model is now `Wan-AI/Wan2.2-I2V-A14B`. It has two DiTs, so train two LoRAs: high-noise and low-noise. The full model payload is about `126 GB` decimal (`118G` by `du -sh`) plus temporary download overhead. The repo-local model path is `models/Wan-AI/Wan2.2-I2V-A14B`. The A14B launcher passes the local tokenizer explicitly; on this runpod it defaults to `models/Wan-AI/Wan2.2-I2V-A14B/google/umt5-xxl`.

```bash
bash examples/wanvideo/biolab_lora/download_wan22_i2v_a14b_models.sh
```

Rank-64 one-GPU smoke, high-noise stage:

```bash
export DATASET_ROOT=data/biolab_wan_lora_runpod_smoke_1gpu
export WAN_NOISE_STAGE=high
export OUTPUT_PATH=models/train/biolab_wan22_i2v_a14b_high_noise_lora_runpod_smoke_1gpu_r64
export LORA_RANK=64
bash examples/wanvideo/biolab_lora/smoke_train_wan22_i2v_a14b_1gpu_with_mem.sh
```

Rank-64 one-GPU smoke, low-noise stage:

```bash
export DATASET_ROOT=data/biolab_wan_lora_runpod_smoke_1gpu
export WAN_NOISE_STAGE=low
export OUTPUT_PATH=models/train/biolab_wan22_i2v_a14b_low_noise_lora_runpod_smoke_1gpu_r64
export LORA_RANK=64
bash examples/wanvideo/biolab_lora/smoke_train_wan22_i2v_a14b_1gpu_with_mem.sh
```

Verified on 2026-07-08: both stages completed 2 training steps on GPU `5`. The effective batch size was `1` clip per optimizer step: one GPU process, DataLoader default `batch_size=1`, and `GRADIENT_ACCUMULATION_STEPS=1`. High-noise peaked at `63644 MiB`; low-noise peaked at `64008 MiB`. Each rank-64 checkpoint is about `585 MiB` bf16 adapter weights with `306708480` trainable params.

Frame/rank sweep for longer full-step clips:

```bash
export CUDA_VISIBLE_DEVICES=5
export FRAME_SWEEP=81,121,161,241
export RANK_SWEEP=64,128
export WAN_NOISE_STAGE=high
export SMOKE_CLIPS=1
bash examples/wanvideo/biolab_lora/sweep_wan22_i2v_a14b_frames_1gpu.sh
```

The sweep uses `--window-duration 0`, so each prepared smoke clip remains one protocol step and is compressed to the requested frame cap. It has a shared-GPU guard; set `ALLOW_BUSY_GPU=1` only if you intentionally want to run on an occupied GPU.

Verified on 2026-07-08: high-noise one-GPU full-step smokes completed for 81, 121, 161, and 241 frames at LoRA ranks 64 and 128. Combined summary: `models/train/biolab_wan22_i2v_a14b_frame_sweep_summary_20260708.tsv`.

| Frames | Usable step coverage | Rank 64 peak | Rank 128 peak |
| ---: | ---: | ---: | ---: |
| 81 | 44.6% | 75270 MiB | 74288 MiB |
| 121 | 62.8% | 90064 MiB | 88302 MiB |
| 161 | 75.6% | 103738 MiB | 101444 MiB |
| 241 | 89.9% | 134826 MiB | 133368 MiB |

The 241-frame cap fits on an idle H200 but is tight. Avoid 321 frames on one GPU unless using offload, lower resolution, or another memory-saving change.

## FineBio Atomic-Phase Wan2.2 I2V LoRA

The production atomic-phase recipe consumes the verified dataset at
`/workspace/yifu/code/LTX-2/projects/i2v-finebio-atomic-phase-16fps-ltx23-20260723`
without copying or re-encoding its media. Its prompt contains, in order, the
visible hand-specific atomic action sequence, the current protocol step and
phase position, the protocol title/context, and exact-frame-zero I2V
constraints. The adapter maps the source `caption` to DiffSynth's required
`prompt` column byte-for-byte.

Prepare and verify the Wan metadata adapter:

```bash
.venv-biolab-wan/bin/python \
  examples/wanvideo/biolab_lora/prepare_finebio_atomic_phase_wan22_dataset.py \
  --action prepare
```

This writes `data/finebio_atomic_phase_wan22_16fps_512x384` with 5,847 training
and 681 held-out rows. Every clip stays at 512x384 and 16 FPS. `NUM_FRAMES=337`
is only a loader ceiling: DiffSynth keeps each shorter prepared clip at its
native 4n+1 length, so no atomic action is truncated.

The production recipe is Wan-specific:

| Setting | Value |
| --- | --- |
| Model | `Wan-AI/Wan2.2-I2V-A14B` |
| Experts | separate high-noise and low-noise LoRAs |
| Training boundary | high `0..0.358`; low `0.358..1` |
| Resolution / FPS | 512x384 / 16 FPS |
| Frames | exact prepared length, 81 through 337 |
| LoRA | rank 128, alpha 128, dropout 0 |
| Targets | `q,k,v,o,ffn.0,ffn.2` |
| Optimizer | AdamW, learning rate `1e-4`, weight decay `0.01`, constant LR |
| Precision | BF16 |
| Memory | gradient checkpointing with CPU activation offload |
| Duration | 1 epoch, dataset repeat 1 |
| Checkpoints / validation | every 250 / 500 optimizer steps |
| Final resume state | LoRA, AdamW, scheduler, epoch/step counters, scaler, and per-rank RNG |

The default launch uses six GPU processes, per-device batch 1, and no gradient
accumulation: `6 x 1 x 1 = 6`. Five GPUs use `5 x 1 x 1 = 5`, while the
three-GPU fallback uses accumulation 2: `3 x 1 x 2 = 6`. Other process counts
are rejected so the effective batch cannot silently drift.

### Pending rank-256 review recipe

The next proposed run is isolated from the completed rank-128 outputs and has
not been launched. Its settings are:

| Setting | Proposed value |
| --- | --- |
| GPUs / global batch | GPUs `1,2,3,4,5`; `5 x 1 x 1 = 5` |
| LoRA | rank 256, alpha 256, dropout 0.05 |
| Targets | `q,k,v,o,ffn.0,ffn.2` |
| Optimizer | AdamW, learning rate `1e-4`, weight decay `0.01`, constant LR |
| Duration | exactly 1 epoch, dataset repeat 1 |
| Checkpoints / validation | every 250 optimizer steps / 32 batches per rank |
| Precision / memory | BF16; gradient checkpointing with CPU activation offload |
| Final resume state | enabled for both experts |

The rank-to-alpha ratio remains 1, preserving the completed run's LoRA scaling.
Dropout 0.05 is the added regularizer for the doubled adapter capacity. The
learning rate remains `1e-4` because the low-noise expert improved throughout
its first epoch; reducing both update scale and duration would risk underfitting.
The one-epoch limit avoids the low-noise degradation observed during epoch 2.

Review the resolved configuration without launching Accelerate or loading a GPU:

```bash
DRY_RUN=1 bash \
  examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_i2v_a14b_lora_r256_review.sh
```

The wrapper deliberately pins the rank-256 settings and uses distinct
`r256_a256_drop005` model and log directories. Do not run it without
`DRY_RUN=1` until the recipe is approved.

Validate the complete plan without starting training:

```bash
DRY_RUN=1 bash \
  examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_i2v_a14b_lora.sh
```

Run both experts sequentially in the foreground:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 bash \
  examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_i2v_a14b_lora.sh
```

For a logout-safe run, detach the same orchestrator and record its PID:

```bash
RUN_ROOT=outputs/finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs6
mkdir -p "${RUN_ROOT}"
nohup setsid env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  bash examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_i2v_a14b_lora.sh \
  </dev/null >"${RUN_ROOT}/orchestrator.log" 2>&1 &
printf '%s\n' "$!" >"${RUN_ROOT}/orchestrator.pid"
```

Set `CUDA_VISIBLE_DEVICES` to three GPUs to select the accumulation-2 fallback.
The launcher refuses non-empty model output directories unless
`ALLOW_EXISTING_OUTPUT=1` is explicitly supplied.

Each expert writes `training_state-epoch-1` after validation. To extend one
expert to a second total epoch, keep the same GPU topology and pass its state
directory explicitly; `NUM_EPOCHS` is the new total, not an additional count:

```bash
CUDA_VISIBLE_DEVICES=1,2,5 RUN_STAGES=high NUM_EPOCHS=2 \
ALLOW_EXISTING_OUTPUT=1 \
HIGH_RESUME_TRAINING_STATE=models/train/finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs6/high_noise/training_state-epoch-1 \
bash examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_i2v_a14b_lora.sh
```

## Test-Split Visualization

The original and finetuned launchers select the first 10 FineBio rows and first 10 LSV rows from the active 398-row test split. They reuse each row's prompt and first-frame conditioning image, use matching seeds and generation settings, and place the original clip (`target.mp4`), original-model output (`base.mp4`), and finetuned output (`lora.mp4`) in one per-sample review folder.

Run a no-GPU check first:

```bash
bash examples/wanvideo/biolab_lora/generate_test_base.sh --dry-run
bash examples/wanvideo/biolab_lora/generate_test_finetuned.sh --dry-run
```

Then generate both variants. Either command may run first, and existing outputs are skipped:

```bash
bash examples/wanvideo/biolab_lora/generate_test_base.sh
bash examples/wanvideo/biolab_lora/generate_test_finetuned.sh
```

The finetuned launcher defaults to the completed rank-128 high- and low-noise `step-613.safetensors` checkpoints. Set `HIGH_LORA` and `LOW_LORA` to override them. Pass the same selection flags to both commands when changing the defaults, for example `--row-indices 0,17,42,99`; to return to global random sampling, pass `--samples-per-source 0 --sample-count 4 --sample-seed my-review`. By default, every generated video uses its ground-truth metadata row's full `num_frames`; pass a positive `--max-num-frames` only for an intentionally capped preview. Open `outputs/biolab_wan22_i2v_a14b_test_compare/index.html` for the input/original/base/LoRA comparison.
