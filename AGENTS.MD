# BioLab Wan2.2 LoRA Progress

Date: 2026-07-07

## Current Decisions

- Target first-frame-conditioned Wan2.2 LoRA training.
- First-frame conditioning is mandatory for all BioLab training runs.
- Use `examples/wanvideo/model_training/train.py` with `--extra_inputs input_image`; DiffSynth's Wan trainer conditions on `data["video"][0]`.
- Default model path is Wan2.2 TI2V 5B (`Wan-AI/Wan2.2-TI2V-5B`) because it supports first-frame conditioning with a single LoRA training command.
- Stage all model files into repo-local `models/` with `hf download --local-dir` or `huggingface-cli download --local-dir`; compute nodes are offline.
- Current requested test node: `della-i21g2`.
- Initial full-run target: 4 GPUs with simple Accelerate DDP, one clip per GPU, gradient accumulation 1.
- Initial LoRA target: rank 64 on `q,k,v,o,ffn.0,ffn.2`, alpha defaulting to rank, dropout 0.0. Rank 32 full targets is the conservative fallback.
- FineBio: use only first-person videos, identified as `finebio/videos/<video_id>.mp4` without `_T#`.
- LSV: use only `aligned=true` rows from `LSV/data/clips.parquet`, preferring `video_640_path`.

## Repo/Data Understanding

- DiffSynth Wan training entry point: `examples/wanvideo/model_training/train.py`.
- Universal dataset format: metadata with `video,prompt`; extra metadata columns are carried but not loaded unless listed in `--data_file_keys`.
- Wan first-frame conditioning: the training module's `parse_extra_inputs("input_image")` sets `inputs_shared["input_image"] = data["video"][0]`.
- `examples/wanvideo/biolab_lora/train_wan22_ti2v_5b_lora.sh` now enforces this: `EXTRA_INPUTS` must include `input_image`, and the script appends `--extra_inputs "${EXTRA_INPUTS}"` after user-provided args so it cannot be accidentally overridden.
- The Wan training dataloader currently trains one metadata row per process; use GPU count and `--gradient_accumulation_steps` for global batch size.
- BioLab launcher disables `WanVideoPipeline` common-file redirection with `--no_redirect_common_files` so offline runs use the exact staged Wan2.2 files.
- LoRA alpha and dropout are exposed in the shared parser/patcher. Defaults preserve old behavior: `lora_alpha=None` becomes alpha = rank; `lora_dropout=0.0`.
- Prep now writes `metadata.csv`, `metadata_train.csv`, and `metadata_test.csv`; train/test split is deterministic and grouped by `source_dataset,source_video_id` by default.
- FineBio rich protocols live in `finebio/standardized/protocols_rich/*.json` and include step text plus `t_start`/`t_end`.
- FineBio action annotations live in `finebio/action_annotations/finebio_action_annotations/*.txt`; their high-level task rows align with rich protocol timings.
- LSV slim manifests live in `LSV_slim/LSV/data/*.parquet`; `clips.parquet` contains `aligned`, `video_640_path`, and embedded `protocol_json` with timed demonstrated steps.

## Added Files

- `examples/wanvideo/biolab_lora/prepare_biolab_wan_dataset.py`
- `examples/wanvideo/biolab_lora/setup_env.sh`
- `examples/wanvideo/biolab_lora/download_wan22_ti2v_5b_models.sh`
- `examples/wanvideo/biolab_lora/train_wan22_ti2v_5b_lora.sh`
- `examples/wanvideo/biolab_lora/accelerate_config_single_gpu.yaml`
- `examples/wanvideo/biolab_lora/accelerate_config_4gpu.yaml`
- `examples/wanvideo/biolab_lora/smoke_train_1gpu_with_mem.sh`
- `examples/wanvideo/biolab_lora/sweep_lora_smoke_1gpu.sh`
- `examples/wanvideo/biolab_lora/summarize_lora_checkpoint.py`
- `examples/wanvideo/biolab_lora/README.md`

## Completed This Session

- Created repo-local conda environment at `.conda/envs/diffsynth-biolab-wan`.
- Environment uses Python 3.10, PyTorch `2.6.0+cu124`, CUDA runtime `12.4`, DiffSynth editable install, `pyarrow 24.0.0`, `pandas 2.3.3`, and `accelerate 1.14.0`.
- Hardened scripts with `PYTHONNOUSERSITE=1` so the offline compute node does not depend on user-site packages.
- Verified local import on login node; CUDA is unavailable there as expected.
- Verified `della-i22g1` via SSH: one NVIDIA H200, 143771 MiB total, 0 MiB used at check time.
- Verified repo-local env on `della-i22g1`: `torch.cuda.is_available() == True`, `device_count == 1`.
- Added deterministic test split support to the prep script with `split` metadata column plus `metadata_train.csv` and `metadata_test.csv`.
- Updated the training launcher to use `metadata_train.csv` by default when it exists.
- Created split smoke dataset at `data/biolab_wan_lora_split_smoke`: 10 LSV clips total, 6 train rows from `DJI_01`, 4 test rows from `DJI_02`, grouped by source video.
- Verified `della-i21g2` via SSH: one NVIDIA H200, 143771 MiB total, 0 MiB used at check time.
- Verified repo-local env on `della-i21g2`: `torch.cuda.is_available() == True`, `device_count == 1`.
- Verified `della-i21g2` can load `data/biolab_wan_lora_split_smoke/metadata_train.csv` through `UnifiedDataset`: 49 frames resized to 832x480.
- Patched the model download script to prefer the current `hf download` CLI and fall back to `huggingface-cli download`.
- Downloaded/staged Wan2.2 TI2V 5B files under `models/Wan-AI/Wan2.2-TI2V-5B`: three DiT safetensor shards, `models_t5_umt5-xxl-enc-bf16.pth`, and `Wan2.2_VAE.pth`.
- Downloaded/staged Wan tokenizer files under `models/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl`.
- Patched `examples/wanvideo/model_training/train.py` so video-only training does not instantiate `LoadAudio` or require `librosa`.
- Added `--no_redirect_common_files` support to the Wan trainer and enabled it in the BioLab launcher.
- Ran a successful 1-GPU LoRA smoke on `della-i21g2` with Wan2.2 TI2V 5B, first-frame conditioning, 49 frames, 480x832, LoRA rank 32, gradient accumulation 1, dataset repeat 1, and 6 train rows. Output: `models/train/biolab_wan22_ti2v_5b_lora_smoke_1gpu_r32_480x832_resume1/step-6.safetensors`.
- Ran a monitored 1-GPU LoRA smoke with the same settings. Output: `models/train/biolab_wan22_ti2v_5b_lora_smoke_1gpu_r32_480x832_mem_resume1/step-6.safetensors`; measured peak GPU memory was `29215 MiB` on an H200.
- Added `examples/wanvideo/biolab_lora/accelerate_config_4gpu.yaml` for the first 4-GPU DDP run.
- Updated the BioLab training launcher to expose `GRADIENT_ACCUMULATION_STEPS`, `DATASET_NUM_WORKERS`, `SAVE_STEPS`, `LORA_ALPHA`, and `LORA_DROPOUT` environment overrides.
- Hardened the BioLab launcher so first-frame conditioning is mandatory; `EXTRA_INPUTS` defaults to `input_image` and the script exits if it does not include `input_image`.
- Added `--lora_alpha` and `--lora_dropout` to the shared training parser and LoRA patcher.
- Added `sweep_lora_smoke_1gpu.sh` and `summarize_lora_checkpoint.py`.
- Estimated the full prepared dataset size without extraction: `13678` total windows/clips, `9700` FineBio and `3978` LSV, across `470` source-video groups.
- Ran a 1-GPU LoRA rank/target sweep on `della-i21g2`; summary at `models/train/biolab_wan22_ti2v_5b_lora_sweep_1gpu_resume2/summary.tsv`.
- Sweep results at 49 frames, 480x832, gradient accumulation 1:
  - rank 16, `q,k,v,o,ffn.0,ffn.2`: `40304640` trainable params, `80678136` byte checkpoint, `28797 MiB` peak H200 memory.
  - rank 32, `q,k,v,o,ffn.0,ffn.2`: `80609280` trainable params, `161287952` byte checkpoint, `29215 MiB` peak H200 memory.
  - rank 64, `q,k,v,o,ffn.0,ffn.2`: `161218560` trainable params, `322506920` byte checkpoint, `29513 MiB` peak H200 memory.
  - rank 32, `q,k,v,o`: `47185920` trainable params, `94427528` byte checkpoint, `28897 MiB` peak H200 memory.
- FineBio smoke prep succeeded: 3 first-person clips, each 49 frames at 8 fps, with first-frame JPEG audit images.
- LSV smoke prep succeeded: 2 aligned clips from `clips.parquet`, each 49 frames at 8 fps, with first-frame JPEG audit images.
- Verified DiffSynth `UnifiedDataset` can load prepared FineBio smoke metadata into 49 frames resized to 832x480.
- Removed transient smoke datasets and source-tree `__pycache__` directories during cleanup.

## Not Done Yet

- Full FineBio/LSV prepared training dataset was not generated.
- No 4-GPU full LoRA training command was launched.
- No validation/inference pass was run.

## TODO

- Model files are currently staged. Re-run `bash examples/wanvideo/biolab_lora/download_wan22_ti2v_5b_models.sh` only if `models/Wan-AI` is deleted or incomplete.
- Continue watching disk pressure: after model staging and sweeps, `df -h /scratch/gpfs/MENGDIW/yl5928/LabOS/DiffSynth-Studio` showed about `908G` free on a 90T GPFS volume reporting 100% used. Current repo-local model/train artifacts are about `33G`.
- Generate the full prepared dataset with `PYTHONNOUSERSITE=1 ./.conda/envs/diffsynth-biolab-wan/bin/python examples/wanvideo/biolab_lora/prepare_biolab_wan_dataset.py --clean-output --overwrite`; this will create all/train/test metadata.
- First full 4-GPU attempt should use per-GPU clip batch 1, global batch 4, rank 64 full LoRA targets:
  `CUDA_VISIBLE_DEVICES=0,1,2,3 ACCELERATE_CONFIG=examples/wanvideo/biolab_lora/accelerate_config_4gpu.yaml LORA_RANK=64 LORA_TARGET_MODULES=q,k,v,o,ffn.0,ffn.2 GRADIENT_ACCUMULATION_STEPS=1 DATASET_NUM_WORKERS=0 SAVE_STEPS=500 bash examples/wanvideo/biolab_lora/train_wan22_ti2v_5b_lora.sh`.
- If global batch 4 is noisy but memory remains healthy, try `GRADIENT_ACCUMULATION_STEPS=2` for effective global batch 8. The 1-GPU measured peak at accumulation 1 was only `29215 MiB` on a 143771 MiB H200.
- If validation clips overfit, try rank 32 full targets before trying attention-only. If rank 64 is unstable, try `LORA_ALPHA=32`; if overfitting persists, try `LORA_DROPOUT=0.05`.
- Keep `DIFFSYNTH_SKIP_DOWNLOAD=True`, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1` for compute-node training.
- Decide whether TI2V 5B is the final first-frame model choice or whether to add a Wan2.2 I2V A14B high/low-noise launcher.
- Next code/data step is full data preparation, then the 4-GPU full run. Re-run a small dataset-prep smoke test only if `prepare_biolab_wan_dataset.py` changes.
