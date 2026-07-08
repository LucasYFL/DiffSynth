# BioLab Wan2.2 LoRA

This folder prepares FineBio and LSV wet-lab clips for first-frame-conditioned
Wan2.2 LoRA training with DiffSynth's stock Wan trainer.

## Prepare the Environment

Run on a node with internet access:

```bash
bash examples/wanvideo/biolab_lora/setup_env.sh
```

Download model files into the repo-local model cache. This uses `hf download`
or `huggingface-cli download` with `--local-dir` so the offline compute node can
train without connecting to Hugging Face:

```bash
source /home/yl5928/miniforge3/etc/profile.d/conda.sh
conda activate ./.conda/envs/diffsynth-biolab-wan
bash examples/wanvideo/biolab_lora/download_wan22_ti2v_5b_models.sh
```

## Prepare Clips

Smoke test:

```bash
python examples/wanvideo/biolab_lora/prepare_biolab_wan_dataset.py \
  --sources finebio \
  --max-finebio-videos 2 \
  --test-fraction 0.5 \
  --overwrite
```

Full FineBio FPV plus aligned LSV:

```bash
python examples/wanvideo/biolab_lora/prepare_biolab_wan_dataset.py --overwrite
```

The metadata contains an `input_image` column for auditing the extracted first
frame. During training, DiffSynth conditions on `data["video"][0]` when
`--extra_inputs input_image` is enabled.

By default, long annotated steps are split into 6.125 second windows at 8 fps,
which yields 49-frame clips for Wan's `4n+1` frame convention.

The prep script writes `metadata.csv` for all clips plus `metadata_train.csv`
and `metadata_test.csv`. The default split is deterministic, grouped by
`source_dataset,source_video_id`, with 10% of groups held out for test. Override
with `--test-fraction`, `--split-seed`, or `--split-group-fields`.

## Train

Run on `della-i21g2` or another GPU compute node after model files and the
environment are staged on shared storage:

```bash
bash examples/wanvideo/biolab_lora/train_wan22_ti2v_5b_lora.sh
```

The launcher uses `metadata_train.csv` when it exists, falling back to
`metadata.csv` for older prepared datasets.

First-frame conditioning is required. The launcher sets `EXTRA_INPUTS=input_image`
by default, refuses values that do not include `input_image`, and appends
`--extra_inputs` after user-supplied arguments so this requirement is not
accidentally overridden.

The trainer processes one clip per GPU process. Use GPU count and
`GRADIENT_ACCUMULATION_STEPS` to control effective global batch size.

LoRA knobs:

- `LORA_RANK`: adapter rank. Default launcher value is 32; use 64 for the first full BioLab run.
- `LORA_TARGET_MODULES`: default is `q,k,v,o,ffn.0,ffn.2`.
- `LORA_ALPHA`: defaults to rank. Set explicitly to lower adapter scale, for example `LORA_RANK=64 LORA_ALPHA=32`.
- `LORA_DROPOUT`: defaults to `0.0`. Try `0.05` only if validation clips show overfitting.

One-GPU smoke with memory sampling:

```bash
bash examples/wanvideo/biolab_lora/smoke_train_1gpu_with_mem.sh
```

The tested H200 smoke used 49 frames at 480x832, LoRA rank 32, gradient
accumulation 1, and peaked at 29215 MiB.

One-GPU LoRA sweep:

```bash
bash examples/wanvideo/biolab_lora/sweep_lora_smoke_1gpu.sh
```

Current sweep results on `della-i21g2`:

| Config | Targets | Trainable params | Checkpoint | Peak H200 VRAM |
| --- | --- | ---: | ---: | ---: |
| rank 16 | `q,k,v,o,ffn.0,ffn.2` | 40.3M | 77 MiB | 28797 MiB |
| rank 32 | `q,k,v,o,ffn.0,ffn.2` | 80.6M | 154 MiB | 29215 MiB |
| rank 64 | `q,k,v,o,ffn.0,ffn.2` | 161.2M | 308 MiB | 29513 MiB |
| rank 32 attention-only | `q,k,v,o` | 47.2M | 90 MiB | 28897 MiB |

The full prepared dataset is estimated at 13678 clips/windows, so rank 64 with
attention plus MLP targets is a reasonable first full run. Use rank 32 full
targets as the conservative fallback. Attention-only is cheaper but should be
treated as an ablation because lab manipulation may need MLP adaptation too.

First 4-GPU run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
ACCELERATE_CONFIG=examples/wanvideo/biolab_lora/accelerate_config_4gpu.yaml \
LORA_RANK=64 \
LORA_TARGET_MODULES=q,k,v,o,ffn.0,ffn.2 \
GRADIENT_ACCUMULATION_STEPS=1 \
DATASET_NUM_WORKERS=0 \
SAVE_STEPS=500 \
bash examples/wanvideo/biolab_lora/train_wan22_ti2v_5b_lora.sh
```

Useful overrides:

```bash
DATASET_ROOT=/path/to/prepared/data \
DATASET_REPEAT=20 \
NUM_EPOCHS=1 \
OUTPUT_PATH=models/train/biolab_smoke \
SAVE_STEPS=100 \
bash examples/wanvideo/biolab_lora/train_wan22_ti2v_5b_lora.sh
```
