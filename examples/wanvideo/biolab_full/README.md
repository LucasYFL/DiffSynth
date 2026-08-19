# FineBio Wan2.2 Full-Weight Fine-Tuning

This directory contains a full-weight counterpart to the existing FineBio
Wan2.2 LoRA workflow. It trains the active Wan2.2 I2V A14B DiT expert while
keeping the text encoder and VAE frozen.

The sibling `examples/wanvideo/biolab_lora/` pipelines remain the authoritative
LoRA workflows and historical experiment record. Nothing here replaces,
renames, or removes them. Full-weight outputs must use separate output and log
roots so that they cannot overwrite LoRA artifacts.

## Current Status

As of 2026-08-07, the BF16 DeepSpeed ZeRO-2 production curriculum is
complete on six H200 GPUs for both high- and low-noise experts. Every one of
the six stages passed its final finite-value scan, deterministic sampler ledger,
checkpoint structure/hash validation, weights-only warm-start binding, and
`COMPLETED` gate with zero skipped optimizer updates. Each expert completed
1,712 updates across cumulative `<=121`, `<=161`, and `<=337` frame stages.

The accepted S3 checkpoint SHA-256 values are:

- High noise: `42d9259b5fe352f43cdacadf67aeb23f9393dd2da2e96d7f5e24cc434142ee11`.
- Low noise: `be4e5df8c9c2130ad6e9052246a09d8fd9acc66e437809e4e537d67048b95137`.

The production training configuration is trainable `dit` only, BF16, ZeRO-2
without CPU offload, 31 deterministic optimizer groups capped at 500,000,000
elements, AdamW with true-constant learning rate `1e-6`, and independent
high/low timestep ranges. The 333-frame capacity gate passed with 11,631 MiB
headroom. ZeRO-3 without offload is the live-qualified memory fallback. CPU
offload and frozen-model FP8 were unnecessary and remain optional,
live-unqualified experiments; FP8 is never used for the trainable DiT.

Paired full-weight inference is implemented and smoke-qualified. It directly
loads the high dense S3 checkpoint first and the low dense S3 checkpoint second,
then the unchanged T5 and VAE. It does not load base DiTs first and does not pass
dense checkpoints through `load_lora`. The legacy base and LoRA modes and all
LoRA launchers remain intact.

The deleted 20-sample LTX evaluation media were deterministically regenerated
from hash-verified original FineBio sources under
`/workspace/yifu/data/finebio_atomic_phase_ltx23_frozen_eval_20_16fps_512x384_v1`.
The replay matched every frozen clip ID, prompt hash, split, phase, and frame
count. The deleted historical MP4/JPEG hashes were never recorded, so byte
identity to those unavailable files is not provable; the regenerated artifact
origin and this limitation are explicit in `verification.json`. A four-step
81-frame end-to-end dense-checkpoint smoke passed. The production evaluation is
also complete: 60 new full-weight videos, all three batch verifiers, the 380-cell
six-arm native audit, a compact reference-style reviewer landing page, 60
lossless storyboards, and six-arm temporal diagnostics passed. The landing page
shows Original, Base Wan2.2, LoRA curriculum S3, and Full-weight curriculum S3
in a responsive row with a global matched-seed selector; the exhaustive native
matrix remains available as `extended_matrix.html`. Manual rendered-page and
media QA found full-weight S3 photorealistic and viable, but not a clear visual
winner over LoRA: conservative smooth motion coexists with occasional
object-identity/scale drift and soft hand-object fusion. See
`FINEBIO_FULL_FINETUNE_PROGRESS.md` for measured throughput, final artifact
hashes, incident evidence, and remaining TODOs.

## Training Contract

- Model: `Wan-AI/Wan2.2-I2V-A14B`.
- Task: first-frame-conditioned I2V SFT with `--extra_inputs input_image`.
- Trainable component: the selected `dit` expert in full; this is not LoRA.
- High-noise boundary: `0..0.358`.
- Low-noise boundary: `0.358..1`.
- Dataset: finalized FineBio Step-2 v5 exact-PTS data at 512x384, 16 FPS,
  real `4n+1` lengths, and no temporal padding.
- Curriculum: cumulative `<=121`, `<=161`, and `<=337` frame metadata views.
- Topology: six GPU processes, per-device batch 1, accumulation 1.
- Precision: BF16 trainable DiT weights.
- Optimizer: AdamW with true-constant learning rate `1e-6`, no implicit warmup,
  strict cross-rank nonfinite-loss failure, and final trainable-value scanning.
- Measured production profile: DeepSpeed ZeRO-2 in BF16 without CPU offload,
  with deterministic optimizer groups capped at 500,000,000 elements.
- GPU-memory fallback: DeepSpeed ZeRO-3 in BF16 without CPU offload.
- Last-resort profiles: ZeRO-2 optimizer CPU offload and ZeRO-3 parameter plus
  optimizer CPU offload. Neither CPU-offload profile has been live-qualified;
  both are expected to trade throughput for GPU-memory headroom.

High and low experts are independent. Within each expert, S1 starts from its
matching base Wan expert. S2 loads the final S1 full-weight checkpoint, and S3
loads the final S2 full-weight checkpoint. These are weights-only transitions:
the next stage starts a new AdamW optimizer and true-constant scheduler because
the metadata fingerprint and sampler plan change.

Do not load a high-noise checkpoint into the low-noise chain or vice versa.

## Regenerate Evaluation Media And Run Full Inference

The recovery command writes regular files, a rebased 20-row manifest, the exact
replayed plan, raw-source receipts, and output hashes only under
`/workspace/yifu/data`:

```bash
cd /workspace/yifu/code/DiffSynth

.venv-biolab-wan/bin/python \
  examples/wanvideo/biolab_full/regenerate_finebio_atomic_phase_ltx23_frozen_eval_media.py \
  --action regenerate --workers 8

.venv-biolab-wan/bin/python \
  examples/wanvideo/biolab_full/regenerate_finebio_atomic_phase_ltx23_frozen_eval_media.py \
  --action verify
```

The full launcher replays that verifier, validates all six training stages,
hashes both dense S3 checkpoints, checks their unique I2V A14B architecture,
requires idle GPUs and sufficient storage, and can be inspected without creating
an output root:

```bash
bash examples/wanvideo/biolab_full/run_finebio_atomic_phase_wan22_full_s3_native_resolution_3seed_eval.sh \
  --preflight-only
```

Production uses six independent H200 workers: two balanced workers for each of
three matched seed offsets. The frozen inference contract is 512x384 stretch
conditioning, exact source length, 16 FPS, 40 denoising steps, CFG 3.5, expert
boundary 0.9, sigma shift 5, quality 9, VAE tiles 30x52 with stride 15x26, and
non-framewise decode. Launch durably with:

```bash
tmux new-session -d -s finebio-full-s3-infer-v1 \
  "cd /workspace/yifu/code/DiffSynth && exec bash \
examples/wanvideo/biolab_full/run_finebio_atomic_phase_wan22_full_s3_native_resolution_3seed_eval.sh"
```

The output root is
`outputs/finebio_atomic_phase_wan22_full_s3_vs_lora_curriculum_s3_native_eval_20260807`.
The completed workflow verifies 60 new full-weight MP4s and all 60 Base MP4s,
then builds a compact `index.html` modeled on the earlier epoch-comparison UI.
Its default four-column comparison is Original, Base Wan2.2, LoRA curriculum
S3, and Full-weight curriculum S3, with global matched Seed 1/2/3 controls; four
additional legacy/Step-2 arms are collapsed. The byte-identical former
380-cell, six-arm native audit is retained as `extended_matrix.html`. The
workflow also renders 60 lossless six-row temporal storyboards and runs six-arm
temporal diagnostics. The shared inference driver exposes optional `--source-manifest`
and `--source-verification` overrides; their defaults remain the historical LTX
paths so existing base and LoRA command semantics do not change. Because those
historical media paths are now missing, an actual legacy base/LoRA rerun must
explicitly pass the recovered manifest and verification paths; existing LoRA
artifacts and launchers are otherwise untouched.

## Repository References

This design was cross-checked against the repository's
[DeepSpeed](../../../docs/en/Training/DeepSpeed.md),
[FP8 Precision](../../../docs/en/Training/FP8_Precision.md),
[Model Training](../../../docs/en/Pipeline_Usage/Model_Training.md), and
[Wan](../../../docs/en/Model_Details/Wan.md) documentation.
Together they define the Accelerate/DeepSpeed path, trainable-parameter FP8
boundary, full-checkpoint I/O, and Wan expert layout followed by this workflow.

## Tested DeepSpeed Environment

DiffSynth documents DeepSpeed support through Accelerate, but `deepspeed` is
not a core dependency. The qualified Runpod environment pins DeepSpeed 0.19.3
with PyTorch 2.6.0+cu124, Accelerate 1.14.0, Transformers 5.13.0, and six H200
GPUs. Installing it remains an explicit environment change; dry runs never
install dependencies.

For the Runpod uv environment, install DeepSpeed only when ready to run GPU
probes:

```bash
cd /workspace/yifu/code/DiffSynth
uv pip install --python .venv-biolab-wan/bin/python 'deepspeed==0.19.3'
.venv-biolab-wan/bin/python -c \
  'import accelerate, deepspeed, torch, transformers; print(torch.__version__, accelerate.__version__, deepspeed.__version__, transformers.__version__)'
```

Record the resolved PyTorch, CUDA, Accelerate, and DeepSpeed versions in the run
provenance before treating any result as reproducible.

With an external DeepSpeed JSON file, the Accelerate YAML must omit the
top-level `mixed_precision` key. Precision is owned by the JSON files, which set
`bf16.enabled=true`. Duplicating the setting makes Accelerate reject the launch
before model training begins.

## Validate The Configurations Without GPUs

The validator checks the intended six-process topology, BF16 precision, ZeRO
stage, offload policy, checkpoint gathering, and activation-checkpointing
contract without launching Accelerate:

```bash
cd /workspace/yifu/code/DiffSynth

PYTHONDONTWRITEBYTECODE=1 .venv-biolab-wan/bin/python \
  examples/wanvideo/biolab_full/validate_deepspeed_config.py \
  --profile zero2 \
  --accelerate-config \
  examples/wanvideo/biolab_full/accelerate_config_zero2_6gpu.yaml \
  --expected-processes 6

PYTHONDONTWRITEBYTECODE=1 .venv-biolab-wan/bin/python \
  examples/wanvideo/biolab_full/validate_deepspeed_config.py \
  --profile zero2_cpu_offload \
  --accelerate-config \
  examples/wanvideo/biolab_full/accelerate_config_zero2_cpu_offload_6gpu.yaml \
  --expected-processes 6

PYTHONDONTWRITEBYTECODE=1 .venv-biolab-wan/bin/python \
  examples/wanvideo/biolab_full/validate_deepspeed_config.py \
  --profile zero3 \
  --accelerate-config \
  examples/wanvideo/biolab_full/accelerate_config_zero3_6gpu.yaml \
  --expected-processes 6

PYTHONDONTWRITEBYTECODE=1 .venv-biolab-wan/bin/python \
  examples/wanvideo/biolab_full/validate_deepspeed_config.py \
  --profile zero3_cpu_offload \
  --accelerate-config \
  examples/wanvideo/biolab_full/accelerate_config_zero3_cpu_offload_6gpu.yaml \
  --expected-processes 6
```

All four commands passed in the qualified environment.

## Historical Six-H200 Timing And Memory

The following immutable two-step probes retain their original configuration,
metrics, six-GPU telemetry, sampler ledger, and logs. They were collected
before the step-4 numerical failure was understood and before ZeRO-2 optimizer
groups were bounded. They remain timing and capacity evidence only; they are
not numerical-stability qualifications.

| Historical profile and frames | Mean step | Last step | Mean samples/s | Peak used | Worst headroom | Evidence directory |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| One-group ZeRO-2, 121 | 14.662646 s | 13.767457 s | 0.410734 | 102346 MiB | 41425 MiB | `/workspace/yifu/job_logs/finebio_full_6gpu_probes/bench-zero2-high-121-ds0193-v3` |
| ZeRO-3, 121 | 33.521751 s | 35.090304 s | 0.179381 | 53380 MiB | 90391 MiB | `/workspace/yifu/job_logs/finebio_full_6gpu_probes/bench-zero3-high-121-ds0193-v1` |
| One-group ZeRO-2, 333 | 62.873318 s | 66.436803 s | 0.095738 | 126646 MiB | 17125 MiB | `/workspace/yifu/job_logs/finebio_full_6gpu_probes/bench-zero2-high-333-ds0193-v1` |

These measurements established that GPU-only ZeRO-2 had 17,125 MiB of sampled
headroom at the observed 333-frame maximum and was materially faster than
ZeRO-3. They did not by themselves establish numerical stability; the updated
31-group 333-frame result is recorded separately below.

Logged step time covers forward, backward, distributed synchronization, and
the optimizer update after the dataloader has delivered a batch. It excludes
model initialization, batch fetching/decoding, validation, and checkpoint
saving. Aggregate steady throughput below is six samples divided by the mean
logged update time after excluding the first update.

Two earlier diagnostic directories are also retained for auditability. The
`bench-zero2-high-121-ds0193-v1` attempt stopped before training because of a
duplicated Accelerate/DeepSpeed precision declaration, while `v2` exposed CRLF
handling in the probe parser. Both defects were fixed and are distinct from the
real step-4 numerical failure.

## Numerical-Stability Diagnosis And Qualified Profiles

The first production attempt, archived at
`/workspace/yifu/code/DiffSynth/models/train/finebio_step2_v5_512x384_wan22_i2v_a14b_full_zero2_bf16_6gpu_seed17_length_curriculum_v1/_failed_numerics_attempts/high_noise_stage1_le121f_lr1e-5_v1`,
was finite for three steps and nonfinite from step 4. Auditing the scheduler
found that the legacy `ConstantLR` path did not keep the configured rate from
the first update, so the full workflow now opts into a true-constant `1e-6`
rate. That correction was necessary but was not the numerical root cause:

- `/workspace/yifu/job_logs/finebio_full_6gpu_probes/qual-zero2-high-production-order-lr1e6-20step-v1` failed before backward at step 4 on all six ranks.
- `/workspace/yifu/job_logs/finebio_full_6gpu_probes/diagnose-zero2-high-production-order-lr0-6step-v1` failed at the same step even with learning rate zero.
- `/workspace/yifu/job_logs/finebio_full_6gpu_probes/diagnose-zero2-high-production-order-tensortrace-lr0-4step-v1` found finite input latents, noise, targets, and weights, but nonfinite `noise_pred`; the first nonfinite DiT parameter was `patch_embedding.weight` on every rank.

A read-only audit of the exact step-2 and step-4 media found no shared data
corruption: file hashes, decode counts, codecs, frame properties, and extracted
input-image PNG equality checks passed. The remaining working hypothesis is
the old single optimizer group: 14,288,901,184 parameters produce a padded
ZeRO-2 partition of about 2,381,483,531 elements per rank across six ranks,
which exceeds the signed-32-bit limit of 2,147,483,647. This explains the
chosen mitigation but is not presented as a proven DeepSpeed backend defect.

| Qualification | Steps | Steady mean update | Aggregate samples/s | Result and evidence |
| --- | ---: | ---: | ---: | --- |
| ZeRO-2 500M groups, high `<=121` production order | 20 | 10.774152 s | 0.556888 | 31 groups, finite loss/gradient, exact `1e-6`, no skipped update: `/workspace/yifu/job_logs/finebio_full_6gpu_probes/qual-zero2-split500m-high-production-order-lr1e6-20step-v1` |
| ZeRO-2 500M groups, low `<=121` production order | 20 | 10.753217 s | 0.557973 | Same gates plus all 14,288,901,184 trainable values finite after update 20: `/workspace/yifu/job_logs/finebio_full_6gpu_probes/qual-zero2-split500m-low-production-order-lr1e6-20step-v1` |
| ZeRO-3, high `<=121` production order | 8 | about 24.47 s | about 0.245 | Stable high-headroom fallback: `/workspace/yifu/job_logs/finebio_full_6gpu_probes/qual-zero3-high-production-order-lr1e6-8step-v1` |
| ZeRO-2 2B groups, high `<=121` production order | 20 | 10.737746 s | 0.558776 | Eight groups; only 0.34% faster than 500M: `/workspace/yifu/job_logs/finebio_full_6gpu_probes/bench-zero2-split2b-high-production-order-lr1e6-20step-v1` |

The 2B group limit is rejected for production. Its 0.34% gain is within normal
benchmark noise and does not justify reducing the indexing safety margin.
ZeRO-2 with a 500M cap is therefore the throughput profile, while ZeRO-3 is the
validated memory fallback.

The 500M-group 333-frame qualification passed all four requested updates with
finite losses and gradients, no skipped update, mean 61.898163 seconds/update,
and mean instantaneous aggregate throughput 0.097444 samples/s. Peak observed
usage was 132140 MiB and worst headroom was 11631 MiB, above the 10 GiB gate.
It also scanned all 14,288,901,184 final trainable values finite and wrote no
checkpoint. Evidence:
`/workspace/yifu/job_logs/finebio_full_6gpu_probes/qual-zero2-split500m-high-333-4step-finalfinite-v1/probe_result.tsv`.

## Exact Curriculum Dry Run

The dry run verifies and prints the resolved six-stage plan without importing
the model, invoking Accelerate, creating output roots, or training on a GPU:

```bash
cd /workspace/yifu/code/DiffSynth

DRY_RUN=1 \
DATASET_ROOT=/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
bash examples/wanvideo/biolab_full/run_finebio_atomic_phase_wan22_step2_v5_512x384_length_curriculum_i2v_a14b_full.sh
```

The generic single-expert launcher also supports `DRY_RUN=1`:

```bash
cd /workspace/yifu/code/DiffSynth

DRY_RUN=1 \
WAN_NOISE_STAGE=high \
DATASET_ROOT=/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1 \
METADATA_PATH=/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1/curriculum_length_121_161_337_v1/metadata_train_le121.csv \
VALIDATION_METADATA_PATH=/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1/curriculum_length_121_161_337_v1/metadata_validation_fixed48.csv \
OUTPUT_PATH=/workspace/yifu/code/DiffSynth/models/train/finebio_wan22_full_dry_run/high_noise/stage1_le121f \
HEIGHT=384 WIDTH=512 MAX_PIXELS=196608 NUM_FRAMES=337 \
FRAME_BUCKETED_SAMPLING=1 TRAIN_SEED=17 DATA_SEED=17 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
bash examples/wanvideo/biolab_full/train_wan22_i2v_a14b_full.sh
```

## Exact BF16 Production Launch

Run the full high-then-low curriculum only after the dry run, configuration
validation, dependency preflight, free-space check, and the longest-frame
split-group probe pass. The explicit group cap makes the production contract
visible even though it is also the curriculum default:

```bash
cd /workspace/yifu/code/DiffSynth

DATASET_ROOT=/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1 \
FULL_MEMORY_PROFILE=zero2 \
OPTIMIZER_PARAM_GROUP_MAX_NUMEL=500000000 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
bash examples/wanvideo/biolab_full/run_finebio_atomic_phase_wan22_step2_v5_512x384_length_curriculum_i2v_a14b_full.sh
```

The curriculum orchestrator defaults to `FULL_MEMORY_PROFILE=zero2` and the
500M cap. The generic expert launcher and bounded probe harness retain a
conservative ZeRO-3 default, so invoke them with both ZeRO-2 settings when
reproducing the throughput profile. The production output and run roots are
separate from all LoRA artifacts. A started process is not a completed run:
require each stage's validated `COMPLETED` marker.

Run production under a durable supervisor such as tmux or a host scheduler;
never make trainer liveness depend on an interactive output consumer. The
orchestrator appends to `${RUN_ROOT}/logs/curriculum_orchestrator.log`, and each
trainer appends directly to its stage log. Use a separate `tail -F` only for
viewing. When recovering a failed stage, first preserve its incomplete output,
then select only that noise/stage subset; exact mid-stage ZeRO resume remains
disabled.

`FINALIZE_EXISTING_SUCCESSFUL_STAGE=1` is a narrow recovery control for a
trainer that already returned success and wrote the exact expected final-step
checkpoint, but whose launcher stopped before final bookkeeping. It does not
resume or launch training. It refuses pre-existing final artifacts and requires
matching full-weight provenance, noise stage, frame limit, metadata checksum,
and warm-start checksum before running the normal checkpoint, ledger, checksum,
and completion validations. Leave it at its default `0` for every normal run.

## CPU-Offload Fallback

Use CPU offload only if a measured BF16 GPU-only profile cannot preserve the
memory headroom gate. Validate the selected fallback config first, ensure
sufficient host RAM, and then dry-run the exact fallback plan:

```bash
cd /workspace/yifu/code/DiffSynth

DRY_RUN=1 \
FULL_MEMORY_PROFILE=zero3_cpu_offload \
DATASET_ROOT=/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
bash examples/wanvideo/biolab_full/run_finebio_atomic_phase_wan22_step2_v5_512x384_length_curriculum_i2v_a14b_full.sh
```

Both DeepSpeed CPU-offload JSON files now set
`zero_force_ds_cpu_optimizer=false`, allowing the client-created AdamW optimizer
instead of forcing DeepSpeedCPUAdam. This fixes the discovered configuration
failure and is covered by static validation, but neither offload profile has
completed a live GPU qualification. Require a multi-step finite run with host-RAM
and throughput telemetry before use. Select offload through the DeepSpeed profile;
do not additionally enable DiffSynth's separate generic model-CPU-offload path.

## FP8 Boundary

Native FP8 training of a trainable DiT is unsupported by DiffSynth and is not a
fallback offered here. The DiT must remain trainable in BF16. GPU-only BF16
already met the measured capacity gate, so FP8 is unnecessary for the selected
production profile.

`FP8_FROZEN_MODELS=1` remains a separate experiment that stores only the frozen
T5 text encoder and VAE in FP8 while computing in BF16. It is deliberately
double-gated because FP8 plus ZeRO has not been qualified in this workflow:

```bash
cd /workspace/yifu/code/DiffSynth

DRY_RUN=1 \
FP8_FROZEN_MODELS=1 \
ALLOW_UNVERIFIED_FP8_WITH_ZERO3=1 \
DATASET_ROOT=/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
bash examples/wanvideo/biolab_full/run_finebio_atomic_phase_wan22_step2_v5_512x384_length_curriculum_i2v_a14b_full.sh
```

This command is configuration review only. Do not use it for production until a
dedicated correctness, memory, loss, checkpoint, and inference comparison passes.
The BF16 baseline does not depend on this experimental path.

## Checkpoint And Resume Policy

Full checkpoints are exported without the `pipe.dit.` prefix so they can be
loaded into the matching Wan expert. The validator requires the exact 1,095-key
set from the corresponding base-model index, 14,288,901,184 BF16 elements, no
LoRA keys, approximately 26.6 GiB of tensor data, and a complete finite-value
scan of every tensor.

The storage policy is final-only: do not create periodic full-model checkpoints
or custom complete training-state snapshots. Retaining one final checkpoint for
each of six expert/stage runs requires approximately `6 x 26.6 = 159.7 GiB`,
excluding the staged base model, logs, safetensors headers, temporary save space,
and any DeepSpeed optimizer shards. Reserve additional temporary space for an
atomic/gathered save rather than relying on the final-size estimate alone.

Exact distributed mid-stage resume is disabled. The existing custom training
state was developed and verified for LoRA and has not been proven to restore
full weights plus partitioned ZeRO optimizer state. A failed full stage must be
restarted from that stage's input checkpoint until a native distributed
save/resume implementation passes an interrupted-run equivalence test.

Capacity planning must also account for checkpoint loading: the current
weights-only path may materialize one approximately 26.6 GiB BF16 expert on each
rank before ZeRO-3 partitions it. Six ranks can therefore consume roughly
160 GiB of host RAM plus Python and framework overhead during a stage transition.

## Post-Run Artifact Validators

The curriculum orchestrator runs two reusable validators before it writes a
stage's `COMPLETED` marker:

- `validate_wan_a14b_full_checkpoint.py` compares the gathered checkpoint with
  the matching expert index, requires exactly 1,095 keys, 14,288,901,184
  BF16 elements and no LoRA keys, then loads every tensor and requires all
  14,288,901,184 values to be finite.
- `validate_finebio_epoch_ledger.py` binds the six-rank sampler ledger to the
  metadata SHA-256, per-rank counts, `4n+1` frame rule, and the stage's expected
  optimizer steps and padding duplicates.

Manual high-noise S1 example:

```bash
cd /workspace/yifu/code/DiffSynth

DATASET_ROOT=/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1
STAGE_OUTPUT=/workspace/yifu/code/DiffSynth/models/train/finebio_step2_v5_512x384_wan22_i2v_a14b_full_zero2_bf16_6gpu_seed17_length_curriculum_v1/high_noise/stage1_le121f

PYTHONDONTWRITEBYTECODE=1 .venv-biolab-wan/bin/python \
  examples/wanvideo/biolab_full/validate_wan_a14b_full_checkpoint.py \
  --checkpoint "${STAGE_OUTPUT}/final.safetensors" \
  --base-index \
  models/Wan-AI/Wan2.2-I2V-A14B/high_noise_model/diffusion_pytorch_model.safetensors.index.json

PYTHONDONTWRITEBYTECODE=1 .venv-biolab-wan/bin/python \
  examples/wanvideo/biolab_full/validate_finebio_epoch_ledger.py \
  --ledger "${STAGE_OUTPUT}/epoch_sample_ledger_epoch_0000.json" \
  --frame-limit 121 \
  --metadata \
  "${DATASET_ROOT}/curriculum_length_121_161_337_v1/metadata_train_le121.csv" \
  --data-seed 17 \
  --world-size 6
```

Use the matching low-noise index for low stages. For S2 or S3, change both
`--frame-limit` and the metadata filename to `161` or `337`. The historical
high-noise checkpoint established gathered-save structure and strict warm-start
loading. The updated validator now adds the full payload scan, and every
production stage must pass it before receiving `COMPLETED`. The low-noise
20-step qualification separately passed an in-memory final scan of all trainable
values; it did not write a gathered checkpoint.

## GPU Qualification Record And Remaining Gates

1. High- and low-noise production-order `<=121` runs each passed 20 strict
   optimizer steps with the 500M ZeRO-2 grouping. Low noise also passed the
   post-final-update scan of every trainable value.
2. ZeRO-3 passed eight strict production-order steps and remains the validated
   high-headroom fallback.
3. The older checkpoint qualification at
   `/workspace/yifu/job_logs/finebio_full_6gpu_probes/qual-zero2-high-121-checkpoint-ds0193-v1`
   produced a 26.62 GiB BF16 file with 1,095 tensors and 14,288,901,184
   elements. SHA-256:
   `962a36abca0dfdb43c4727a0d43b79e49aa5e739f926764d688fc8f3e3f9ce6a`.
4. `/workspace/yifu/job_logs/finebio_full_6gpu_probes/warmstart-zero2-high-121-ds0193-v1`
   strictly loaded all 1,095 keys on six ranks and exercised the weights-only
   transition. The updated validator subsequently scanned all 14,288,901,184
   values in that existing checkpoint finite in 49.573 seconds.
5. The 500M-group 333-frame probe passed four strict updates, the 10 GiB
   headroom gate, final all-value scan, ledger, and GPU-release checks.
6. Both complete S1-to-S2-to-S3 expert chains passed every gathered-save
   scan, ledger validation, warm start, checksum, and completion marker. High
   S3 was accepted at `2026-08-06T16:48:23Z`; low S3 was accepted at
   `2026-08-07T06:24:04Z`.
7. Paired dense-checkpoint I2V passed both an 81-frame CUDA smoke and the full
   60-video, three-seed production evaluation with complete visualization and
   diagnostics artifacts.
8. CPU offload is configuration-correct but live-unqualified. Frozen-model FP8
   is unnecessary for current capacity and remains experimental.
9. Exact distributed optimizer-state resume is not implemented; stage transitions
   remain strict weights-only warm starts with a new optimizer and scheduler.
