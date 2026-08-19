# FineBio Wan2.2 SFT Audit and GRPO Decision Plan

Last updated: 2026-08-01

## Current conclusion

Do not begin GRPO implementation until the SFT baseline and a reward benchmark
pass the gates below. Physical-consistency feedback is promising, but FineBio
is primarily a procedural-causality problem: generated video must preserve
hands, tools, containers, and viewpoint while realizing ordered contact events
and state transitions. A generic smoothness or optical-flow reward can instead
reward frozen or low-motion videos.

The current repository performs SFT only. FlowMatchSFTLoss samples one
ground-truth latent/timestep pair and minimizes flow-matching MSE. There is no
sample-group rollout, decoded-video reward, old/reference policy, transition
log probability, PPO ratio, KL anchor, or GRPO update.

## Main audit takeaways

1. The existing FineBio comparison used 50 denoising steps, CFG 5, and a
   Wan2.2 expert boundary of 0.875. Official Wan2.2 I2V A14B schedule defaults
   are 40 steps, CFG 3.5, sigma shift 5, and boundary 0.900. Because the LoRAs
   were trained with the expert split corresponding to approximately timestep
   900, boundary 0.875 makes the high-noise expert operate partly outside its
   SFT training range.
2. Source preparation clone-pads the last frame. Measured from source metadata,
   5,678 of 6,528 clips (87%) have a frozen tail; the mean is about 0.45
   seconds and the maximum is about one second. SFT treats those cloned frames
   as real targets.
3. The dataset is not mostly single-action despite the atomic-phase name. The
   median clip has seven atomic actions, and the maximum has 42. Long
   multi-action planning is a likely cause of skipped actions, looping, and
   geometry drift.
4. Source JSONL records structured action, hand, manipulated-object,
   affected-object, and relative-time fields. The DiffSynth adapter currently
   retains only video and prose prompt. Preserve the structured fields for
   reward construction rather than recovering them from captions.
5. Validation is stochastic flow-matching MSE and is not a realism metric. The
   existing visual comparison has only 20 conditions and one seed.
6. Rank 128 already adapts roughly 613 million parameters across attention and
   FFN projections. Rank 256 has not shown a clear advantage, so insufficient
   LoRA capacity is not the leading explanation.

## Step 1: controlled schedule re-evaluation

Status: generation completed at 2026-07-28T08:16:59Z. All 240 generated
videos and 20 ground-truth clips passed the report-level codec, dimensions,
frame-count, and FPS checks. The interactive paired review is at
`outputs/finebio_atomic_phase_wan22_official_sampler_3seed_eval_20260728/index.html`.
Provenance remains in `launch_matrix.tsv`, `checkpoint_sha256.tsv`,
`review_manifest.json`, `report_verification.json`, and `logs/`.

This tests the official Wan2.2 denoising schedule parameters. It does not claim
to reproduce the full official inference recipe: resolution remains 512x384
and this driver retains its existing English negative prompt.

### Step-1 visual finding

A matched seed-0 review of all 10 held-out clips, followed by a three-seed
review of representative conditions, found that the official schedule is a
better-controlled default but not a material realism fix.

- Base Wan2.2 was effectively tied on most clips. A few official-schedule
  samples retained the workbench or tool layout slightly better, while other
  clips developed equally severe or worse hand/tool/object fusions.
- The LoRAs usually produced more motion than base, but the extra motion did
  not reliably become the requested ordered actions. Skipped sub-actions,
  hovering or repeated poses, malformed pipettes, lost small containers, and
  incorrect contact/state transitions remained under both schedules.
- Rank-128 epoch 2 was not consistently better than epoch 1, and the available
  rank-256 checkpoint was not consistently better than rank 128. There is no
  reliable checkpoint winner from this visual pass.
- Changing the seed often changed the full action trajectory, framing, chosen
  object, and deformation failure more than changing the sampler at a matched
  seed. A one-seed comparison is therefore underpowered.
- The new run changed boundary, step count, and CFG together, so its weak effect
  cannot be assigned to one parameter. MP4 quality also changed from 5 to 9;
  apparent codec sharpness is not evidence of better generation.

The sampler mismatch was a real evaluation confound, not the root cause of the
unrealistic results. The common failure is procedural: preserving identity and
geometry while executing ordered approach/contact/manipulation/release and
before/after state transitions. The official schedule should remain the
baseline for subsequent experiments, but Step 1 points to Step 2 and the
reward benchmark in Step 3, not directly to GRPO implementation. In particular,
a generic smoothness or physical-consistency scalar could reward the calmer,
more static samples even when they complete fewer required actions.

### Frozen evaluation set

- 20 existing conditions: 10 train and 10 held-out test clips.
- Identical prompt, first frame, duration, frame count, and split across models.
- Three paired seed variants per condition. Variant 0 uses the existing frozen
  seed; variants 1 and 2 use source seed plus offsets 1 and 2 modulo 2**32.
- Total: 20 conditions x 3 seeds x 4 models = 240 videos and 29,424 frames.

### Model matrix

| Label | High-noise weights | Low-noise weights |
| --- | --- | --- |
| base | None | None |
| r128_epoch1 | rank-128 step 1170 | rank-128 step 1170 |
| r128_epoch2 | rank-128 step 2340 | rank-128 step 2340 |
| r256_latest | rank-256 step 1170 | rank-256 step 1000 |

The rank-256 pair is called latest, not epoch 1, because step 1000 is the latest
complete low-noise checkpoint available locally. It is therefore not a strict
capacity-controlled comparison.

### Controlled generation settings

- Wan2.2 I2V A14B, 512x384, exact source frame count, 16 fps.
- 40 denoising steps, CFG 3.5, expert boundary 0.900, sigma shift 5.
- MP4 quality 9 to reduce review-time compression artifacts.
- One persistent model variant per free H200: GPUs 1, 3, 4, and 5.
- Every prepare and generate command receives the same explicit settings.
- Existing output directories are not reused or overwritten.

Experiment root:

outputs/finebio_atomic_phase_wan22_official_sampler_3seed_eval_20260728

Launcher:

examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_official_sampler_3seed_eval.sh

### Step-1 evaluation rubric

Review train and held-out clips separately, blind to model label where
possible. Score each item on:

1. first-frame/viewpoint preservation and visibility-conditioned object
   preservation (exact identity only when the conditioning view reveals it);
2. required action coverage and action order;
3. correct approach/contact/manipulation/release timing;
4. hand, tool, and container geometry, including penetration and morphing;
5. required state transition or material response;
6. temporal continuity, flicker, looping, and unintended freezing;
7. overall realism.

Report per-model means, per-condition win rates, and seed variance. The primary
comparison unit is a paired condition and seed, not an unpaired aggregate.
Codec/frame verification only proves output integrity; it does not prove which
weights or sampler produced a file, so launch metadata and logs are retained.

### Step-1 decision gate

- If official schedule settings materially improve every model, treat the
  former sampler as a major confound and re-establish SFT before RL.
- If epoch 2 or rank 256 improves flow loss but loses paired human judgments,
  prefer the earlier/smaller checkpoint and investigate overfit.
- If all variants fail on the same action/contact events, proceed to the
  structured reward benchmark.
- Do not use GRPO to compensate for frozen-tail supervision; remove or mask the
  data artifact first.

## Step 2: repair and stratify the SFT baseline

Status: the exact-source-PTS v5 planning core, production extraction, exhaustive
verification, and DiffSynth handoff are complete. The production 832x480,
337-frame loader profile was approved on 2026-07-29. The frozen production plan is
`data/finebio_atomic_phase_wan22_step2_nopad_16fps_832x480_v5`, with policy
fingerprint
`e9b7f2ffb3cf33be4c51769b0312258afb1ab9eb226ca0eec5b79948d943de25`.
It contains 5,465 clips, 47,316 retained source actions, and 778,529 planned
frames; the observed maximum is 333 frames and all physical OOB, duplicate,
unlisted-action-hit, and temporal-padding counts are zero. Its temporal rows,
dependency rows, and rejection rows are identical to the earlier 512x384 plan
after normalizing the spatial policy identity. The 512x384 plan remains frozen
comparison evidence, not the production extraction target.

The production seven-clip/1,183-frame high-resolution smoke passed at
`data/finebio_atomic_phase_wan22_step2_nopad_16fps_832x480_v5/smoke_exact_pts_832x480_v1`.
The approved extraction-only profile is
`data/finebio_atomic_phase_wan22_step2_nopad_16fps_832x480_v5/approved_extraction_profile_exactpts_832x480_337f_v1.json`,
and its completed versioned output root is
`/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_832x480_337f_v1`.
All 5,465 clips were materialized and handed off as 4,895 training rows and 570
held-out rows. The replacement one-epoch 832x480 Step-2 SFT completed both
Wan2.2 experts at local step 816 under
`models/train/finebio_step2_v5_wan22_i2v_a14b_r128_832x480_337f_6gpu_seed17_20260729T083041Z`.
Its durable wrapper marker at
`/workspace/yifu/job_logs/finebio_step2_v5_training/20260729T083041Z/status`
records `EXITED rc=0 pid=283775 utc=2026-07-30T11:04:15Z`. The training
infrastructure, deterministic recipe, one-GPU memory/throughput benchmark, and
six-GPU adaptive-policy and numerical-resume gates are recorded below. The old
padded dataset and its completed checkpoints remain immutable references.

### Step-2 policy lineage and version namespace

The `v1` through `v5` labels below version the **data-planning policy**. They
are not LoRA ranks or epochs, model checkpoints, extracted datasets, SFT runs,
or GRPO runs. In particular, `smoke_exact_pts_v1` means the first revision of
the v5 smoke evidence, and `policy_comparison_v1` means the first revision of
the comparison bundle; neither refers to the Step-2 data-policy v1.

| Version | Meaning and principal change | Artifact/evidence status | Decision |
|---|---|---|---|
| v1 | Retrospective name for the initial all-or-nothing replanning prototype: floor-only `4n+1`, target 161, minimum 81, but every component in an eligible protocol step had to be jointly coverable. One infeasible component could reject the whole step. | No surviving manifest explicitly identifies itself as v1. The earlier unversioned read-only simulation is the chronological predecessor of v2, so its association with “v1” is retrospective rather than a frozen historical fact. | Prototype only; never use or quote its rerun counts as a frozen dataset. |
| v2 | Added partial-retention dynamic programming: reject an infeasible component while retaining compatible components from the same step. | Transient plan-only manifest, not a durable repo dataset root: 5,554 clips, 47,808 retained and 677 rejected **eligible** actions. It had no source-timing manifest, dependency manifest, interval contract, complete 50,659-action accounting, physical label-purity audit, or hard three-second merge cap. | Superseded; never extract or train from it. Its eligible-only retention is not comparable to v3-v5 whole-source retention. |
| v3 | First durable repo plan. Added a three-second hard merge cap, complete source-action accounting, dependency/timing provenance, half-open action boundaries, and bounded source-tail checks. | Frozen at `data/finebio_atomic_phase_wan22_step2_nopad_16fps_512x384_v3`: 5,495 clips and 47,499/50,659 actions. Later exact-source reconstruction found 824 leaking clips, 885 omitted-action incidences, and one out-of-bounds sample because validation used nominal sample times rather than the decoder's physical PTS mapping. | Discovery evidence only; never extract or train from it. |
| v4 | Replaced nominal-grid validation with full affine source-packet PTS verification and exact physical sample selection. It also required the selected physical frame to remain inside the nominal protocol-step bound. | Frozen sensitivity at `data/finebio_atomic_phase_wan22_step2_nopad_16fps_512x384_v4`: 5,390 clips, 46,595 actions, and zero physical violations. The extra step-bound rule rejected 345 otherwise complete components when ceiling selection landed only a sub-frame beyond the nominal boundary in unlabeled time. | Safe but over-strict sensitivity only; do not use for the main extraction. |
| v5 | Keeps v4's exact source-PTS/EOF/unlisted-action checks, but restores the nominal annotation boundary as the grouping authority. It permits less than one source-frame interval of physical overrun only when that interval contains no unlisted action. | Production plan at `data/finebio_atomic_phase_wan22_step2_nopad_16fps_832x480_v5`: 5,465 clips, 47,316 actions, 778,529 frames, observed maximum 333, zero physical violations, a passed 832x480 seven-clip/1,183-frame exact-PTS smoke, completed full extraction, verified 4,895/570 train/test handoff, and completed one-epoch 832x480 SFT with both experts at step 816. The earlier 512x384 plan is retained as comparison evidence. | **Approved and completed planning core, extraction, materialization, handoff, and high-then-low SFT baseline.** GRPO is not approved. |

For future reports, always write both the scope and version, for example
“Step-2 data policy v5” or “v5 exact-PTS smoke revision 1,” rather than an
unqualified “v1” or “v5.”

### V5 decisions accepted on 2026-07-29

The following judgments are accepted as part of the v5 planning core:

- Permit reuse of action-free context across neighboring output clips. Exactly
  1,779 of 2,620 adjacent within-step clip pairs share physical source frames;
  the maximum overlap is 110 frames, and 16,674 selected source frames are
  reused, approximately 2.1% of all selected-frame references. This reuse is
  across clips only. Every clip still has strictly increasing, distinct source
  indices, so it is neither clone padding nor a duplicate frame inside a clip.
- Accept that seven ultra-rare labels have no retained v5 example rather than
  forcing them into physically unsafe or mislabeled clips:
  `insert-red_pipette-8_tube_stripes_lid` (1),
  `put-tube_without_lid-left_hand` (1),
  `put-tube_without_lid-right_hand` (2),
  `put-tube_without_lid-trash_can` (1),
  `take-8_tube_stripes_lid-micro_tube_rack` (2),
  `take-tube_without_lid-left_hand` (2), and
  `take-tube_without_lid-right_hand` (1). Their absence remains explicit in
  rejection/accounting manifests and should be revisited with new source data,
  not hidden by relabeling or synthetic temporal support.

The production materialization contract was completed and approved for this
832x480/337 extraction only. The fail-closed path is
`extract_finebio_atomic_phase_wan22_step2_exact_pts.py`, followed by
`finalize_finebio_atomic_phase_wan22_step2_v5_dataset.py`, with training only
through `run_finebio_atomic_phase_wan22_step2_v5_i2v_a14b_lora.sh`. It selects
exact planned raw PTS; hashes the full source media;
requires the probed FineBio input path to be `yuvj420p`, full-range (`pc`), and
left-chroma; and records the explicit BT.709 input-matrix assumption because
the sources do not declare a matrix. It converts to BT.709 limited-range
`yuv420p`, encodes with x264 `medium` at QP 0, proves lossless decoded-frame
equality, and writes a PNG whose decoded pixels exactly equal output frame 0.
The output lives in a profile-named versioned root. The dedicated v5 finalizer
validated every manifest/hash and built the DiffSynth handoff; the legacy
`16n+1` adapter remains forbidden. Variable-length online training remains
per-device batch size 1, and the explicit `NUM_FRAMES` must equal the ceiling
frozen in that handoff.

Production resolution is 832x480 and the retained ceiling is 337 frames. All
FineBio sources are 4:3, so aspect-preserving placement produces a 640x480
active image with 96-pixel pillars on both sides. Relative to the 512x384
comparison plan, the active image has 1.25x greater linear sampling in each
dimension. The longest retained clip is 333 frames. A future ceiling below 333
may not crop or prefix-truncate those clips; it requires a filtered subset or
a new action-aware plan, policy/versioned root, and fresh audit. The current
approval authorizes the bound extraction and the fresh-output, high-then-low
production recipe below. It does not authorize beginning GRPO.

### Step 2A: no-padding atomic-phase dataset

#### Accepted production planning contract

- Re-extract from the original FineBio first-person videos, not from the
  already clone-padded MP4s.
- Preserve the frozen source-video train/test split and complete atomic-action
  membership. A retained clip may not cut, omit, or relabel an atomic action.
- Use 832x480 at 16 FPS with variable Wan-valid frame counts satisfying
  `(F - 1) % 4 == 0`. Preserve aspect ratio: every 4:3 source becomes a
  640x480 active image with 96-pixel pillars on the left and right. Keep the
  frozen 512x384 plan/smoke only as comparison evidence.
- Target phases around 10 seconds by combining nearby, temporally compatible
  atomic components. Use 81 frames as the semantic minimum, corresponding to
  five seconds of temporal support at 16 FPS. The production retained ceiling
  is 337 frames and the observed maximum is 333.
- Treat the original video's verified packet PTS as authoritative. Map each
  nominal 16-FPS sample to the first physical source PTS at or after it, then
  choose `F = min(F_max, 1 + 4 * floor((F_raw - 1) / 4))` from distinct,
  in-bounds real frames. Never manufacture missing frames and reject a row when
  `F < F_min`.
- A generic `fps=16` source filter is not equivalent to this mapping and is
  forbidden. Extraction must select the exact planned raw PTS sequence.

#### Action-aware planner

1. Build transitive overlap components from the structured atomic annotations,
   then deterministically partition each step with a retention-first dynamic
   program toward the 10-second target, without crossing protocol steps or the
   frozen split boundary.
2. For a candidate below the five-second minimum, the optimizer may merge
   compatible neighboring components or extend only through real, action-free
   source context. If no real `4n+1` window can contain it, record
   `no_action_safe_4n1_window`; if a feasible component cannot coexist in the
   disjoint optimum, record `disjoint_partition_conflict`.
3. Record the full action envelope from the first labeled action start through
   the last labeled action end. Select and, when needed, shift the rounded
   window only inside permitted action-free margins.
4. Require the final retained temporal support, `(F - 1) / FPS`, to contain the
   complete action envelope. If context extension or a compatible merge cannot
   make it fit, the candidate is infeasible and must not be emitted.
5. Regenerate phase indices/counts and chronological prompts after grouping;
   do not reuse a caption whose action list no longer exactly matches the clip.

#### Extraction and provenance

- Select the exact planned raw source PTS, reset those selected timestamps to
  16 FPS, spatially scale/pad, and encode exactly `F` frames. Explicit 16-FPS
  CFR output metadata is required, and decoded frame hashes/counts must prove
  that CFR encoding neither duplicated nor dropped an already selected frame.
  The filter graph must not contain `tpad` or any temporal clone/repeat
  operation.
- Write a new versioned dataset root; never overwrite or reuse the old media.
- Preserve structured action, hand, manipulated-object, affected-object,
  absolute time, and clip-relative time fields in a companion JSONL. The CSV
  used by DiffSynth may remain compact but must link one-to-one by `clip_id`.
- Record source bounds, decoded raw frames, selected bucket, discarded frames,
  temporal support, container duration, action-envelope bounds, context on
  each side, grouping/merge decisions, and every rejection reason.
- Hash the planner policy, source annotations, split manifests, emitted
  manifests, and source-to-output mapping.

#### Acceptance gates before full SFT

1. A plan-only audit reports bucket, duration, actions-per-clip, merge, and
   rejection distributions separately for train and held-out data.
2. Boundary tests cover `F_min - 1`, exact valid lengths, valid plus one to
   three frames, the maximum, and over-maximum inputs.
3. A moving-tail extraction smoke proves that the last retained frames come
   from the source and are not clones.
4. Before bulk work, freeze an explicitly approved, versioned extraction
   profile whose width, height, FPS, and frame ceiling exactly match its bound
   plan. Full verification then decodes every output and requires exact frame
   count and profile resolution/FPS, `4n+1`, zero temporal padding, an exact
   decoded-frame-0 PNG, no split leakage, unique clip IDs, full containment of
   every labeled action, source/content hashes, and pinned color metadata.
5. The current online Wan loader is exercised on at least two different valid
   lengths. Training remains per-device batch size 1. Explicit `NUM_FRAMES`
   must equal the finalized profile ceiling, while the loader uses each file's
   shorter valid length. A lower ceiling requires a subset/replan, never silent
   prefix truncation. The dedicated v5 handoff must pass and the legacy
   `16n+1` adapter must not run.

Gates 1 and 2 pass for the frozen 832x480 production plan. Gate 3 passed at the
production setting: it used 1,183 frames across seven clips and proved exact
source-PTS selection, strict source-index increase, exact 16 FPS, 832x480,
`4n+1`, zero padding, and decoded lossless pixel equality. The generic
loader can still floor an unexpected 80-frame file to 77 frames, so the
planner's 81-frame minimum and exhaustive decoded-output gate remain mandatory.
Gates 4 and 5 now pass for the complete extraction and finalized handoff.

There is no short-to-long or action-count curriculum in the first replacement
SFT. Online frame bucketing is solely a systems optimization: for six ranks it
forms exact-length six-sample groups, pools all exact-bucket remainders into
adjacent-length groups, adds only the one globally required duplicate
(4,895 -> 4,896), then globally shuffles the groups. Each rank therefore
receives 816 samples without hidden Accelerate padding. The epoch ledger records
the exact global order, plan hash, per-rank counts, and explicit duplicate.

The concrete first recipe is two independent Wan2.2 I2V A14B LoRA experts
(high and low noise), each rank 128 / alpha 128 / dropout 0 on
`q,k,v,o,ffn.0,ffn.2`, 832x480, loader ceiling 337, batch 1 per GPU, six GPUs,
global batch 6, one epoch, AdamW at `1e-4`, weight decay `0.01`, and constant
scheduling. Use `TRAIN_SEED=17`, `DATA_SEED=17`, workers 0, frame bucketing on,
inline validation off, gradient checkpointing for every clip, adaptive
activation-checkpoint CPU offload when the synchronized global maximum decoded
length is at least 297 frames, and no model CPU offload under DDP. The cutoff is
inclusive; 289 is the last non-offloaded real dataset bucket. Both ordinary
LoRA checkpoints and complete v2 training states are due at steps 250, 500,
750, and the final step 816. Output and run roots encode GPU/process,
per-device-batch/accumulation/global-batch shape, both seeds, checkpointing and
activation-offload cutoff, learning rate, epochs, and repeat.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
DATASET_ROOT=/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_832x480_337f_v1 \
WIDTH=832 HEIGHT=480 NUM_FRAMES=337 \
TRAIN_SEED=17 DATA_SEED=17 \
bash examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_step2_v5_i2v_a14b_lora.sh
```

The one-GPU 832x480 rank-128 feasibility benchmark on an H200 with 143,771 MiB
total memory produced:

| Memory mode | Frames | One-step time | Peak sampled memory | Result |
|---|---:|---:|---:|---|
| no gradient checkpointing | 81 | n/a | 142,741 MiB | OOM |
| no gradient checkpointing | 121 | n/a | 142,720 MiB | OOM |
| no gradient checkpointing | 161 | n/a | 142,897 MiB | OOM |
| gradient checkpointing | 121 | 43.82 s | 80,671 MiB | pass |
| gradient checkpointing | 161 | 68.77 s | 93,851 MiB | pass |
| gradient checkpointing + activation-checkpoint CPU offload | 161 | 86.50 s | 70,019 MiB | pass |
| gradient checkpointing | 241 | 132.41 s | 122,734 MiB | pass |
| gradient checkpointing + activation-checkpoint CPU offload | 241 | 164.87 s | 84,453 MiB | pass |
| gradient checkpointing | 289 | 182.24 s | 131,573 MiB | pass |
| gradient checkpointing | 297 | 194.07 s | 133,574 MiB | pass |
| gradient checkpointing | 333 | 235.98 s | 142,853 MiB | unsafe |
| clean gradient checkpointing + activation-checkpoint CPU offload | 333 | 279.57 s | 96,393 MiB | pass |

These are one-step feasibility timings, not steady-state throughput results.
All real no-checkpointing probes, including the shortest 81-frame cell, OOMed,
so gradient checkpointing is mandatory at every length. Plain checkpointing at
333 frames left unsafe memory margin, while clean activation-checkpoint CPU
offload made that maximum feasible. The adopted policy therefore keeps
gradient checkpointing on for every clip and activates activation-checkpoint
CPU offload for a synchronized global maximum of 297 frames or more; it never
enables model CPU offload. Only 14 of 4,895 training clips are at least 297
frames.

The seed-17 frame-bucket proxy reduced the sum of six-rank group maxima from
154,660 frames under plain shuffle to 116,300, a 24.8% reduction. Mean within-
group frame span fell from 89.46 to 0.26 frames, with exactly one explicit
padding duplicate.

### Six-GPU launch-gate results (2026-07-29)

Smoke evidence is rooted at
`/workspace/yifu/job_logs/finebio_step2_v5_sixgpu_smokes/20260729T080330Z`.

- The full and resume smoke used six H200s, rank 128, the high-noise expert,
  832x480, two global groups of six 121-frame clips, train/data seed 17,
  bucketing, gradient checkpointing throughout, and the inclusive activation
  CPU-offload cutoff of 297. Complete `state-step-1` and `state-step-2`
  artifacts were written. Full step 2 and step 2 resumed from step 1 had
  exactly equal loss, `0.04843265935778618`. Serialized hashes were not
  byte-equal: tensor comparison found small rounding-scale differences in all
  800 BF16 tensors, with `2.0395181376283171e-7` mean absolute difference
  across per-tensor means and `0.00012302398681640625` maximum absolute
  difference. The numerical resume gate passed; the byte-exact gate did not.
  This is likely, by inference, consistent with the DDP first-iteration
  bucket/reduction path after restart, so byte-exact resume is not claimed.
- The seed-17 boundary smoke was finite in both steps. Step 1 used
  `[277,277,281,281,285,289]`, selected gradient checkpointing only with
  activation offload disabled, had loss `0.031107958406209946`, and took about
  185.99 seconds. Step 2 used `[321,325,325,329,333,333]`, selected gradient
  checkpointing plus activation CPU offload, had loss
  `0.040633220225572586`, and reached about 468.5 seconds total, or about
  282.5 seconds for the second step. Numeric recorded peaks by GPU were
  `130391, 130720, 130800, 132119, 133179, 135059` MiB of 143,771 MiB. The
  worst headroom was 8,712 MiB, passing the predeclared 8,192-MiB gate by
  520 MiB. Minimum host `MemAvailable` was 1,614.3 GiB / 80.09%. Dmon peak
  parsing must coerce numeric strings; the earlier lexicographic parsing was
  wrong and was corrected.

Retain the inclusive cutoff of 297 and no model CPU offload. The full
high-then-low production launch is approved, requires fresh outputs, keeps
workers at 0, and keeps inline validation off. Fixed-noise checkpoint selection
is intentionally not claimed here.

#### Planning audit correction

The legacy padded source planner did not match the intended approximately
10-second policy: it targets seven seconds, with median 6.98 seconds, and only
642 of 6,528 clips are at least 10 seconds. A naive 4n+1 tail crop would place
the final labeled action beyond the retained endpoint in 2,617 clips; 1,262
cannot be repaired merely by shifting that shorter crop inside the existing
bounds. This is why the replacement must replan action groups before
extraction. The generic LTX bucket path is the useful reference because it
selects only buckets no longer than the available real frames; the
FineBio-specific LTX scripts are not a reference here because they explicitly
ceil durations and clone-pad.

#### Exact-source-PTS correction and final v5 decision

The plan-only implementation is
`prepare_finebio_atomic_phase_wan22_step2_dataset.py`. It verifies the complete
affine source packet-PTS sequence before partitioning, hashes every source
timing sequence and indirect protocol/preparer input, incorporates the complete
frame policy into the clip identity, and asserts that every one of the 50,659
source atomic annotations belongs to exactly one of the retained or rejected
sets. It reconstructs every selected physical frame and fails if it is out of
bounds, repeated, or inside any half-open source action interval omitted from
that clip's label.

Run the planner with the repository's pinned
`.venv-biolab-wan/bin/python` (Python 3.10). Its output is byte-stable in that
environment; the system Python 3.12 changed floating-point summary aggregation
and is not the canonical planner runtime.

The original v3 nominal-grid audit reported zero label-purity hits, but that
claim was physically wrong: the actual decoder chooses the first source PTS at
or after each nominal time. Independent reconstruction of that mapping found:

- 781,275 reconstructed samples across 5,495 clips;
- 824 unlisted-action-hit samples in 824 distinct clips;
- 885 omitted-action incidences because some omitted actions overlap; and
- one sample beyond physical EOF.

This does not implicate floor-only `4n+1`; it exposes a nominal-versus-source
timestamp mismatch. V3 is retained only as discovery evidence and must not be
used for extraction.

The earlier 98.6% figure counted only actions that had already survived source
step filtering. It is not the end-to-end retention rate and must not be used as
such. All final comparisons use all 50,659 source annotations, including
protocol-step exclusions.

| Policy | Role | Clips (train/test) | Retained actions | Retention | Physical result |
|---|---|---:|---:|---:|---|
| v3 | nominal-grid discovery | 5,495 (4,925/570) | 47,499 | 93.762% | 824 hit samples, 885 omitted-action incidences, 1 OOB sample |
| v4 | over-strict step-bound sensitivity | 5,390 (4,830/560) | 46,595 | 91.978% | zero OOB, duplicate, or unlisted-action samples |
| v5 | exact-source-PTS choice | 5,465 (4,895/570) | 47,316 | 93.401% | zero OOB, duplicate, or unlisted-action samples |

V4 enforced the physical selected-frame timestamp against the nominal protocol
step end. That rejects a complete tail action when the ceiling-selected source
frame falls a few milliseconds after the nominal boundary, even if that
sub-frame interval is unlabeled. V5 keeps the nominal protocol boundary for
annotation grouping, enforces exact physical EOF and unlisted-action purity,
and permits less than one verified source-frame interval of unlabeled overrun.

Relative to v3, v5 removes 183 actions and 30 clips, a cost of 0.361239
retention percentage points, while eliminating the discovered physical leaks.
Relative to over-strict v4, it recovers 721 actions and 75 clips, or 1.423242
retention percentage points.

All three policies use 81-333 frames, every row is `4n+1`, none uses temporal
padding, and every median is 145 frames / 9.0 seconds. Their duration curves are
nearly identical; physical correctness, rather than clip length, decides the
policy.

The independent v5 audit re-read all 226 source videos and all 1,568,586 packet
PTS, reconstructed all 778,529 selected samples, and verified every stored
source/artifact/dependency hash. It found zero out-of-bounds samples, repeated
indices, or nominal/physical overlaps with unlisted actions. Four planned clips
legitimately end on the last physical source frame.

The variable-length result supports the approximately ten-second assumption
without making it a hard duration: median support is 9.0 seconds, mean support
is 8.84 seconds, 722 clips are exactly 161 frames / 10.0 seconds, and 5,274 of
5,465 clips merge multiple overlap components. Shortness is uncommon but not
zero: 96 eligible steps are fully rejected, so the 81-real-frame floor remains
an enforced data-quality rule rather than an assumption.
The initial retention-first policy could join actions across gaps as large as
4.16 seconds. The nominal-grid gap sensitivity sweep retained 45,553 actions at
a strict 1.0-second cap, 46,819 at 1.5 seconds, 47,184 at 2.0 seconds, 47,499 at
3.0 seconds, and 47,550 with no cap. For the first replacement SFT dataset, use
a one-second soft nearby threshold plus a three-second hard cap. The 3-second
choice sacrifices only 51 of 48,483 eligible actions versus uncapped (0.105%)
while preventing crossings between 3.00 and 4.16 seconds. Keep the recorded gap
fields so a stricter one- or two-second subset can be evaluated without silently
changing the main recipe. Those sweep counts predate the exact-source-PTS
correction and are sensitivity evidence, not final v5 retention totals.

Boundary and physical-media corrections are now frozen as follows:

- semantic retained samples form a closed interval from the first through the
  last planned sample;
- atomic annotations use half-open `[start, end)` intervals: a prior action's
  end is a safe context boundary, while the next action's start belongs to that
  next action;
- every source action omitted from a clip label is a forbidden half-open
  interval; a candidate whose sample grid lands in it must shift, merge, or be
  rejected;
- the complete source packet-PTS sequence is hash-verified and every nominal
  sample maps to its exact planned physical frame;
- the nominal protocol-step boundary remains the annotation authority. A
  ceiling-selected physical frame may fall less than one source-frame interval
  after that boundary only when it hits no unlisted action;
- final planned samples may not exceed the bounded tail packet timestamp of
  the physical source, and annotations beyond that timestamp are quarantined;
- extraction must still decode and verify every output, because the planning
  probe establishes source timestamp feasibility but is not a substitute for
  the exact post-encode frame-count gate; and
- the complete source-action union, split isolation, policy fingerprint,
  prompt hash, source dependency hashes, and timing-manifest hash must all pass
  before extraction is considered authorized by this plan.

The exact-PTS smoke implementation is
`smoke_finebio_atomic_phase_wan22_step2_exact_pts.py`. It materialized seven
clips totaling 1,183 frames: 81-frame minimum, 161-frame target,
333-frame maximum-observed, and all four physical-EOF rows. FFmpeg `showinfo`
matched every planned raw source PTS; every selected source index increased;
the outputs were H.264/yuv420p at exact 16 FPS and 512x384; decoded frame
hashes matched the selected/scaled source hashes exactly; and all tail PTS were
distinct. Temporal padding remained zero.

The frozen smoke evidence is at
`data/finebio_atomic_phase_wan22_step2_nopad_16fps_512x384_v5/smoke_exact_pts_v1`.
The v3/v4/v5 comparison and reproducible visualizations are at
`data/finebio_atomic_phase_wan22_step2_nopad_16fps_512x384_v5/policy_comparison_v1`.
It includes policy overview, frame/duration, rejection-reason, and physical
source-audit plots.

Conclusion: use the v5 planning core. The user's proposed floor-only rule is correct, but
floor-only `4n+1` is not sufficient by itself: exact physical source PTS are
the required selection authority. Do not clone-pad, do not use a generic source
FPS filter, and do not rescue a clip below 81 real selected frames. Short clips
should remain uncommon because the planner first merges nearby compatible
atomic components toward 10 seconds; infeasible residue stays explicitly
logged rather than being manufactured.

Extraction, exhaustive decoded-output verification, and the dedicated v5
training handoff are complete, and the one-GPU memory/throughput feasibility
benchmark and 2026-07-29 six-GPU smokes support the adaptive
activation-checkpoint CPU-offload policy and numerical resume. Byte-exact
resume is not claimed. The one-epoch 832x480 high-then-low production SFT also
completed at local step 816 for each expert under
`models/train/finebio_step2_v5_wan22_i2v_a14b_r128_832x480_337f_6gpu_seed17_20260729T083041Z`;
the durable wrapper status is `EXITED rc=0`. It used workers 0 and inline
validation off and did not mutate the old padded dataset or the 512x384
comparison artifacts. GRPO remains downstream of the SFT baseline and reward
qualification gates.

### Step-2 post-training controlled visualization

The final checkpoints from the one-epoch Step-2 SFT are
`models/train/finebio_step2_v5_wan22_i2v_a14b_r128_832x480_337f_6gpu_seed17_20260729T083041Z/high_noise/step-816.safetensors`
(SHA256 `c14abf0177998db1dc1903483724c2c9687873bfa9ad1dae6d25c964803c5d86`)
and
`models/train/finebio_step2_v5_wan22_i2v_a14b_r128_832x480_337f_6gpu_seed17_20260729T083041Z/low_noise/step-816.safetensors`
(SHA256 `866984a6379845797036dc2d52e1124035cfacc18a021a865dc92efd57a00a1f`).

The primary comparison is the historical `r128_epoch1` step-1170 LoRA at
512x384 versus the final Step-2 step-816 LoRA at 832x480. Both are rank 128
and nominally one epoch, but exposure is still uncontrolled because their
datasets, global batch sizes, and step counts differ. Historical
`r128_epoch2` and `r256_latest` are secondary comparators.

Reuse exactly 180 existing official-sampler legacy LoRA videos: three legacy
LoRA variants x 20 frozen conditions (10 train and 10 held-out) x three seed
offsets. Generate only 60 new final-Step-2 videos at 832x480: 20 conditions x
three offsets. Do not generate a new base-832 column or a `step2_512` column.
Prepare three batches at world size 2, with offsets 0, 1, and 2 assigned,
respectively, to GPU pairs 0/1, 2/3, and 4/5.

Generation uses the official sampler settings: 40 steps, CFG 3.5, boundary
0.9, sigma shift 5, quality 9, 16 FPS, exact source frame counts,
`framewise_decoding=false`, and tiled processing. `fit-black` conditioning at
832x480 places the 4:3 512x384 conditioning image in a 640x480 active region
with 96-pixel black pillars on each side.

The HTML defaults to native 1:1 display from the original model MP4 dimensions
with horizontal scrolling. Fitted display is optional and display-only; no
media are copied or transcoded. The focused output root is
`outputs/finebio_atomic_phase_wan22_step2_vs_legacy_lora_native_eval_20260730`,
launched by
`examples/wanvideo/biolab_lora/run_finebio_atomic_phase_wan22_step2_native_resolution_3seed_eval.sh`.
The launcher deliberately refuses incomplete pre-existing batch directories
instead of overwriting or resuming them. Status is sourced from
`outputs/finebio_atomic_phase_wan22_step2_vs_legacy_lora_native_eval_20260730/status/overall.status`;
`complete` may be written only after the builder succeeds.

These are scope controls, not results or conclusions. The legacy benchmark and
its ground-truth clips may themselves contain clone-padded tails. The same
integer seed at 512x384 and 832x480 is only a paired seed label because the
latent tensor shapes differ. This comparison bundles a recipe/checkpoint
change, including grouping, dataset size and distribution, optimization
exposure, padding, and spatial canvas; it does not causally isolate resolution
or any other individual factor.

### Step-2 post-training visual audit conclusion

The completed native-resolution report was reviewed temporally for all 20
conditions (10 train and 10 held-out) and all three seed offsets. The primary
comparison was final Step-2 `step-816` against legacy rank-128 epoch-1
`step-1170`. On the 30 held-out condition/seed pairs, the subjective holistic
tally was 19 Step-2 wins, 7 ties, and 4 legacy wins. An independent review of
the 30 train pairs found 16 Step-2 wins, 5 ties, and 9 legacy wins after action
completion was weighted above clean but static geometry.

The Step-2 package is a moderate visual-stability improvement, not a
demonstrated physical-consistency or task-completion improvement. It usually
preserves the viewpoint, bench layout, object identities, and hand/tool
geometry longer, and it has fewer catastrophic late-frame mutations,
duplicated pipettes, or scene collapses. Some clips also look cleaner at native
display size. However, tool-tip contact, grip correctness, ordered state
transitions, and completion of compound prompts remain unreliable. Long prompts
often reduce to repeated pipetting or an early pose followed by a hold. Several
simple prompts are clearer in the legacy model because it visibly performs the
requested reach or insertion while Step-2 barely moves.

The conservative-motion failure is systematic rather than anecdotal in the
train subset: Step-2 had lower mean frame motion in 29 of 30 paired clips and
higher first-to-last-frame similarity in 30 of 30. These diagnostics are not
quality metrics by themselves, but together with temporal inspection they show
that Step-2 often obtains a realism advantage by staying closer to frame zero.
Therefore, still-frame cleanliness or generic temporal stability must not be
used as a proxy for atomic-action correctness.

The nominal 832x480 output also overstates the useful spatial increase in this
evaluation. `fit-black` reserves 96 black pixels on each side, leaving a
640x480 active lab image. Thus 23.1% of the output width is pillar area and the
active image contains 1.56x, not 2.03x, as many pixels as the 512x384 legacy
image. Review found no consistent task-relevant gain at the pipette-tip,
contact, or container-state level large enough to change the action judgments.
This report consequently does not establish that higher resolution itself
helped, nor does it isolate the effect of removing clone-padded tails.

Use Step-2 as the cleaner SFT candidate entering reward qualification, while
retaining the legacy checkpoint as an action-motion control. Step 3 must
explicitly reward required motion, contact timing, ordered action completion,
and before/after state change so a static or repetitive clip cannot score well
merely for stable appearance. Before attributing any gain to resolution or
no-padding data, run matched ablations with a common active canvas, conditioning
policy, sample exposure, and evaluation set.

### Step-2b: v5 at 512x384 with a clip-length curriculum

This follow-up is approved to address two observed Step-2 failure modes: the
832x480 run permanently spent 23.1% of its canvas on black pillars, and it
often obtained cleaner geometry by under-executing the requested action. It
uses the old 512x384 spatial setting without restoring clone-padded tails, then
introduces longer clips cumulatively. Because resolution and training order
both change, this is intentionally a new candidate recipe, not a causal
resolution-only ablation.

The source plan remains v5 exact-PTS data: 5,465 clips (4,895 train and 570
test), 778,529 real frames, 16 FPS, 81-333 observed frames under an explicit
337-frame loader ceiling, every count `4n+1`, and zero temporal padding. The
approved profile is
`data/finebio_atomic_phase_wan22_step2_nopad_16fps_512x384_v5/approved_extraction_profile_exactpts_512x384_337f_v1.json`.
Materialize it freshly at
`/workspace/yifu/data/finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1`;
do not resize the completed 832x480 artifacts and do not modify either prior
dataset. Four clip processes may materialize in parallel, but the pinned
extractor must still perform its canonical plan-order verification and write
`FULL_EXTRACTION.json`. The finalizer must then rehash every MP4 and PNG and
commit `TRAINING_HANDOFF.json` before curriculum metadata or training is
allowed.

Use three cumulative stages independently for each Wan2.2 noise expert:

| Stage | Eligible real frames | Train rows | Test rows | Six-GPU steps | Sampler padding |
|---|---:|---:|---:|---:|---:|
| S1 | 81-121 (5.0-7.5 s) | 1,549 | 160 | 259 | 5 rows |
| S2 | 81-161 (5.0-10.0 s) | 3,818 | 438 | 637 | 4 rows |
| S3 | 81-337 (observed max 333) | 4,895 | 570 | 816 | 1 row |

The 121-frame first boundary is preferred to 113 frames because it still
starts below the ten-second target while covering 1,549 rather than 1,224
training rows and 192 rather than 189 atomic labels. The five sampler padding
slots are only 0.32% of S1 and remain explicit in the epoch ledger. Across the
three stages, each expert performs 1,712 optimizer steps over 10,262 real row
exposures and 1,345,950 real frame exposures. Clips through 121 frames receive
three passes, 125-161-frame clips receive two, and clips from 165 frames upward
receive one. This increased exposure is part of the curriculum and means the
run is not a one-epoch exposure-matched control.

Build immutable cumulative views under
`curriculum_length_121_161_337_v1` with
`build_finebio_atomic_phase_wan22_length_curriculum.py`. Preserve the finalized
CSV columns and row order, bind every file hash in `CURRICULUM_MANIFEST.json`,
and keep media in place rather than copying it. Use one fixed source-disjoint
48-row held-out health set at every stage: 12 clips through 121 frames, 18 from
125-161, and 18 from 165 upward. It is an epoch-end NaN/divergence check, not a
checkpoint-selection score.

Train high noise through S1, S2, and S3, then do the same independently for low
noise. At S2 and S3, load only the prior stage's LoRA weights. Do not use an
exact training-state resume across stages: the metadata fingerprint and sampler
contract change, so AdamW and the constant scheduler restart intentionally.
Exact v2 resume remains valid inside one stage with the same metadata, six
GPUs, workers 0, seeds, and memory policy. Keep rank/alpha 128, dropout 0,
targets `q,k,v,o,ffn.0,ffn.2`, learning rate `1e-4`, weight decay `0.01`, batch
1 per GPU, accumulation 1, global batch 6, and train/data seeds 17. Frame
bucketing stays enabled, and `NUM_FRAMES=337` remains unchanged in all stages;
curriculum thresholds filter metadata and never truncate video.

Before production, run two-step six-GPU probes at the S1, S2, and S3 maxima.
Use no gradient checkpointing for S1/S2 only if it completes with at least 10
GiB sampled headroom on every GPU. Probe S3 with gradient checkpointing and no
activation offload; retain adaptive activation-checkpoint CPU offload from 297
frames only if the plain-checkpointed tail lacks that margin. Model and
optimizer CPU offload remain disabled. Record probe telemetry and feed the
selected per-stage flags into the production launcher rather than choosing them
by assumption.

Retain paired high/low checkpoints from all three stages. Evaluate S1, S2, and
S3 with the same official 512x384 sampler conditions and three seeds, measuring
required motion, ordered action coverage, contact/state transitions, freezing,
and geometry. Never mix high and low experts from different curriculum stages.
Compare the selected pair against both the 832x480 Step-2 checkpoint and the
legacy padded 512x384 LoRA; do not assume S3 wins merely because it is last.

Execution began at `2026-07-31T04:04:40Z` through
`run_finebio_atomic_phase_wan22_v5_512_curriculum_pipeline.sh` as detached PID
`1246303`. The fail-closed pipeline status is
`/workspace/yifu/job_logs/finebio_v5_512_curriculum_20260731/PIPELINE_STATUS`;
its log and immutable provenance are in the same directory. The production
checkpoint root is
`models/train/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_v1_20260731`,
and the corresponding run root is under `outputs/` with the same basename.
At launch, extraction had 2,253/5,465 committed receipts; this is an execution
record, not a completion claim.

The original pipeline later completed all 5,465 clips, the independent media
rehash, finalized handoff, curriculum build, and memory probes, then failed at
`2026-07-31T05:06:14Z` before creating any production output. The probe selected
gradient checkpointing without CPU offload for every stage; worst sampled
headroom was 77,582 MiB at S1, 71,613 MiB at S2, and 46,694 MiB at S3. The
launcher incorrectly expanded an explicitly empty S3 offload cutoff with
`${VAR:-297}`, producing the invalid combination offload-disabled/cutoff-297.
The corrected launcher uses `${VAR-297}`, so 297 remains a conservative default
only when the variable is truly unset. A second full-media rehash and the real
six-stage dry run both passed after this change.

Production continuation began at `2026-07-31T05:25:19Z` through
`continue_finebio_atomic_phase_wan22_v5_512_curriculum_after_probe.sh` as
detached PID `3581268`. It starts strictly after the successful probe boundary,
does not repeat extraction, finalization, or probes, and preserves the original
failure artifacts. Its live status, log, and provenance are under
`/workspace/yifu/job_logs/finebio_v5_512_curriculum_20260731/recovery_after_probe_v1`.
That wrapper's contract reserves `RECOVERY_COMPLETED` as its end-to-end success
marker. The wrapper later failed during low-S3 checkpoint serialization and its
marker correctly remains absent. The separately approved exact resume from the
complete step-500 same-stage state is recorded under
`/workspace/yifu/job_logs/finebio_v5_512_curriculum_20260731/resume_low_s3_from_step500_v1`.
That direct resume may be counted complete only when low-S3 `COMPLETED` and its
checkpoint hashes validate, `RESUME_STATUS` records `COMPLETED` from step 500
through final step 816, and the direct-resume `RESUME_COMPLETED` marker exists.

#### Step-2b execution ledger through 2026-07-31T21:49:32Z

This ledger is the authoritative current state and supersedes earlier live-status
sentences, including the pre-training handoff statement that no replacement SFT
existed yet.

- The fresh 512x384 v5 extraction completed all 5,465 clips with four parallel
  clip workers. Canonical plan-order verification, an independent full-media
  rehash, `FULL_EXTRACTION.json`, `TRAINING_HANDOFF.json`, immutable curriculum
  views, and all three six-GPU probes passed. The split is 4,895 train and 570
  test clips, with real 4n+1 frame counts and no clone-padded frames.
- The selected policy is gradient checkpointing on and activation-checkpoint CPU
  offload off for every stage. Model and optimizer CPU offload are off. Adaptive
  activation offload remains implemented as a fallback, but probe headroom made
  it unnecessary for this run.
- Per-stage counters reset. Each expert is planned for `259 + 637 + 816 = 1,712`
  sequential LoRA updates; later stages warm-load LoRA weights but restart AdamW
  and the scheduler. The high/low pair is planned for 3,424 updates.

Five stages completed and passed LoRA, rank-128, ledger, and marker validation:

| Expert/stage | Steps | Validation loss | Final LoRA SHA256 |
| --- | ---: | ---: | --- |
| high S1, <=121f | 259 | 0.043046 | `f9782d03146482decf98684035093f752557e0fd75f8544aedcac74ad677fe60` |
| high S2, <=161f | 637 | 0.038967 | `981f712346fc3a2bd20262ab158fdcbbf766329f916ca257d928d20f5bd7976e` |
| high S3, <=337f | 816 | 0.035604 | `29c9badd18bfd86bc1d1abe2993154b9ed7b849250411f38686a641637a3c961` |
| low S1, <=121f | 259 | 0.083457 | `827df45581a017a756b9111d96d547f66ab3bc0ab7b205a87f7aeff67114c45f` |
| low S2, <=161f | 637 | 0.080741 | `f969c6b87998b8491ab8e66ad23497cce483ec19e62aa4671c096e9a643e9dae` |

Low S3 did **not** complete in the first recovered attempt. It applied and logged
through step 750, then failed while serializing the scheduled
`training_state-step-750/lora.safetensors` with `Disk quota exceeded`. That
partial directory is not resumable. The last complete same-stage state is
`training_state-step-500`, whose v2 manifest binds all six rank cursors, the
optimizer/scheduler, sampler plan, metadata hash, and run contract. There is no
low-S3 `COMPLETED` marker or final LoRA, `recovery_state=FAILED`, and
`RECOVERY_COMPLETED` is absent.

Recovery must resume exactly from step 500, repeat steps 501-750, and finish
through step 816 under the same contract. Preserve the failed log/metric trace,
avoid another intermediate step-750 state, and validate the final checkpoint
before visualization. Never pair high S3 with low S2 and label it final S3.

#### Active low-S3 recovery status at 2026-08-01T02:56:00Z

The required same-stage low-S3 recovery is running from the complete
`training_state-step-500` under
`/workspace/yifu/job_logs/finebio_v5_512_curriculum_20260731/resume_low_s3_from_step500_v1`.
Its status records `resume_state=RUNNING_ATTACHED`, `resume_from_step=500`, and
`expected_final_step=816`; the trainer log confirms restoration at epoch 0,
batch 500, step 500. The latest CSV row at this evidence snapshot is step 520.
Low-S3 `COMPLETED`, this attempt's `RESUME_COMPLETED`, and the pipeline-level
`RECOVERY_COMPLETED` markers are all absent. Therefore the authoritative count
remains exactly five completed curriculum stages plus one running low-S3
recovery. The failed step-750 attempt documented above is preserved as failure
evidence and is not counted as a completed stage.

#### Completed low-S3 exact recovery at 2026-08-01T04:28:53Z

The approved direct resume restored epoch 0, batch 500, and global step 500
from the complete same-stage v2 state, including optimizer, scheduler, sampler
plan, all six per-rank cursors, and RNG state. Its first resumed optimizer
update, step 501, matched the failed trace exactly; steps 502-504 differed by
at most 0.10%, which is consistent with the documented numerical-but-not-byte-
exact resume guarantee. The original failed trace remains under
`/workspace/yifu/job_logs/finebio_v5_512_curriculum_20260731/resume_low_s3_from_step500_v1/failed_attempt_snapshot`,
and 11 redundant or corrupt nonterminal states (about 35 GiB) were moved to
`/tmp/finebio_v5_512_curriculum_state_archive_20260731` before resuming. This
archive is temporary host-local storage, not durable project evidence.

The scheduled step-750 save now succeeded as a complete 3.5 GiB format-v2
state with all six cursors and global step at 750, exact sampler and metadata
fingerprints, and the low-noise 0.358-1.0 timestep contract. Training then
finished all 816 local optimizer steps, eight fixed validation batches, and a
complete final state at step 816. The low-S3 validation loss is 0.081553.
The live `metrics.csv` intentionally retains the failed attempt's duplicate
training rows for steps 501-750; it still contains exactly 816 unique training
steps, and summaries must keep the last occurrence of a duplicated step. The
terminal NCCL process-group cleanup warning occurred after all artifacts were
committed and was non-fatal.

Low-S3 completion is committed under
`models/train/finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_length_curriculum_v1_20260731/low_noise/stage3_le337f`.
Its rank-128, 800-key final LoRA is `step-816.safetensors` with SHA256
`007f936a5e30a5cbce3b1f0720c9a8f682414174d3345519aaf580b2405a672c`.
The `final.safetensors` symlink, hash sidecar, `COMPLETED` marker, epoch ledger,
and `training_state-step-816` all validate. The direct-resume status records
`COMPLETED` from step 500 through final step 816, and its empty
`RESUME_COMPLETED` marker was committed at `2026-08-01T04:28:53Z`.

All six curriculum stages are now complete: high and low S1/S2/S3, totaling
1,712 sequential updates per expert and 3,424 across the pair. Gradient
checkpointing remained enabled; activation-checkpoint CPU offload, model CPU
offload, and optimizer CPU offload remained disabled, matching the accepted
six-GPU probe policy.

The frozen visualization protocol is implemented by
`run_finebio_atomic_phase_wan22_step2b_curriculum_s3_native_resolution_3seed_eval.sh`
and
`build_finebio_atomic_phase_wan22_step2b_curriculum_s3_native_resolution_comparison.py`.
It will generate only 60 new curriculum-S3 clips, reuse the verified 240
historical generated clips and 20 ground-truth clips without copy/transcode,
and build a five-arm native-1:1 HTML under
`outputs/finebio_atomic_phase_wan22_step2b_curriculum_s3_vs_step2_vs_legacy_native_eval_20260801`.
The primary paired judgment is curriculum S3 versus legacy rank-128 epoch 1
at the common 512x384 latent shape; the 832x480 comparison remains a bundled
recipe comparison rather than a resolution-only ablation. No inference had
launched at this ledger commit.

#### Completed Step-2b visualization tooling at 2026-08-01T05:45:20Z

The frozen five-arm comparison is now complete under
`outputs/finebio_atomic_phase_wan22_step2b_curriculum_s3_vs_step2_vs_legacy_native_eval_20260801`.
The six-GPU inference runner started at `2026-08-01T04:42:41Z`, generated the
60 new curriculum-S3 clips, and committed `status/overall.status=complete` at
`2026-08-01T05:36:39Z`. It directly references, without copy or transcode, the
240 previously generated comparison clips and 20 ground-truth clips. The
report contains 300 generated videos and 20 ground-truth videos, with 20 clips
for every arm/seed-offset cell, no errors, and native 1:1 presentation. The
official frozen sampler remained 40 steps, CFG 3.5, boundary 0.9, shift 5,
quality 9, 16 fps, and native latent grids 30x52 or 15x26. Provenance hashes
are: `index.html`
`85b06a030eee3f46b8e98a7f705451e4a1889359391d60f3bfaaff9aeecb37ff`,
`review_manifest.json`
`a12f4a8c22a9eed3b4e0e05beb2ae250cd899d75244714e47e1b74dd09c45323`,
and `report_verification.json`
`db234708bdeea66a2daf88f6026088fddcb6927aecdafc0485edc5f36c38d0b3`.

A lossless native-pixel audit set is also complete under
`visual_audit_storyboards`: 60 PNG storyboards, each 4416x2464, covering all
300 manifest-referenced videos at five exact temporal indices. Native pixels
are never rescaled; 512x384 arms receive neutral padding to the 832x480 cell,
and intrinsic pillars in 832x480 outputs are preserved. The storyboard
manifest SHA256 is
`c75631214dc8ecb0b32aa5fec15032b904ae1b43017fab58964d71229e240b31`,
and its HTML index SHA256 is
`362c75198c52bd66f004c3921fa0c7922d69ca991c83fbdfdc0bd332068f2ac6`.
Two initial storyboard builds failed closed before writing output because the
validator incorrectly treated JSON dictionary insertion order as semantic;
the builder deliberately serializes sorted keys and already carries an
explicit `display_order`. The same bug existed once at the model map and once
at each seed's video map. Both checks now validate exact key sets and render
only through the explicit order.

Temporal triage diagnostics completed at `2026-08-01T05:45:20Z` under
`temporal_diagnostics`, covering 300 videos, 600 matched-pair rows, 20 samples,
and all five variants. The first invocation used the training virtual
environment, which lacked NumPy/OpenCV, and failed without output; the rerun
used the already-installed system NumPy 2.1.2 and OpenCV 5.0.0 and completed
without installing or changing dependencies. These frame-change, first/last
similarity, and SSIM measurements are triage signals only, not physical-
consistency or perceptual-quality conclusions.

Direct human-style visual scoring is still pending. The local image-viewing
tool failed with `bwrap: No permissions to create a new namespace`, so the
storyboards have been generated and mechanically verified but not yet viewed
by the reviewer. No subjective winner or quality conclusion is recorded from
these artifacts yet; the next action is native-pixel visual review followed by
recording the paired conclusion here.

#### Completed native-pixel visual review at 2026-08-01T06:58:16Z

The `bwrap` limitation was bypassed without modifying source media: lossless
storyboards were rendered into temporary review JPEGs, ambiguous cases were
checked with native 512x384 crops, and dense 2-4 fps strips were examined for
representative under-action, win, and catastrophic-failure cases. All 60
matched Curriculum-S3-versus-Legacy-r128-epoch-1 sheets were reviewed. The
descriptive tally is 23 curriculum wins, 18 ties, and 19 losses. Train clips
account for 13/8/9, while the held-out test split is exactly 10/10/10. Seeds
from one clip are correlated and the labeled review was not blind, so these
are audit votes rather than independent statistical samples.

The conclusion is **no robust generalization or realism win**. Curriculum S3
has a small aggregate signal on selected medium/long ordered transfers, remains
non-inferior at native 512x384 detail, and avoids two legacy whole-frame
collapses. However, its advantage disappears on held-out clips; seed variance,
pose locking, incomplete long sequences, and hand/tool/object errors remain.
Confirmed curriculum failures include a late whole-scene smear in sample
09/seed 0 and an impossible extra bare hand in sample 13/seed 0. The data fix
and length curriculum moved some failure modes but did not solve physical
consistency.

Step-2 832 is usually visibly sharper and makes small tool edges easier to
inspect, but it is not consistently more action-correct and has static and
severe geometry-failure cases of its own. Higher resolution improves
legibility more reliably than physical correctness, and the 832 arm remains a
bundled-recipe comparison rather than a resolution-only ablation.

Matched temporal triage is consistent with a small behavioral change, not a
quality proof: Curriculum versus legacy adjacent grayscale change is 0.045316
versus 0.046424, first/last absolute similarity is 0.753213 versus 0.760136,
and first/last SSIM is 0.276056 versus 0.286977. Held-out adjacent change is
effectively identical. Step-2 832 is much more conservative by these signals,
but resolution and black-pillar active area confound it.

The detailed ledger is
`outputs/finebio_atomic_phase_wan22_step2b_curriculum_s3_vs_step2_vs_legacy_native_eval_20260801/VISUAL_AUDIT_CONCLUSION.md`.
Curriculum S3 remains the provisional SFT initialization for reward
qualification because it removes the known clone-padding pathology and is
non-inferior overall, not because it has demonstrated superior generalization.
Before GRPO, candidate rewards must rank the sample-01 pose lock, sample-09
smear, sample-13 identity violation, sample-18 object ambiguity, and stronger
sample-05/10/12 trajectories correctly without rewarding motion magnitude
alone.

## Step 3: qualify rewards without training

Step 3 is deliberately staged. The first candidate is **noun-conditioned
object presence and visible simultaneous count**. It is narrower and easier
to falsify offline than a single learned 'physics' score. No contact, action
completion, state-transition, identity, or motion reward is admitted until
this counting component has passed its own qualification gate.

### Step 3A: OWLv2 object-presence and visible-count reward

#### Exact claim and non-claims

For each physical-object role named by an atomic action, ask:

1. is at least the required object category visible during the annotated
   event window; and
2. when cardinality is both observable and authorized by the conditioning or
   explicit metadata, does the generated clip contain the required number of
   simultaneously visible count units?

This component may establish category presence, missing visible objects, and
duplicate visible objects. By itself it does **not** establish that a box is
the acted-on instance, that the hand contacts it, that the action finishes,
that its state changes correctly, that an unseen object has the same identity
or appearance as the reference object, or that hidden inventory is correct.
A static clip can receive a correct count, so counting can never be the only
reward used to approve a policy-improvement experiment.
Here 'amount' means the number of simultaneously visible ontology count units,
never liquid/reagent volume, fill level, concentration, or hidden stock.

The annotation is a query source, not a count label. An atomic action supplies
the manipulated/affected noun roles and a time span, but it has no physical
instance ID or scene cardinality. Repeated annotations such as repeated
pipetting commonly refer to the same physical object and must not increment
the desired object count. Likewise, `8_channel_pipette` means one multichannel
tool and `8_tube_stripes` means one strip assembly; the digit is part of the
category name, not a request for eight detector boxes.

#### Query construction and ontology

Build one versioned query record per action occurrence and role:

```text
annotation_id, occurrence_index, role, canonical_noun, prompt_aliases,
confusable_nouns, relative_start_s, relative_end_s, count_unit, ontology_version
```

Use both manipulated and affected roles after removing `none`, left/right
hands, and non-physical placeholders. Preserve every occurrence and its event
window in the audit log. Reuse detector results across overlapping windows,
and cap the aggregate weight of the same noun/time sample at one so repeated
actions cannot multiply identical count evidence. Do not merge away an event
that must later receive its own diagnostic. Never infer an integer target by
summing noun mentions or action repetitions.

Freeze an explicit counting ontology before looking at held-out results. Each
entry must define:

- the canonical FineBio category and fixed OWLv2 text aliases;
- hard confusers that are queried jointly, especially color/type siblings;
- the count unit (tool, tube, tip, rack, lid, strip assembly, plate, or
  machine);
- nested-object behavior, so a rack and the tubes/tips inside it remain
  separate categories rather than suppressing one another;
- whether composite states such as a tube with a spin column are one qualified
  unit, a separate category, or currently unscorable;
- minimum visible size/visibility strata for which the noun is qualified; and
- ontology and threshold versions used to produce every cached score.

Examples that must be unit-tested semantically: a rack does not imply the
count of its contents; a lid is separate from its container when FineBio
labels it separately; one 8-tube strip is one assembly; and one 8-channel
pipette is one tool.

#### Conditioning visibility and fair use of the reference clip

The conditioning image is pixel-identical to reference frame zero, but it is
not a decoded generated frame. Wan's decoded frame zero is conditioned by that
image and is **not** guaranteed to be pixel-identical. Give the conditioning
image itself no reward; generated frame zero remains scoreable for alignment,
presence, and visible count. The conditioning image may authorize camera,
background, and inventory that it actually reveals, but it cannot reveal the
identity, complete appearance, or total number of occluded/off-screen objects.

Assign every queried role a reference-side conditioning status before any
generated candidate is scored:

- `reliably_visible`: exact persistence can later be evaluated for the
  visible instance, although Step 3A still scores only category/count;
- `partial`: only the shared visible fragment is conditioned; newly revealed
  surfaces are judged by category/count, not exact appearance; or
- `absent`: no exact paired appearance target exists at frame zero, so future
  evaluation is restricted to observable category/count and later state or
  dynamics components.

Late-appearing objects are discovered across the full reference event window,
not only in frame zero. Applicability, visibility, and the count target are
decided from the reference clip and annotations before generation. Low
confidence or absence in a generated candidate must never disable its own
penalty.

Comparing generated and ground-truth clips is the primary deployment design:
run the same frozen detector/tracker on both and compare their time-varying
visible evidence. For an annotated object absent at frame zero, requiring its
eventual category and at least one action-role candidate is fair; requiring
the paired video's exact number of passive same-class objects is generally
not identifiable from the conditioning. Treat that paired total as diagnostic
unless the conditioning image, protocol, or other explicit metadata authorizes
the cardinality. Reference crops may be used in OWLv2 image-guided mode as an
auxiliary proposal or diagnostic, but never as the sole detector for an
object whose exact future appearance was not provided to the generator.

#### Reference target semantics

For each category and time sample, define the target as one of:

- `two_sided_count`: missing and extra visible units are scoreable because
  cardinality is visible in the conditioning image or stated explicitly, the
  reference view is sufficiently observable, and the noun/size stratum has
  passed two-sided count qualification;
- `lower_bound`: reference evidence supports at least a count, but occlusion,
  cropping, annotation sparsity, or unconditioned inventory makes extra units
  ambiguous;
- `paired_diagnostic`: the paired future video supplies a useful count
  comparison but not a cardinality the model could infer from its condition;
  or
- `unscorable`: the category/size/visibility stratum has not qualified.

Represent the reference target by a visible-count band `[ell_c(t), u_c(t)]`
and an applicability/observability weight `v_c(t)`. Reserve the term 'exact
count' for manually exhaustive frames. At runtime, OWLv2 produces a qualified
estimated band, not ground truth: high-precision detections establish a lower
bound, but do not automatically establish that no additional instance was
missed. For a lower bound, only `ell_c(t)` is active; the upper-bound/duplicate
term is marked not applicable. Keep paired diagnostics out of the normative
reward initially. For unscorable cases, exclude the term and log it.
Applicability is shared by all candidates for a condition, so a candidate
cannot improve its score by making detection difficult.

Do not turn the singular grammar of an action label into `ell = u = 1` for
the whole scene. A singular noun only justifies category presence or, after a
future association component is qualified, one active-role instance. The
two-sided total visible count requires conditioning/protocol authority plus
qualified reference evidence; it never comes from noun grammar alone.

Cache the conditioning-image count as the common baseline `n_cond,0`. Compare
absolute generated counts, generated-frame-zero alignment, and the two
trajectories `Delta n_ref(t) = n_ref(t) - n_cond,0` and
`Delta n_gen(t) = n_gen(t) - n_cond,0`. This exposes entry/exit errors without
pretending that decoded generated frame zero is copied. It does not assume
that the correct action changes count; persistence at the same count may be
correct.

#### Frozen OWLv2 detector and temporal counter

Use `google/owlv2-large-patch14-ensemble` as the primary frozen detector and
`google/owlv2-base-patch16-ensemble` only as a throughput/robustness ablation.
OWLv2 is chosen for open-vocabulary text queries and zero-shot use; this plan
does not fine-tune it on FineBio. Query wording is a calibrated part of the
frozen ontology because OWLv2 scores can change materially with prompt choice
and out-of-domain confidence is not guaranteed to be calibrated.

The detection path is:

1. Branch on the recorded output profile. For an 832x480 pillar video, crop
   columns `[96:736]` and operate on its 640x480 active image. For a 512x384
   video, retain the full canvas. Use one locked aspect-preserving OWLv2 input
   policy and report the two source-resolution profiles separately.
2. Sample an initial 4 fps grid plus exact event boundaries and midpoints.
   Nouns whose relevant visibility is shorter than this grid can only qualify
   after a denser-sampling ablation.
3. Query the selected noun aliases and hard confusers together. Use fixed
   alias aggregation; never add alias box counts.
4. Run a full-active-canvas pass. Test an overlapping-tile pass for small
   objects, remap tiled boxes to canvas coordinates, and merge cross-tile
   duplicates.
5. Apply class-aware, cross-alias NMS. Preserve legitimate nested detections
   such as a rack and its tubes by following the ontology rather than using
   class-agnostic suppression.
6. Associate boxes over time using IoU, center displacement, scale change,
   and, if needed, a fixed appearance embedding. Start tracks at a high
   threshold, allow a lower continuation threshold, bridge only short
   qualified gaps, and reject isolated one-frame detections.
7. Count simultaneous persistent tracks in each frame.

The count is never the number of raw boxes, the sum over prompt aliases, the
sum over sampled frames, or the number of unique track IDs ever created in
the event window. Detector confidence, box area, and objectness are
uncertainty/routing diagnostics, not positive reward terms; otherwise the
generator can optimize detector confidence instead of object correctness.

SAM3 is not required for the Step-3A gate. It may later replace or augment the
simple temporal association stage when a text-prompted video tracker is
available and independently qualified. Its masks must not silently redefine
the OWLv2 count unit or rescue an OWLv2 noun that failed the detector audit.

#### Event windows and temporal comparison

For action `i` with annotated reference interval `[s_i, e_i]`, use the
auditable context window:

```text
delta_i = max(0.5 seconds, 0.25 * (e_i - s_i))
W_i = [max(0, s_i - delta_i), min(T, e_i + delta_i)]
```

The current reference/generated clips have matched duration and frame count,
so freeze `phi(t) = t` in Step 3A and use only the documented context margin.
Do not optimize a time mapping from count profiles; it can align away a late
or missing object. A non-identity, bounded monotonic mapping may be supplied
only after an independent ordered-event aligner has qualified, and it must be
shared across all actions. Never search the entire generated clip separately
for each event.

Let `n_gen,c(phi(t))` be the simultaneous generated track count after this
shared mapping. Define normalized missing and extra errors:

```text
E_minus_c = sum_t v_c(t) * max(ell_c(t) - n_gen,c(phi(t)), 0)
            / sum_t v_c(t) * max(1, ell_c(t))

E_plus_c  = sum_t v_c(t) * max(n_gen,c(phi(t)) - u_c(t), 0)
            / sum_t v_c(t) * max(1, u_c(t))
```

`E_plus_c` is omitted for lower-bound targets. Keep the reward as a vector
through qualification:

- reference applicability and count band;
- generated count profile and presence coverage;
- under-count and over-count errors;
- count-change error relative to the conditioning image;
- temporal persistence and track fragmentation;
- prompt/threshold/tiling disagreement and uncertainty; and
- per-event and per-noun coverage.

Only after qualification may a scalar such as
`exp(-lambda_minus * E_minus - lambda_plus * E_plus)` be frozen. Aggregate
count evidence once per `(clip, canonical_noun, time sample)`, with overlapping
event weights capped at one. Retain per-event diagnostics, then macro-average
over nouns and clips and report a lower-tail statistic. This prevents repeated
micro-actions and frequent/high-count microtubes from dominating rare
categories, while keeping catastrophic missed events visible.

#### Existing FineBio oracle and split discipline

Use the released FineBio FPV COCO annotations at
`/workspace/shilong/data/finebio/coco_annotations/finebio_coco_annotations/v1_all_fpv.json`
as the primary detector/count oracle. Locally this contains 1,346 annotated
FPV frames, 49,160 boxes, and 35 detector categories: two hands and 33
physical categories, of which 30 physical categories occur in v5 actions.
Its left/right triplets map verbs and, where a nonnegative annotation ID is
available, manipulated/affected roles to boxes. Exclude and log `-1` links;
they occur even for some nonempty roles. Available links permit separate
reporting of total visible count and acted-on ground-truth-box recall. The
latter is a diagnostic only in Step 3A; assigning a generated box to the
active role remains deferred.

These COCO frames are sparse and have no cross-frame instance IDs or explicit
occlusion field. They qualify per-frame presence/count and available active-box
recall; they cannot directly ground-truth dense event-window count bands, track
persistence, fragmentation, or ID duplication. High-precision detections on a
runtime reference clip therefore provide a lower bound by default. Enable a
two-sided estimated band only for a prequalified noun/size stratum that also
passes a locked reference-consistency test. Hand-label a small dense temporal
subset for tracking metrics and runtime-band validation.

The official FineBio results are a warning against assuming that released
detectors are reward-ready. The paper reports strong aggregate detection but
very weak small-object AP (for example, DINO detector AP 56.1 versus
AP-small 12.6). Here DINO is the DETR-family detector, not DINOv2. Tips and
microtubes at 640x480 are often only a few tens of pixels or less, so exact
counting of these classes is a stress case, not the default MVP.

The COCO split must not be used verbatim. Regroup every annotated frame by the
v5 `source_video_id`: tune on v5-train sources, form a source-video-grouped
validation subset inside v5 train, freeze ontology/prompts/thresholds/NMS/
tiling/tracking, and only then inspect v5-test sources. Prove the exact
source-frame/PTS mapping before using a box as a temporal oracle; an
approximate timestamp match is not sufficient.

Evaluate the oracle after each exact 1920x1440-to-candidate transform: resize
images and boxes to 640x480 for the 832 active-canvas profile and to 512x384
for the full-canvas profile. If reconstructing 832x480 video, verify the
96-pixel pillars and crop them before OWLv2. Original-resolution detector
numbers are not evidence that either reward input profile is qualified.

#### Qualification without generator training

No SFT, detector fine-tuning, Best-of-N, or GRPO run is needed for this gate.
Perform the following locked offline evaluation.

**A. Annotation and transform audit**

- prove noun/role/time-span extraction and exact frame/PTS joins;
- hand-check repeated-action cases, numeric category names, nested objects,
  composite categories, partial objects, border crops, and late entry;
- verify reference applicability is fixed before generated clips are read;
- verify that the conditioning image makes no direct reward contribution
  while decoded generated frame zero remains independently scoreable; and
- verify that all candidates for a prompt use identical query records and
  event windows.

**B. Detector/count audit on real FineBio boxes**

Report per noun, count unit, visible-size bin, geometrically derived border
status, and manually labeled conditioning-visibility/occlusion stratum:

- category-presence precision, recall, and F1;
- exact simultaneous-count accuracy, count MAE, and under/over-count rates;
- recall of the manipulated/affected ground-truth box;
- on the dense temporal subset only, false persistent tracks, fragmentation,
  and ID duplication; and
- sensitivity to prompt aliases, threshold, NMS, sampling rate, tiling,
  resize, and short-gap tracking.

Start qualification with larger, separable tools, racks, plates, and machines.
Admit tips, microtubes, and tightly packed/nested contents noun by noun only
if their deployment-resolution strata pass. Failure of one noun produces an
`unscorable` diagnostic for that noun; it must not be hidden by a global
average.

**C. Small manual audit on current generated clips**

Create a source-video-grouped, noun-stratified sheet of reference and existing
generated frames. Two reviewers manually count visible units without seeing
the automated result, record conditioning authority and occlusion, resolve
disagreements, and measure the same metrics. Include short dense sequences for
persistence and track-fragmentation truth. This checks domain shift from real
FineBio video to current Wan generations; COCO accuracy alone is insufficient.

**D. Controlled corruption suite**

Starting from real reference frames/clips and manually verified generated
clips, test:

- delete one/two objects and duplicate one/two objects;
- substitute a confusable sibling or wrong color/type;
- preserve total class count while deleting the event-relevant instance;
- one-frame pop-in, flicker, late appearance inside/outside the event window,
  and an object that persists for the wrong duration;
- split one object into two boxes, merge adjacent instances, create a
  cross-tile duplicate, and induce a track break;
- paste a static, oversized, malformed, or always-front-facing object; and
- legitimate occlusion, hand coverage, border exit/re-entry, and dense rack
  contents.

The third corruption is expected to expose a deliberate limitation: a total
count reward can pass while the wrong instance is manipulated. Record that
failure; do not expand Step 3A's claim to hide it.

Also require invariance under benign codec changes, small resize/translation,
mild lighting/color changes, and permitted temporal resampling. A reward that
reacts more strongly to these than to a real +/-1 count error is not usable.

**E. Locked acceptance gates**

Initial engineering gates must be frozen before the grouped validation run.
The following are starting proposals, not claims that OWLv2 already passes:

- each qualified real-frame stratum has at least 50 positive and 50 negative
  presence examples and 100 exhaustively counted frames;
- lower 95% confidence bounds are at least 0.90 for both presence precision
  and presence recall, and at least 0.80 for exact-count accuracy, with count
  MAE at most 0.25;
- on paired corruptions, lower 95% confidence bounds are at least 0.90 for
  both `correct > +/-1` and `+/-1 > +/-2`, and for the correct direction on
  severe missing/duplicate cases;
- the generated-domain audit has at least 30 clips, 300 sampled frames, and 20
  positive observations for each admitted noun; its lower 95% confidence
  bound for exact-count agreement with reviewer consensus is at least 0.80
  and count MAE is at most 0.25;
- at least 95% of benign transformations preserve the count decision, and
  their absolute reward drift is below 10% of the median paired +/-1 semantic
  effect;
- individually admitted strata cover at least 50% of all physical v5
  action-role occurrences under reference-fixed applicability and include at
  least eight canonical nouns before the component enters a combined reward;
  and
- ontology, prompts, thresholds, NMS, tiling, sampling, tracking, metrics, and
  confidence-interval method are locked before the v5-test report.

If calibration data make any proposal infeasible, revise and justify it before
opening grouped validation, never after seeing validation/test rankings. The
offline report must include paired bootstrap confidence intervals, macro
per-noun results, coverage over all physical action-role occurrences, excluded
strata, and worst-case examples. If a noun fails, keep it diagnostic-only or
unscorable; do not tune on the test source videos. The coverage floor prevents
a vacuous pass obtained by abstaining on every difficult noun.

#### Reward-hacking checks and provenance

A candidate count reward must reject common shortcuts: increasing OWLv2
confidence without fixing count, drawing object-like texture, holding copied
objects static, exploiting black pillars, duplicating aliases, flickering
above threshold, making one giant box, or hiding extra objects behind hands/
borders. Count correctness does not excuse freezing, wrong action order,
wrong contact, or impossible geometry; those remain explicit non-claims and
future reward components.

Cache detector outputs so every detector version is run once per decoded
clip. Log the source/video ID, annotation IDs, role and noun, ontology/query
version, model checkpoint and library revision, preprocessing geometry, frame
indices/PTS, event mapping, thresholds, NMS/tiling/tracking parameters, raw
boxes/scores/aliases, track assignments, reference bands/applicability,
component vector, exclusions, and scalar version if one is eventually used.
Do not change any of these definitions inside a comparison group.

#### Primary references for Step 3A

- FineBio paper and released-task definitions:
  <https://arxiv.org/abs/2402.00293>
- OWLv2 paper:
  <https://arxiv.org/abs/2306.09683>
- official OWLv2 Transformers interface:
  <https://huggingface.co/docs/transformers/model_doc/owlv2>
- primary frozen checkpoint model card:
  <https://huggingface.co/google/owlv2-large-patch14-ensemble>
- SAM3 paper for the deferred video-tracking ablation:
  <https://arxiv.org/abs/2511.16719>
- originating local design note:
  `/workspace/yifu/code/Reward 与 Loss 设计.pdf`

#### Step-3A decision and deferred Step-3 components

Step 3A passes only for explicitly listed noun/size/visibility strata. Its
output is a qualified count component plus a coverage mask, not a claim that
the generated manipulation is correct.

After this gate, qualify the remaining reward components independently and in
this order of dependency:

1. active manipulated/affected instance assignment;
2. ordered action/event alignment;
3. hand-tool-object tracking and contact timing;
4. expected before/after state transition;
5. identity- and occlusion-aware persistence;
6. camera-compensated local motion, non-penetration, and jerk constraints;
7. a motion floor when labels require movement; and
8. a small post-frame-zero scene-drift/general-quality component.

Each later component must be validated against real clips, blind human
rankings, and its own controlled corruptions such as freezing, reversal,
shuffling, teleportation, wrong hand/object, missing contact, wrong order, and
wrong final state. Keep the component vector visible; do not collapse it into
one opaque 'physics' scalar during qualification.

## Step 4: cheap policy-improvement tests

Generate Best-of-N samples from the selected SFT checkpoint and test whether
the qualified reward selects the same sample as human reviewers. If it cannot
select a better SFT sample, do not optimize it with GRPO. If it can, try
positive-only best-sample distillation or preference optimization first.
Passing the OWLv2 object-counting gate alone does not authorize Step 4; the
combined reward must also reject frozen, reordered, wrong-contact, and
wrong-state clips.

## Step 5: GRPO pilot, only after the gates pass

Pilot on 1-3-action, 81-frame clips with a small group size. A correct flow
GRPO implementation needs:

- group members sharing the same condition and initial latent;
- stochastic SDE rollouts with stored latent transitions and log probabilities;
- rollout-specific rewards and advantages;
- an old policy and clipped PPO probability ratio;
- nonzero KL to the selected frozen SFT checkpoint;
- continued SFT replay and absolute-quality gates;
- component logging and reward-hacking tests.

Do not implement GRPO as signed advantage times flow-matching MSE. Negative
advantages make that objective reward arbitrarily large MSE, and
ground-truth-latent flow MSE is not an on-policy trajectory likelihood.

## GRPO go/no-go criterion

Proceed only when:

1. the repaired SFT baseline is evaluated under a controlled schedule;
2. reward components reject the corruption suite;
3. reward rankings agree sufficiently with blind human rankings;
4. Best-of-N demonstrates exploitable variation in the SFT policy; and
5. compute is budgeted for full video rollout, VAE decoding, reward models, and
   reference-policy evaluation. LoRA reduces optimizer state but not those
   rollout costs.
