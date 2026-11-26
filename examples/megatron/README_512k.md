# 512K YaRN training with LLaMA-Factory and mcore_adapter

This guide covers two reference recipes that share one environment, launcher and workflow:

- **Qwen3.5-35B-A3B-Base** (MoE, one node, 8×H200): [example YAML](qwen3_5_35b_a3b_base_512k_yarn.yaml), described in the sections below.
- **Qwen3.8-27B** (dense, with MTP, three nodes, 24×H200): [example YAML](qwen3_8_27b_512k_mtp.yaml), see [Qwen3.8-27B (dense, with MTP)](#qwen38-27b-dense-with-mtp) for what differs.

Unless a section names one model, it applies to both.

## Scope and validation

The [example YAML](qwen3_5_35b_a3b_base_512k_yarn.yaml) is a sanitized single-node **8×H200** full-SFT reference using **LLaMA-Factory → mcore_adapter → Megatron-Core** (`USE_MCA=1`), not Megatron Bridge. It preserves training parameters while replacing machine paths and private dataset/run names.

Optimizer steps have been observed. This guide does **not** certify completion of the full 117-step run, HF export, 512K serving, or evaluation. The 524,288-token cutoff is a maximum, not evidence that all samples have that length or that model quality at that length is established. Preparing this guide does not modify or restart the running job.

## Observed environment

| Component | Version or baseline |
| --- | --- |
| Hardware | One node, 8×H200, approximately 141 GiB device memory per GPU |
| LLaMA-Factory | `0.9.5.dev0`, baseline `ecbc2bb3`, plus local changes below |
| mcore_adapter | `0.10.0.dev0`, vendored in-tree at `src/mcore_adapter` from ROLL commit `192b1a01`, plus local changes below |
| Megatron-Core | `0.18.2` |
| PyTorch | `2.10.0+cu128` |
| Transformers | `5.6.0` |
| Transformer Engine | `2.18.0` |
| cuDNN | `9.26.0.51`, installed over the `9.10.2.21` the torch wheel pins; 9.10 fused attention is wrong in THD (packed) layout for head_dim 256 |

The bundled [constraints](512k/constraints.txt) pin the observed installed Python package versions; local editable packages and private data-processing tools are excluded. The adapter source is pinned separately below. This does not lock OS packages, drivers, or compiler build dependencies. Use Linux x86-64, Python 3.12, a CUDA 12.8 toolkit (observed nvcc 12.8.93), and a CUDA-12.8-compatible NVIDIA driver. Host RAM must accommodate optimizer offload and saving; a minimum has not been established here. Do not assume this fits smaller GPUs.

## Local extension checklist

The LLaMA-Factory `workflow.py` integration is included in this branch. The adapter is vendored in-tree at `src/mcore_adapter` (Apache-2.0, from `alibaba/ROLL` commit `192b1a01ea61c113b2deb543f7b115783038dff8`); the commit history of that directory records the pristine upstream import followed by the local changes below, so no separate patch bundle or checkout is needed.

| Location | Relevant local changes |
| --- | --- |
| LLaMA-Factory: `src/llamafactory/train/mca/workflow.py` | Avoid cutoff-length padding with EP and variable sequence lengths; align optional loss weights; consult the adapter final-save benchmark flag. |
| Adapter: `src/mcore_adapter/training_args.py` | Precision-aware optimizer, cache release, epoch-padding and benchmark flags; explicit FP32 accumulation control. |
| Adapter: `src/mcore_adapter/trainer/trainer.py` | Forward optimizer settings; release unused CUDA cache before final gradient synchronization; pad epochs to full steps; terminate/recreate epoch iterators; optional loss weights. |
| Adapter: `src/mcore_adapter/models/qwen3_5/config_qwen3_5.py` | Define the mRoPE/YaRN fields used by the YAML. |
| Adapter: `src/mcore_adapter/models/qwen3_5/modeling_qwen3_5.py` | Wire YaRN into rotary embeddings and the local long-sequence output path. |
| Adapter: `src/mcore_adapter/models/qwen3_vl/rope_utils.py` | Local YaRN frequency interpolation and rotary scaling. |
| Adapter: `src/mcore_adapter/models/model_factory.py` | TP-aware fused cross entropy and checkpointed chunked vocabulary-parallel output processing to limit peak logits memory. |
| Adapter: `src/mcore_adapter/models/converter/model_converter.py` | Ignore auxiliary MTP weights when MTP training is disabled. |
| Adapter: `src/mcore_adapter/models/sequence_packing_mixin.py`, `trainer.py`, `models/qwen3_5/modeling_qwen3_5.py` | Flat THD layout for `neat_packing` with context parallelism, `LF_PACK_SUBSEQ_ALIGN` boundary alignment, mRoPE position alignment for packed rows. |
| Adapter: `src/mcore_adapter/trainer/trainer.py` | `EpochShuffledSampler`: seeded per-epoch permutation with exact global-step drop_last across data-parallel ranks, enabled by `MCA_EPOCH_SHUFFLE_SEED`. |
| Adapter: `src/mcore_adapter/patcher.py` | MTP fixes for Megatron-Core 0.18.2. `patch_mtp_checkpointed_forward`: under `recompute_granularity: full`, `MultiTokenPredictionLayer.forward` passes `padding_mask` to `_checkpointed_forward`, which does not accept it; it is dropped for dense models and rejected for MoE (where routing needs it). `patch_mtp_chunked_loss`: compute MTP logits and cross entropy through the model's chunked vocabulary-parallel output processor instead of materializing full `[s, b, V/TP]` MTP logits (about 30 GiB FP32 per rank at 256K with CP2/TP4). |
| Adapter: `src/mcore_adapter/trainer/trainer.py` | Apply both MTP patches before `initialize_megatron`; with sequence packing, keep the packed rows' (m)RoPE `position_ids` instead of overwriting them for MTP. |
| Adapter: `src/mcore_adapter/trainer/trainer.py` | Scale the per-token loss by `cp_size` under context parallelism: every CP rank reports the CP-summed token count and Megatron divides gradients by the DP×CP-reduced count, so without the factor gradients were `1/cp_size` of the correct value (reported `grad_norm` halved at CP2). |

The bundle preserves the reference implementation, including optional loss weighting and benchmark instrumentation, and adds the Qwen3.6 MTP loading guard. Optional features need not be enabled for this YAML. It does not include unrelated HF RoPE/Liger edits, private datasets, or other experimental configurations.

## Data and schedule

1. Replace `model_name_or_path` with your base HF model directory.
2. Follow the [dataset format guide](../../data/README.md). Register `long_context_sft` in `dataset_info.json` inside the chosen `dataset_dir`. Data and registration files are not bundled.
3. Perform any benchmark-repository exclusion during data preparation. This YAML does not perform contamination filtering.
4. Choose a fresh `output_dir`, never an active run's directory. Relative paths resolve from the launch directory.

The `qwen3_6` template matches the reference run rather than being inferred from the model name. Verify compatibility with your prompt and supervision format. `packing: false` and `variable_seq_lengths: true` retain variable lengths with a 524,288-token cap.

For **2,481 samples** and effective batch **64**, the local padding sampler gives `ceil(2481 / 64) = 39` steps per epoch: **117 steps represent three padded epochs**. Each epoch has 2,496 sample slots, repeating 15 samples with rotating padding. This is not exactly three unpadded passes.

The YAML retains `max_steps: 117` and `lr_scheduler_kwargs.lr_decay_steps: 117`. Recompute both for different data or batch sizes; 117 is not a generic three-epoch setting. In this exact topology, effective batch is `1 × 64 × 1` (microbatch × accumulation × data parallel size). EP is not an additional independent multiplier on top of TP × PP × CP.

## Training settings

- TP2 / PP2 / CP2 / EP4 / ETP1, sequence parallelism, full activation recomputation.
- BF16 forward/backward and FP32 gradient accumulation/all-reduce buffers. This is not FP8 training, regardless of the trajectory generator's precision.
- Distributed precision-aware optimizer with 75% CPU offload; parameter-gather and gradient-reduce overlap disabled.
- mRoPE with YaRN factor 2, original length 262,144 and maximum length 524,288; these adapter-specific fields require the changes listed above.
- `fine_grained_activation_offloading: false`: the retained `offload_modules` list does not enable activation offload. Optimizer offload is separate.

## Install into a separate environment

Use a fresh checkout of the private `LegoX/LLaMA-Factory` repository on `conghao/feature`, not an upstream public checkout. Install system prerequisites first: conda, Git, a C++ compiler/build tools, and CUDA 12.8 with `nvcc`. Network access to GitHub, PyPI, and the PyTorch wheel index is required. CUDA extensions may compile from source; allow disk space and time for compilation.

From this repository root:

```bash
export CUDA_HOME=/path/to/cuda-12.8
bash examples/megatron/512k/install.sh /work/envs/lf
```

The target path must be absolute and must not already exist. The script creates a conda env, installs the pinned PyTorch CUDA 12.8 build and runtime dependencies, installs this repository (which ships `mcore_adapter`) in editable mode, overrides cuDNN to 9.26.0.51, and runs `pip check` (the only expected complaint is the cuDNN pin of the torch wheel). It does not start training. It deliberately refuses to update an existing environment. If installation fails, inspect the error rather than rerunning against an active environment. The old generic Megatron Dockerfile targets different versions and is not this recipe.

On the shared cluster the prepared env is `miniconda/envs/lf`; `source examples/megatron/512k/activate_shared.sh` exports the same variables `run.sh` sets.

## Prepare data and launch

The earlier data section describes how to register your own dataset. For example, an Alpaca-format JSON array of records with `instruction`, `input`, and `output` can be registered inside the selected dataset directory with:

```json
{
  "long_context_sft": {
    "file_name": "train.json",
    "formatting": "alpaca",
    "columns": {"prompt": "instruction", "query": "input", "response": "output"}
  }
}
```

This is a schema example, not the private reference dataset. Use the actual matching data format and benchmark filtering for your experiment. Copy the supplied YAML to a new file, replace its model/data paths, and set a fresh output directory; retain the reference parameters when reproducing that run. For a one-step acceptance run on free GPUs, use a separate config with `max_steps: 1`, `lr_scheduler_kwargs: {lr_decay_steps: 1}`, and a new output directory. Use representative long samples; a short synthetic sample does not validate 512K memory behavior.

Once all eight GPUs are available, launch from the repository root:

```bash
bash examples/megatron/512k/run.sh /work/envs/lf /work/configs/train-512k.yaml
```

Multi-node: export `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT` (and the NCCL interface variables for the fabric) on every node and run the same command on each; the launcher passes them to torchrun.

The launcher checks pinned core versions, in-tree source identity, all training/model YAML fields, local model/data registration, and that the output directory is new. It sets `USE_MCA=1`, eight processes, the intended source paths, packaged NVIDIA library paths, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` as in the reference environment. Then it replaces itself with the foreground training CLI, which converts the final native checkpoint after the training workers exit successfully. The preflight deliberately hides GPUs only in its own child process and never loads model weights; training retains all eight GPUs.

In tmux, run in the foreground of the designated pane with stdout/stderr attached. Do not add `tee`, output redirection, or background launchers. Persist output separately with tmux-native pane capture if needed.

The reference job also supplied `PYTHONWARNINGS=ignore::UserWarning` and `TORCH_CPP_LOG_LEVEL=ERROR` to reduce known warning noise. They are omitted here so diagnostic warnings remain visible. A one-time Dynamo recompilation/fallback warning is not itself evidence of failure. The first step log may be delayed by compilation and 64 accumulated microbatches; inspect actual exceptions and progress before intervening.

## Verification boundary

The bundle is checked by reconstructing separate clean source checkouts, applying the packaged patch, comparing the original six patched files byte-for-byte with the reference implementation, and running CPU tests and a CPU-only import/config preflight. The reference installed environment also passes `pip check`; installed Megatron-Core, Transformer Engine Torch, FLA, and FLA Core Python sources were checked against their distribution RECORD hashes without finding additional local edits.

The CPU regression tests cover the bundle hashes, label/loss-weight shifting, EP/variable-length padding, and the epoch-padding sampler:

```bash
CUDA_VISIBLE_DEVICES='' /work/envs/lf/bin/python -B -m unittest discover -s tests/train -p test_mca_512k_bundle.py -v
```

These checks use existing installed dependencies with clean **source** checkouts. A fresh package installation/build and an isolated eight-GPU optimizer step have not been executed as part of packaging, because the training environment and GPUs must remain untouched. The files needed to reconstruct the implementation are now included; this is not a claim that a fresh-machine GPU acceptance test or the complete training/export/evaluation chain has passed.

## Saving and later export

`save_strategy: "no"` disables periodic checkpoints. The local workflow still calls final `trainer.save_model()` unless `benchmark_skip_final_save` is enabled; this example leaves its patched default at `false`. `save_only_model: true`, `save_hf_model: false`, and `ckpt_format: torch_dist` select final MCore model output, not HF weights or a full optimizer-resumable checkpoint. Logs and trainer metadata may still be written.

There are no intermediate checkpoints or optimizer state for an exact interrupted-run resume. Verify all final model shards and metadata before conversion. The training CLI now automatically converts the final native checkpoint with the existing `scripts/megatron_merge.py`, using `export_dir` or `output_dir + "-hf"`. It preserves the trained MRoPE/YaRN fields and validates the exported tokenizer, chat template and weight shards. Direct HF saving and skipped final saves do not trigger a second conversion.

## Qwen3.8-27B (dense, with MTP)

The [example YAML](qwen3_8_27b_512k_mtp.yaml) is sanitized from a three-node **24×H200** full-SFT run of Qwen3.8-27B at 512K. Training parameters are kept; model, data and output paths, the dataset name and the three step values are placeholders. Environment, installation, data registration, launch and export are the same as above. The YAML has not been re-run as a file; it matches the reference run's configuration.

What differs from the Qwen3.5 recipe:

- **Topology:** TP4 / PP1 / CP2, sequence parallelism, no expert parallelism (dense model). Data parallel size is 24 / (4 × 2) = 3, so the global batch is `1 × 16 × 3 = 48` rows per optimizer step. No optimizer CPU offload.
- **Packing:** `packing: true` with `neat_packing: true` and `cutoff_len: 524288`. A training row is a packed row of up to 524,288 tokens, and samples in one row do not attend to each other.
- **MTP:** `mtp_num_layers: 1` and `additional_configs.mtp_loss_scaling_factor: 0.1`. This needs the two MTP changes in the checklist above (`patcher.py`, `trainer.py`); without them, full recomputation fails in the MTP layer and the MTP loss materializes full-vocabulary logits.
- **Positions:** mRoPE with YaRN factor 2 over the native 262,144 positions, the same fields as the Qwen3.5 recipe.
- **Template:** `qwen3_6`, as in the reference run (not the `qwen3_8` template on `main`).
- **Hardware:** three nodes of 8×H200. Export `NNODES=3`, `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT` on every node and run the same `run.sh` command on each.

### Steps

`max_steps`, `warmup_steps` and `lr_scheduler_kwargs.lr_decay_steps` are `SET_ME` and must be computed from your data. The count is in **packed rows**, not samples: with packing, several samples share one row, so the number of rows is known only after preprocessing (for example the training dataset length the trainer reports at start, or the length of the dataset saved under `tokenized_path`).

```text
steps_per_epoch = ceil(packed_rows / 48)        # padding sampler, as in "Data and schedule"
max_steps       = epochs × steps_per_epoch
lr_decay_steps  = max_steps
warmup_steps    ≈ 10% of max_steps
```

The reference run trained 8 epochs at 23 steps per epoch: `max_steps: 184`, `warmup_steps: 18`. Recompute for any other data, epoch count or node count; if the number of GPUs changes, the data parallel size and therefore the global batch change too.

## Sharing safely

The example uses generic paths and dataset/run names without credentials, data, checkpoints, environment dumps, or private conversion metadata. Review the intended diff before committing; do not stage the entire working tree. Exclude active run configs, unrelated experiments, generated dependencies, logs, and model outputs. The intentionally included workflow source and adapter patch are the implementation required by this recipe.
