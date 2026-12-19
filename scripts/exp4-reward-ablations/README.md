# Experiment 4: reward ablations and GFlow fine-tuning

This experiment compares continued supervised fine-tuning with GFlowNet
fine-tuning of TIGER and GPT-2 initial models from
[experiment 2](../exp2-tuned-params/README.md). It varies reward components and
their compositions, reward powers, GFlow objectives, and gradient calibration.
Depending on the entry point, candidates are obtained with a SASRec teacher or
with teacher-free random or policy sampling. The settings and data protocol
for a given run are specified by its configuration and command-line options.

The main matched control is described by
`configs/exp2-tuned-params/finetune_base_matched.json`. In the current
leave-one-out configuration the standard teacher-based grid has seven reward
compositions and 168 cells per model/dataset; it should not be assumed identical
to the global-time grid. Results should only be compared when the split,
training targets, initialization and evaluation protocol agree.

Current GPT-2 data preparation and batching are recorded in the `gpt2` sections
of [`dataset_amazon.yaml`](../../configs/exp4-reward_ablation/dataset_amazon.yaml),
[`dataset_amazon_2023.yaml`](../../configs/exp4-reward_ablation/dataset_amazon_2023.yaml)
and [`dataset_yambda.yaml`](../../configs/exp4-reward_ablation/dataset_yambda.yaml).
[`trainer_gpt2.yaml`](../../configs/exp4-reward_ablation/trainer_gpt2.yaml)
records the optimizer, stopping rules and dataset-specific trainer overrides.
These describe the current matched launchers, including Yambda 50M trial 36
and Yambda 500M trial 4 sampled50. Runtime defaults still come from the shared
JSON protocol and CLI options; `resolved_config.json` is authoritative for
each completed/resumed run, including earlier batch settings and OOM backoff.

## Entry points and protocols

| Purpose | Scripts or guide |
| --- | --- |
| TIGER matched and teacher-free runs | `gflow_finetune_tiger_matched.py`, `gflow_finetune_tiger_teacherfree.py` |
| GPT-2 Amazon matched and teacher-free runs | `gflow_finetune_gpt2_amazon_fullhist.py`, `gflow_finetune_gpt2_amazon_teacherfree.py` |
| GPT-2 Yambda | `gflow_finetune_gpt2_yambda.py`; [Yambda guide](GPT2_YAMBDA.md) |
| Dense-window expansion for GPT-2 | [Dense-prefix protocol](GPT2_DENSE_PREFIX.md) |
| Batch submission | [Fine-tuning batch guide](FINETUNE_BATCH.md) |
| Start GFlow from a first SFT-only checkpoint | `gflow_finetune_tiger_from_sft.py`; [experiment 8](../exp8-from-sft/README.md) |

## Standalone Amazon reward sweep

`rewards_ablation_amazon.py` runs TIGER trajectory balance on Beauty 2014 and
Beauty 2023. It uses the Amazon parquet files from the dataset YAML, the
exp2 semantic IDs and the [initial TIGER and SASRec checkpoints](../../checkpoints/README.md).
The `sim_embed` and `sim_hier` rewards also need the content embeddings and
the matching RQ-VAE weights, respectively.

Run this short CPU check from the repository root.

```bash
python scripts/exp4-reward-ablations/rewards_ablation_amazon.py \
    --dataset beauty --rewards sasrec sasrec_x_rating --reward-degrees 1 \
    --device cpu --num-workers 0 --max-epochs 1 --max-train-batches 1 \
    --max-eval-batches 1 --batch-size 4 --eval-batch-size 8 --test-eval-batch-size 4 \
    --logz-batch-size 8 --logz-max-batches 1
```

This computes full-catalog reward sums for eight training examples, trains
only on those examples and saves `smoke_logz.pt` under the run directory.
Omit `--logz-max-batches` to compute sums for the full training split and
reuse them via `--logz-cache-dir`. The default grid covers 18 compositions
and three reward powers. Remove the training and evaluation limits for a
full experiment.
