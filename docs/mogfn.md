# Multi-objective FlowRec on Amazon Beauty 2014

The main entry point is [classic_full.py](../scripts/beauty_conditional/classic_full.py).
Run the commands below from the repository root with Python 3.11 and the pinned
[dependencies](../requirements.txt). The examples use one argument per line in
[configs/mogfn](../configs/mogfn). Choose a separate output directory for each recipe.

## Inputs

Use a prepared experiment root containing `inputs/beauty/manifest.json`, the catalog,
split files, semantic IDs, SFT checkpoints and SASRec. The loader verifies the bundle.
If you have the original experiment archive and raw data package, prepare it once with

```bash
python scripts/check_runtime_requirements.py
ROOT=artifacts/beauty
python -m scripts.mor_amazon.inputs --dataset beauty --root "$ROOT" \
    --archive "$ARCHIVE" --raw "$RAW"
```

`ARCHIVE` is the matching Git checkout with the exp2 LOO checkpoints and RQ-VAE assets.
`RAW` contains `source_manifest.json` and `bundle/`. See
[copy_sources](../scripts/mor_amazon/inputs.py) for the required layout.
The examples assume the original 22,363 users, 12,101 items and 131,413 training
examples. Data, model weights, compiled rankers and experiment results are external.

## Run a comparison

In the two-objective geometric recipe the teacher mass is proportional to
`(S^ω V^(1−ω))^τ`. S is sigmoid SASRec relevance for the history and V is
catalog novelty from training frequency. Increasing ω gives relevance more weight.
The conditional model draws an independent ω per training history. Fixed ω
trains a separate TIGER for each chosen value, with no preference input.

```bash
python -m scripts.beauty_conditional.classic_full @configs/mogfn/fixed_050.args \
    --device cpu --root "$ROOT" --output "$ROOT/smoke-fixed" --smoke

python -m scripts.beauty_conditional.classic_full @configs/mogfn/output_concat.args \
    --root "$ROOT" --output "$ROOT/concat"

python -m scripts.beauty_conditional.pareto_test --base "$ROOT" --root "$ROOT" \
    --training concat --recommendations-output "$ROOT/test-concat"
```

The smoke check uses seed 42, 64 training examples and 8 validation histories for
one epoch. Full runs default to CUDA. The Output Concat example trains DB and
Prefix CE with seeds 42, 43 and 44. To match it, run the fixed recipe without
`--smoke` for each of 0, 0.25, 0.5, 0.75 and 1, replacing `--fixed-omega=0.5`
in the example and changing the output path. Test each completed directory with
its own `--training` name and recommendation destination.

| Comparison | Examples or flags | Selection and decoding |
| --- | --- | --- |
| Geometric, linear, hierarchical | `geometric`, `linear`, `hierarchical` | Validation grid HV, beam 10, exclude seen |
| Conditioning | `encoder_thermometer`, `--injection`, `--encoding` | Same protocol unless overridden |
| Historical control | `fixed_050`, `output_concat`, `decoder_film`, `output_film`, `hypernetwork` | Validation NDCG@5 at beam 5, test beam 20, allow seen |
| MLP and reward ablations | `mlp_ablation`, `reward_pair` | Historical protocol |
| Ray, Integrated, matched geometric | `sequential_db`, `sequential_prefix_ce` | Grid HV, three auxiliary paths drawn from the target with replacement |
| SASRec logit temperature | `logit_pilot` | Split validation pilot with a held-out audit |

Use `--help` for the supported combinations. The classic curriculum draws three
negatives without replacement and includes the purchased item. The sequential
recipes reserve that item for the SFT loss. The historical examples explicitly set
`--historical-beam`. Compare methods under the same decoding and selection rules.

For conditional beam-10 sweeps, `--metrics-only-validation` skips the per-user files
at each training epoch. Keep the default for the split-validation pilot, which needs
those files for its paired audit. Use the same TIGER and conditioner sources for
training and evaluation.

Training writes `config.json`, per-seed histories, `best.pt` and `summary.json`.
Final evaluation validates the selected checkpoints, then writes `points.json`,
`grid_hv.json` and top-k Parquet files with provenance from the same generation pass.
Grid HV uses NDCG@10 and Novelty@10. Coverage@10 is reported separately.
The full test command excludes smoke runs and the split-validation pilot.

## Additional experiments

Build the Survival and Depth cache with a C++17 compiler and reuse it for both losses.
For a small check, pass `--smoke` to both commands and use fresh directories.

```bash
python -m scripts.beauty_conditional.pareto_cache --root "$ROOT" --cache "$ROOT/ranks"
python -m scripts.beauty_conditional.classic_full --root "$ROOT" \
    --pareto-cache "$ROOT/ranks" --output "$ROOT/rank-training"
```

Other entry points under [scripts/beauty_conditional](../scripts/beauty_conditional)
retain their own research protocols and input requirements.

- `pareto_full` and `omega_heads` cover the earlier multi-head interpolation experiments.
- `slate_full` compares positional and prefix-conditioned ordered lists of ten items.
- `sft_sweep` replays random catalog and SID substitutions on saved unseen top-10 lists.
- `diagnostics` includes the oracle beam check, sparse and recursive targets, gradient
  alignment, matched SID ranking and exact FiLM scores before beam pruning.
- The alpha and RT modules and [mor_amazon](../scripts/mor_amazon) cover earlier
  teacher, loss, shortlist and backbone studies. Historical replay can require
  the corresponding archived data and source checksums.

```bash
python -m scripts.beauty_conditional.diagnostics.oracle --root "$ROOT" \
    --users 16 --output "$ROOT/oracle.csv"
python -m pytest -q tests/test_beauty_preference_conditioning.py \
    tests/test_beauty_training_protocol.py tests/test_beauty_mogfn_diagnostics.py \
    tests/test_beauty_sequential_front.py tests/test_beauty_pareto_sampler.py
```

## Beam search

At each SID prefix, mask tokens without eligible catalog descendants, then
apply log-softmax over the remaining children before accumulating scores.
When history exclusion is enabled, seen items are removed before normalization.
A single eligible edge has log probability zero. Dead beams stay at minus infinity.
This applies to validation, test, candidate pools and native TIGER and GPT-2 beams.
The history policy and beam width are separate experimental choices.

Only reuse beam receipts with explicit eligible-child normalization. Re-evaluate
fixed checkpoints and repeat checkpoint selection if it depended on legacy beam
metrics. Do not mix legacy beam scores or derived comparisons into new results.
