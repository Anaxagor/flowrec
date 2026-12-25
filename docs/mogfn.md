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

The single-loss smoke check uses seed 42, 64 training examples and 256
validation histories for one epoch. The full Output Concat example uses Prefix CE
on seeds 42, 43 and 44. Override the recipe with `--loss=db` or `--loss=tb`.
For target sampling, use the matching `sequential_<loss>.args` recipe.

## Reproduce the 108-run comparison

Each queue covers 12 settings on the same three seeds. Choose one loss per GPU.
The following command **only prints** the training and test commands.

```bash
OUT=artifacts/beauty-queues
python -m scripts.beauty_conditional.queue_args prefix_ce \
    --root "$ROOT" --output "$OUT" --test-after-training
```

Append `--execute` to run. Use `db` and `tb` for the other two queues.
Each loss has a separate lock and a saved plan in `$OUT/<loss>/queue.json`.
Use separate devices when running concurrently. Reuse an output directory
only for the identical plan, inputs and source revision.

| Settings per loss | Model | Auxiliary training paths |
| --- | --- | --- |
| 5 | Fixed ω at 0, 0.25, 0.5, 0.75, 1 | Purchase and three curriculum negatives without replacement |
| 4 | Output Concat, Decoder Additive, Decoder FiLM, Output FiLM with raw preferences | Same curriculum |
| 3 | Output Concat with Classic (F1), Ray or Integrated | Three independent target draws with replacement. Purchase used for SFT only |

All variants use SFT plus a calibrated auxiliary loss. The first nine and Classic
use the geometric reward with τ = 8. Ray iteratively selects ten items along one
preference direction. Integrated averages the rank-discounted targets over directions.

For each history and preference, let `q(i) = R(i) / sum_j R(j)` over **all eligible
catalog items**. A semantic ID has a unique path, so the backward probability is one.
TB minimizes the mean squared difference between the summed forward log probabilities
and `log q(i)`. The normalizer is exact, including items outside the sampled paths.
DB matches log probabilities per step. Prefix CE matches the full child distribution
at visited prefixes. A forbidden SID or a sampled path with zero target mass fails training.

### Selection and test

- Exclude history before normalization. Default validation uses beam 10 and test uses beam 20.
- Select the largest validation HV in NDCG@10 × Novelty@10. At ω = 1 require at least
  95% of the initial SFT NDCG@10. The floor only applies to the Fixed model at ω = 1
  and to the relevance endpoint of each conditional model.
- For Fixed, each run selects by its single-point area. Compute the joint test HV
  only for a complete five-weight grid per loss and seed. Pass all five directories
  together with repeated `--training` flags when running `pareto_test` manually.
- A run with no eligible epoch records `no_feasible_checkpoint` and contributes no
  test points. Otherwise training writes `best.pt`. Test verifies source, checkpoint,
  selection history and export checksums. It writes `points.json`, `grid_hv.json`
  and recommendation Parquets from the same generation pass.

### Offline Pareto report

For the default 10/20 protocol the following optional steps add CPU baselines and
validation coverage. Run the coverage replay on CUDA once per completed loss queue.
It checks NDCG and novelty against the selected epoch and writes a separate receipt.
Test coverage is already in the test points.

```bash
python -m scripts.beauty_conditional.baseline_points --root "$ROOT" --output "$OUT/baselines.json"
python -m scripts.beauty_conditional.validation_coverage prefix_ce --root "$ROOT" --output "$OUT"
python -m scripts.beauty_conditional.pareto_report --root "$ROOT" --base "$OUT" --output "$OUT/pareto.html"
```

Open the HTML file locally. Regenerate it to include newly completed runs.
The report compares the nine curriculum settings. Target sampling stays separate.
Choose Coverage@10 or Novelty@10, validation or test, and individual seeds or
the complete three-seed mean. Lines follow ω. The frontier uses nondominated
visible points. No server, SSH credentials or model inference is needed to plot.

## Additional experiments

The linear, hierarchical and logit pilot recipes have separate selection protocols.
The MLP and reward-pair controls in `configs/mogfn/historical/` use validation
NDCG@5 at beam 5 and allow seen items. Their `--historical-beam` flag changes width
and history policy. Eligible-child normalization remains mandatory. Keep results
from those protocols separate from the 108-run comparison.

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
    tests/test_beauty_sequential_front.py tests/test_beauty_pareto_sampler.py \
    tests/test_beauty_eligible108.py tests/test_beauty_pareto_report.py
node scripts/beauty_conditional/report_assets/test_pareto.js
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
