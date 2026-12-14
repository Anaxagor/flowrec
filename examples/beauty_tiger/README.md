# Beauty 2014 · TIGER · leave-one-out

Compare a tuned TIGER checkpoint with two independent continuations from the
same weights. **SFT-only** uses token cross-entropy on the ground-truth item.
**GFlow-TB** adds trajectory balance. Set `EXTRAS = True` for Item CE, Prefix CE
and Q-function MSE. Each method starts from the initial TIGER checkpoint.

## Python notebooks

Open these notebooks in Jupyter with a Python 3.11 kernel and the pinned
FlowRec dependencies. Both use the Python API directly and include outputs
from short CPU runs on the Beauty files listed below.

1. [Pretrain TIGER and SASRec](01_pretrain.ipynb) shows semantic ID collisions,
   builds the leave-one-out split and trains both models. It loads the released
   IDs by default. `REBUILD_IDS = True` also embeds the catalog with MiniLM and
   trains the RQ-VAE, even in smoke mode.
2. [Fine-tune and evaluate](02_finetune.ipynb) can start independently from
   released weights. Inspect the candidates and rewards, check the TB formula
   against FlowRec, calibrate the loss and compare validation and test metrics.
   Set `EXTRAS = False` for just SFT-only and GFlow-TB.

Keep `SMOKE = True` for a walkthrough. The small batches demonstrate the
pipeline and do not support ranking the methods. For full training, set
`SMOKE = False` in both notebooks and copy the `PRETRAIN` value printed by
the first into the second. Outputs go to new folders under
`experiments/beauty_notebooks/`. If the kernel starts outside the checkout,
set `FLOWREC_ROOT` to the FlowRec repository root before starting the kernel.

## Quick start

From the repository root, activate Python 3.11 and install
`python -m pip install -r requirements.txt`. The examples target
[main, 1492d96](https://github.com/Anaxagor/flowrec/tree/1492d961ad6c133c0e446b309fba85167e8bf0f9).
Use the Beauty **2014** Parquet files under `data/raw/dataframe_format/`
or set `RAW` to the directory containing both files.

| File | Columns in the tested inputs |
| --- | --- |
| `reviews_beauty_2014.parquet` | `reviewerID`, `asin`, `overall`, `unixReviewTime`, `verified` |
| `meta_beauty_2014.parquet` | `asin`, `title`, `description`, `categories` |

The repository supplies the initial weights and semantic IDs. Supply the
review and metadata files separately. The expected split has 131,413 training
prefixes, 22,363 validation users, 22,363 test users and 12,101 items.
