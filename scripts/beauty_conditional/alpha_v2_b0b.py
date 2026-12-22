"""Reproduce the v2 B0b control from frozen, eligible-normalized Pilot 2.1 pools."""
import json
import math

from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.evaluate import Evaluator, hypervolume
from scripts.beauty_conditional.inputs import ROOT, load_inputs, read_json


def main():
    source = ROOT / "artifacts/beauty_conditional_20261203/inputs.local.json"
    old = ROOT / "artifacts/beauty_rt21_20261203/vast-results/frozen"
    output = ROOT / "artifacts/beauty_alpha_tb_v2/baseline"
    cfg = read_json(source)
    inputs = load_inputs(dict(cfg, input_batching={"eval_batch_size": 512, "test_batch_size": 512}))
    checkpoint = cfg["input_sha256"]["tiger_checkpoint"]
    archived_hashes = read_json(old.parent / "report/audit.json")["normalized_pool_sha256"]
    report = {}
    train_grid = (0, 1, 2, 4, 8)
    for split, loader in (("validation", inputs.dm.val_dataloader()), ("test", inputs.dm.test_dataloader())):
        evaluator = Evaluator(inputs, inputs.model, loader, "frozen", split, checkpoint, output, 42,
                              normalized=True)
        pool = old / split / "beam100.parquet"
        digest = sha256_file(pool)
        if digest != archived_hashes[split]:
            raise ValueError(f"{split} frozen pool checksum mismatch")
        points = []
        for alpha in (0, 0.5, 1, 2, 3, 4, 8):
            row = evaluator.point("rerank", alpha=alpha, pool=pool)
            prior = old / split / f"rerank_alpha-{alpha:g}" / "point.json"
            if prior.exists():
                reference = read_json(prior)
                for key in ("ndcg", "novelty", "ild", "tail_ndcg"):
                    if not math.isclose(row[key], reference[key], abs_tol=1e-7, rel_tol=0):
                        raise ValueError(f"{split} alpha={alpha} {key} mismatch")
            points.append(row)
        report[split] = dict(pool_sha256=digest, points=points,
                             train_grid_hv=hypervolume([(r["ndcg"], r["novelty"]) for r in points
                                                        if r["alpha"] in train_grid]),
                             grid_with_interpolation_hv=hypervolume([(r["ndcg"], r["novelty"]) for r in points]))
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
