"""Build a self-contained Pareto report from completed Beauty queue receipts."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


GRID = [0, .25, .5, .75, 1]


def point(arm, seed, omega, epoch, split, source):
    suffix = "10" if split == "test" else ""
    metrics = {k: source[k + suffix] for k in ("ndcg", "novelty")}
    if suffix:
        metrics["coverage"] = source["coverage10"]
    if omega not in GRID or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in metrics.values()):
        raise ValueError("Invalid metric or weight")
    return dict(arm=arm, seed=seed, w=omega, epoch=epoch, split=split, **metrics)


def plot_points(cfg, digest, cell, arm, seed, method, result, tests, bundle, test_hash):
    best = result["best"]
    if not best:
        return []
    val = best["validation"]
    fixed = cfg.get("fixed_omega")
    weights = [None] if fixed is not None else GRID
    rows = val.get("points", [val])
    if not (cfg["input_manifest"] == bundle and cfg["accuracy_floor"] == .95
            and cfg["beam_width"] == cfg["num_return_sequences"] == 10
            and cfg["test_beam_width"] == cfg["test_num_return_sequences"] == 20
            and [r["omega"] for r in rows] == weights):
        raise ValueError("Unexpected validation grid")
    out = []
    for r in rows:
        if not (r["split"] == "validation" and r["users"] == 22363
                and r["beam_normalization"] == "eligible_children"
                and r["history_policy"] == "exclude_observed_history"
                and r["input_manifest_sha256"] == bundle and r["checkpoint"] == val["checkpoint"]
                and r["num_beams"] == r["num_return_sequences"] == 10):
            raise ValueError("Invalid validation record")
        w = fixed if fixed is not None else r["omega"]
        out.append(point(arm, seed, w, best["epoch"], "validation", r))
        test = tests.get((cell, r["omega"]))
        if test is None:
            continue
        if not (test["split"] == "test" and test["test_sha256"] == test_hash and test["input_manifest_sha256"] == bundle
                and test["method"] == method and test["seed"] == seed and test.get("fixed_omega") == fixed
                and test["config_sha256"] == digest and test["checkpoint_sha256"] == val["checkpoint"]
                and test["best_epoch"] == best["epoch"] and test["exclude_seen_items"]
                and test["beam_normalization"] == "eligible_children"
                and test["num_beams"] == test["num_return_sequences"] == 20):
            raise ValueError("Mismatched test result")
        out.append(point(arm, seed, w, best["epoch"], "test", test))
    return out


def add_coverage(points, record, digest, cell, checkpoint, bundle):
    """Attach the verified validation replay only, without overriding test metrics."""
    source = record["source"]
    expected = dict(split="validation", beam=10, eligible_children=True, exclude_seen=True,
                    bundle=bundle, users=22363, catalog=12101, config=digest, run=cell,
                    checkpoint=checkpoint, epoch=points[0]["epoch"])
    if any(source.get(k) != v for k, v in expected.items()):
        raise ValueError("Coverage provenance mismatch")
    validation = [p for p in points if p["split"] == "validation"]
    replay = record["points"]
    if len(replay) != len(validation):
        raise ValueError("Incomplete coverage grid")
    for p, r in zip(validation, replay):
        if not (r["omega"] == (None if p["arm"].startswith("fixed_") else p["w"])
                and type(r["distinct"]) is int and 10 <= r["distinct"] <= source["catalog"]
                and abs(r["ndcg"] - p["ndcg"]) < 1e-10
                and abs(r["novelty"] - p["novelty"]) < 1e-10):
            raise ValueError("Invalid coverage point")
    for p, r in zip(validation, replay):
        p["coverage"] = r["distinct"] / source["catalog"]


def read_points(root, method, bundle, test_hash):
    replay = root / "validation_coverage/points.json"
    coverage = json.loads(replay.read_bytes()) if replay.exists() else {}
    test_path = root / "test/points.json"
    records = json.loads(test_path.read_bytes()) if test_path.exists() else []
    tests = {(r["run"], r["omega"]): r for r in records}
    if len(tests) != len(records):
        raise ValueError(f"Duplicate test rows in {test_path}")
    points = []
    for path in sorted(root.glob("*/config.json")):
        cfg = json.loads(path.read_bytes())
        if cfg.get("smoke") or cfg.get("sampler") == "target_iid":
            continue
        fixed = cfg.get("fixed_omega")
        arm = f"fixed_{fixed:g}" if fixed is not None else cfg["architecture"]["injection"]
        if not (cfg["dataset"] == "beauty" and cfg["backbone"] == "tiger"
                and cfg["cells"] == [["F1", method]] and cfg["loss"] == method
                and cfg["sampler"] == "sasrec_curriculum" and cfg["tau"] == 8
                and cfg["normalization"] == "eligible_children" and cfg["exclude_history"]
                and cfg["generation_exclude_seen_items"] and (fixed is not None or cfg["architecture"]["encoding"] == "raw")
                and arm == path.parent.name and cfg["seeds"] == [42, 43, 44]):
            raise ValueError(f"Unexpected queue configuration in {path}")
        config_hash = digest(path)
        for seed in cfg["seeds"]:
            directory = path.parent / f"seed-{seed}" / f"F1_{method}"
            result_path = directory / "result.json"
            if not result_path.exists():
                continue
            result = json.loads(result_path.read_bytes())
            expected = dict(seed=seed, reward="F1", method=method, config=config_hash)
            if any(result["meta"][k] != v for k, v in expected.items()):
                raise ValueError(f"Mismatched result in {directory}")
            cell = str(directory.relative_to(root))
            rows = plot_points(cfg, config_hash, cell, arm, seed, method, result, tests, bundle, test_hash)
            if rows and cell in coverage:
                checkpoint = result["best"]["validation"]["checkpoint"]
                add_coverage(rows, coverage[cell], config_hash, cell, checkpoint, bundle)
            points.extend(rows)
    return dict(points=points)


def render(root, base, output):
    inputs = root / "inputs/beauty"
    bundle = digest(inputs / "manifest.json")
    test_hash = digest(inputs / "test.parquet")
    series = [read_points(base / loss, loss, bundle, test_hash) for loss in ("prefix_ce", "db", "tb")]
    refs = base / "baselines.json"
    baselines = json.loads(refs.read_bytes()) if refs.exists() else []
    for ref in baselines:
        model, split = ref["model"], ref["split"]
        width = {"validation": 10, "test": 20}[split]
        protocol = {"tiger": "eligible_children", "sasrec": "full_catalog"}[model]
        if not (ref["input_manifest_sha256"] == bundle and ref["exclude_seen_items"]
                and ref["users"] == 22363 and ref["protocol"] == protocol
                and ref["beam"] == (width if model == "tiger" else None)
                and ref["split_sha256"] == digest(inputs / f"{split}.parquet")
                and ref["checkpoint"] == digest(inputs / model / "best.pt")):
            raise ValueError(f"Mismatched baseline for {model} on {split}")
    assets = Path(__file__).with_name("report_assets")
    page = (assets / "report.html").read_text()
    page = page.replace("/*STYLE*/", (assets / "pareto.css").read_text())
    page = page.replace("/*CHART*/", (assets / "pareto.js").read_text())
    data = json.dumps(dict(series=series, baselines=baselines), allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page.replace("/*DATA*/", data.replace("<", "\\u003c")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Prepared input bundle root")
    parser.add_argument("--base", type=Path, required=True, help="Parent of the per-loss directories")
    parser.add_argument("--output", type=Path, required=True, help="Destination HTML file")
    args = parser.parse_args()
    render(args.root, args.base, args.output)
