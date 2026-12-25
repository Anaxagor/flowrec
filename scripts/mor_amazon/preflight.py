"""Verify conditioning, cached scoring, training allocations and archived SFT ranking metrics."""
import argparse
import copy
import importlib
import json
import math
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.evaluate import _write_json
from scripts.beauty_conditional.rt21_losses import dense_anchors
from scripts.beauty_conditional.rt22_preflight import CatalogAllocationAudit
from scripts.beauty_conditional.train import EligibleTrie, _move, eligible_mask, teacher_scores, unique_history
from scripts.sasrec_config_runner import training_item_popularity
from .models import candidate_logits, condition, decode, encode, make_student, valid_logp
from .train import DEFAULT_ROOT, METHODS, _optimizer, step_loss


def _full_gpt_logp(base, batch, trie, history, items):
    """Independent teacher-forcing reference. The full prompt is repeated for each path."""
    b, k = items.shape
    expanded = {key: value.repeat_interleave(k, 0) for key, value in batch.items()
                if torch.is_tensor(value) and value.ndim and len(value) == b}
    tokens = trie.tokens[items]
    expanded["target_token_ids"] = tokens.flatten(0, 1)
    expanded["target_token_mask"] = torch.ones_like(expanded["target_token_ids"], dtype=torch.bool)
    logits = base._forward_prefix_target(expanded).logits.reshape(b, k, tokens.size(-1), -1)
    return trie.transitions(logits, items, history)[0].sum(-1)


def _cache_errors(beam, candidate, dense32, dense64):
    """Check production FP32 scores against independently accumulated dense probabilities."""
    if dense64.dtype != torch.float64:
        raise ValueError("The uncached verification oracle requires FP64")
    stats = {"max_full_fp32_vs_fp64_error": (dense32.double()-dense64).abs().max().item()}
    for name, result in (("beam", beam), ("candidate", candidate)):
        if result.dtype != torch.float32:
            raise ValueError("Cache verification requires the production FP32 scores")
        error = (result.double()-dense64).abs()
        stats[f"max_cache_vs_full_{name}_error"] = error.max().item()
        stats[f"max_cache_vs_full_fp32_{name}_error"] = (result-dense32).abs().max().item()
        torch.testing.assert_close(result.double(), dense64, atol=1e-5, rtol=0,
                                   msg=lambda msg: f"FP32 cached {name} vs dense FP64: {msg}")
    return stats


@torch.no_grad()
def _initial_checks(ref, student, batch, trie, backbone):
    history = unique_history(batch)
    ids, lp = decode(ref, batch, trie, decoder="beam", k=10)
    ref_logits = candidate_logits(ref, encode(ref, batch), trie.tokens[ids])
    checks = {}
    if backbone == "gpt2":
        # Promote a separate copy of the exact FP32 parameters. On Ada, dense FP32
        # teacher forcing can itself miss the true SID log-probability by >1e-5.
        oracle = copy.deepcopy(student).double().eval().requires_grad_(False)
        oracle.model.set_attn_implementation("eager")
        checks["cache_reference"] = dict(schema=2, production="FP32 DynamicCache",
                                         independent="full sequence, FP64 eager attention",
                                         dense_fp32_diagnostics=True, atol=1e-5, rtol=0.)
    for w in (0., .5, 1.):
        with condition(student, w):
            state = encode(student, batch)
            actual = candidate_logits(student, state, trie.tokens[ids])
            beam_ids, scores = decode(student, batch, trie, decoder="beam", k=10)
            torch.testing.assert_close(actual, ref_logits, atol=1e-6, rtol=0)
            if not torch.equal(ids, beam_ids):
                raise ValueError(f"Zero-init Beam-10 IDs differ for omega={w}")
            torch.testing.assert_close(scores, lp, atol=1e-6, rtol=0)
            row = dict(max_logit_error=(actual-ref_logits).abs().max().item(),
                       max_beam_score_error=(scores-lp).abs().max().item(), beam_ids_equal=True)
            if backbone == "gpt2":
                candidate = valid_logp(student, state, trie, history, ids)
                dense32 = _full_gpt_logp(student.base, batch, trie, history, ids)
                with condition(oracle, w):
                    dense64 = _full_gpt_logp(oracle.base, batch, trie, history, ids)
                row.update(_cache_errors(scores, candidate, dense32, dense64))
            checks[str(w)] = row
    optimized, _ = decode(ref, batch, trie, decoder="beam", k=20, normalized=True, exclude_history=False)
    native = ref.generate(batch, num_beams=20, num_return_sequences=20, constrain_valid_sequences=True)
    matches = (trie.tokens[optimized] == native).all(-1)
    checks["archive_native_beam20_probe"] = dict(matching_ranks=int(matches.sum()), ranks=matches.numel())
    if backbone == "gpt2":
        width = ref._prefix(batch)[0].size(1)
        if width != 80 or ref.config.n_positions != 85 or width + 4 > ref.config.n_positions:
            raise ValueError("Archived GPT-2 position capacity mismatch")
        checks["position_capacity"] = dict(probe_prompt_width=width, max_recipe_width_with_target=84,
                                            capacity=ref.config.n_positions)
    return checks


@torch.no_grad()
def _probe_anchors(inputs, batch, trie):
    history = unique_history(batch)
    ids, scores = decode(inputs.model, batch, trie, decoder="beam", k=100)
    utility = scores.double() + 8 * inputs.novelty[ids].double().clamp_min(.05).log()
    dense = teacher_scores(inputs.teacher, batch)
    top, joint = dense_anchors(dense, inputs.novelty[1:], history)
    z = dense.double().masked_fill(~eligible_mask(history, trie.n), -torch.inf).logsumexp(1)
    return dict(sft_top=ids[:, 0], sft_joint_top=ids.gather(1, utility.argmax(1, keepdim=True)).flatten(),
                teacher_top=top, joint_top=joint, sasrec_log_z=z)


def _audit_steps(inputs, batch, trie, backbone, *, allow_blocked_gold=False):
    ref = inputs.model
    b = len(batch["user_ids"])
    omega = torch.linspace(0, 1, b, device=trie.tokens.device)
    anchors = _probe_anchors(inputs, batch, trie)
    findings = {}
    for method in METHODS:
        torch.manual_seed(42)
        model = make_student(ref)
        optimizer, _ = _optimizer(model, backbone)
        audit = CatalogAllocationAudit(b, trie.n)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    record_shapes=True) as profiler, audit:
            loss, stats = step_loss(model, ref, inputs, trie, batch, omega, method, anchors,
                                    allow_blocked_gold=allow_blocked_gold)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
        events = profiler.events()
        forbidden_inputs = [(event.name, shape) for event in events for shape in event.input_shapes
                            if tuple(shape) in audit.forbidden]
        if forbidden_inputs or not audit.operations or not events:
            raise ValueError(f"Catalog allocation profiler failed for {method}: {forbidden_inputs[:4]}")
        if not torch.isfinite(loss) or not grad > 0 or any(p.grad is not None for p in ref.parameters()):
            raise ValueError(f"Invalid preflight loss or gradients for {method}")
        findings[method] = dict(loss=loss.item(), gradient_norm=grad.item(),
                                audited_operations=audit.operations, profiler_events=len(events), **stats)
    return dict(probe_batch=b, catalog_size=trie.n, full_catalog_allocations=0, methods=findings)


def archive_protocol(directory, backbone):
    if backbone == "gpt2":
        settings = json.loads((directory / "resolved_config.json").read_text())["cli_args"]
        expected = json.loads((directory / "result.json").read_text())["splits"]
        ks = settings["test_ks"]
    else:
        expected = json.loads((directory / "metrics.json").read_text())
        settings = expected["protocol"]
        ks = settings["eval_ks"]
    beams = settings["eval_num_beams"]
    if tuple(ks) != (5, 10, 20) or beams != 20:
        raise ValueError(f"Unrecognized archived evaluation recipe: {beams=}, {ks=}")
    return ks, beams, {key: expected[key] for key in ("validation", "test")}


class _RankingTotals:
    def __init__(self, ks):
        self.rows = 0
        self.values = {k: dict(hr=0, ndcg=0., pop=0., covered=set()) for k in ks}

    def observe(self, target, items, popularity):
        self.rows += len(target)
        for k, values in self.values.items():
            top = items[:, :k]
            hits = top.eq(target[:, None])
            ranks = hits.nonzero()[:, 1]
            values["hr"] += len(ranks)
            values["ndcg"] += (ranks.double() + 2).log2().reciprocal().sum().item()
            values["pop"] += popularity[top].double().sum().item()
            values["covered"].update(top.unique().tolist())

    def snapshot(self):
        return dict(rows=self.rows, values={k: dict(v, covered=sorted(v["covered"]))
                                            for k, v in self.values.items()})

    def restore(self, snapshot):
        if set(map(int, snapshot["values"])) != set(self.values):
            raise ValueError("Archived metric cutoffs changed during resume")
        self.rows = snapshot["rows"]
        self.values = {int(k): dict(v, covered=set(v["covered"])) for k, v in snapshot["values"].items()}

    def metrics(self, catalog):
        if not self.rows:
            raise ValueError("Empty archive reproduction split")
        result = dict(num_examples=self.rows)
        for k, values in self.values.items():
            result.update({f"HR@{k}": values["hr"] / self.rows, f"NDCG@{k}": values["ndcg"] / self.rows,
                           f"Coverage@{k}": len(values["covered"]) / catalog,
                           f"ARP@{k}": values["pop"] / (self.rows * k)})
        return result


@torch.inference_mode()
def _reproduce(inputs, trie, backbone, directory, batch_size, checkpoint_dir):
    ks, beams, archive = archive_protocol(directory, backbone)
    pop = training_item_popularity(inputs.dm).cpu()
    device = next(inputs.model.parameters()).device
    reproduction = {}
    # Archived metrics used a different decoder. Only their schema and row counts apply.
    item_ids = {tuple(sid): i for i, sid in enumerate(trie.tokens[1:].tolist(), 1)}
    for split, archived in archive.items():
        reference = _RankingTotals(ks)
        dataset = inputs.dm.val_dataset if split == "validation" else inputs.dm.test_dataset
        loader = inputs.dm._eval_dataloader(dataset, batch_size=batch_size)
        optimized, eligible = _RankingTotals(ks), _RankingTotals([10])
        path = checkpoint_dir / f"preflight_archive_{split}.json"
        identity = dict(schema=2, normalized=True, backbone=backbone, split=split, rows=len(dataset),
                        input_manifest_sha256=inputs.manifest_sha256, batch_size=batch_size,
                        torch=str(torch.__version__), device=str(device))
        completed = 0
        saved = json.loads(path.read_text()) if path.is_file() else {}
        if saved.get("identity") == identity:
            completed = saved["batches"]
            reference.restore(saved["reference"])
            optimized.restore(saved["optimized"])
            eligible.restore(saved["eligible"])
            if optimized.rows != min(completed * batch_size, len(dataset)) or eligible.rows != optimized.rows or reference.rows != optimized.rows:
                raise ValueError(f"Archive evaluation progress is inconsistent at {path}")
        for idx, raw in enumerate(loader):
            if idx < completed:
                continue
            batch = _move(raw, device)
            target = batch["target_item_ids"].reshape(-1).cpu()
            # Both archived evaluation scripts used native constrained generate() with its
            # default exclude_seen_items=False and beam-20 for both final held-out splits.
            ids, _ = decode(inputs.model, batch, trie, decoder="beam", k=beams,
                            normalized=True, exclude_history=False)
            optimized.observe(target, ids.cpu(), pop)
            native = inputs.model.generate(batch, num_beams=beams, num_return_sequences=beams)
            native_ids = torch.tensor([[item_ids[tuple(sid)] for sid in row] for row in native.tolist()])
            reference.observe(target, native_ids, pop)
            ids, _ = decode(inputs.model, batch, trie, decoder="beam", k=10, normalized=True)
            eligible.observe(target, ids.cpu(), pop)
            if (idx + 1) % 64 == 0 or idx + 1 == len(loader):
                _write_json(path, dict(identity=identity, batches=idx + 1, optimized=optimized.snapshot(),
                                       eligible=eligible.snapshot(), reference=reference.snapshot()))
        actual = optimized.metrics(trie.n)
        expected = reference.metrics(trie.n)
        if set(archived) != set(actual) or archived["num_examples"] != len(dataset) or actual["num_examples"] != len(dataset):
            raise ValueError(f"Archived metric fields or row count differ on {split}")
        errors = {key: abs(value - expected[key]) for key, value in actual.items()}
        reproduction[split] = dict(expected=expected, observed=actual, absolute_errors=errors,
                                   normalized_eligible_beam10=eligible.metrics(trie.n))
    return reproduction


def _archive_errors(expected, actual):
    if set(expected) != set(actual) or actual["num_examples"] != expected["num_examples"]:
        raise ValueError("Archived metric fields or example counts differ")
    errors = {k: abs(float(actual[k]) - expected[k]) for k in expected}
    if not all(math.isfinite(v) for v in errors.values()):
        raise ValueError("Nonfinite archive reproduction metric")
    return errors


def _failed_report(path, dataset, backbone, inputs, directory):
    if not path.is_file():
        return None
    prior = json.loads(path.read_text())
    if (prior.get("dataset"), prior.get("backbone"), prior.get("input_manifest_sha256")) != (
            dataset, backbone, inputs.manifest_sha256):
        return None
    if prior.get("passed") is not False or prior.get("archive_recipe") != dict(
            normalized=True, exclude_history=False, beams=20, ks=[5, 10, 20], atol=1e-4):
        return None
    _, _, expected = archive_protocol(directory, backbone)
    rows = prior["reproduction"]
    if (set(rows) != set(expected) or set(prior["profiler"]["methods"]) != set(METHODS)
            or prior["profiler"]["full_catalog_allocations"] != 0
            or not all(prior["equivalence"][str(w)]["beam_ids_equal"] for w in (0., .5, 1.))):
        raise ValueError("Incomplete source preflight receipt")
    for split, archived in expected.items():
        row = rows[split]
        if (row["expected"]["num_examples"] != archived["num_examples"] or _archive_errors(row["expected"], row["observed"]) != row["absolute_errors"]
                or row["normalized_eligible_beam10"]["num_examples"] != archived["num_examples"]):
            raise ValueError(f"Inconsistent source preflight on {split}")
    return prior if any(max(row["absolute_errors"].values()) > 1e-4 for row in rows.values()) else None


def _native_batch_size(directory, backbone):
    if backbone == "tiger":
        return json.loads((directory / "run_config.json").read_text())["dataloader"]["validation_batch_size"]
    return json.loads((directory / "resolved_config.json").read_text())["cli_args"]["test_batch_size"]


def _native_reproduction(inputs, backbone, split, module, batch_size, expected):
    """Call the original evaluators, including GPT-2's per-split OOM chunk cap."""
    ks = (5, 10, 20)
    dataset = inputs.dm.val_dataset if split == "validation" else inputs.dm.test_dataset
    loader = inputs.dm._eval_dataloader(dataset, batch_size=batch_size)
    pop = training_item_popularity(inputs.dm).cpu().long()
    counts = {k: dict(valid=0, popularity_sum=0) for k in ks}
    if backbone == "tiger":
        lookup = module.CatalogIndex(inputs.model, inputs.dm)
        method = "items"
    else:
        lookup = module.SemanticIdItemLookup(inputs.dm.semantic_ids, inputs.dm.item2id)
        method = "lookup"
    original = getattr(lookup, method)

    def counted(*args):
        items = original(*args)
        for k in ks:
            top = items[:, :k]
            valid = top[top > 0]
            counts[k]["valid"] += valid.numel()
            counts[k]["popularity_sum"] += int(pop[valid].sum())
        return items

    setattr(lookup, method, counted)
    if backbone == "tiger":
        actual = module.evaluate_split(inputs.model, loader, lookup, ks=ks, num_beams=20)
    else:
        actual = module.evaluate_generation_ranking_metrics(
            inputs.model, loader, device=next(inputs.model.parameters()).device, lookup=lookup,
            item_popularity=pop, num_catalog_items=inputs.dm.num_items, ks=ks, num_beams=20,
            constrain_valid_sequences=True)
    integers = {}
    for k in ks:
        tally = counts[k]
        denominator = tally["valid"]
        if denominator <= 0 or actual[f"ARP@{k}"] != tally["popularity_sum"] / denominator:
            raise ValueError("Native ARP numerator or denominator disagrees with evaluator")
        observed = {f"ARP@{k}": (denominator, tally["popularity_sum"]),
                    f"HR@{k}": (int(actual["num_examples"]), None),
                    f"Coverage@{k}": (inputs.dm.num_items, None)}
        for key, (den, num) in observed.items():
            value = actual[key] * den
            archive_value = expected[key] * den
            if num is None:
                num = round(value)
            exact = abs(archive_value - round(archive_value)) < 1e-6
            integers[key] = dict(denominator=den, observed_numerator=num,
                                 archive_implied_numerator=round(archive_value) if exact else None,
                                 numerator_delta=num - round(archive_value) if exact else None)
    return dict(observed=actual, absolute_errors=_archive_errors(expected, actual), integer_counts=integers)


def _fallback(inputs, backbone, directory, dest, prior):
    module_name = ("scripts.exp2-tuned-params.sft_finetune_control" if backbone == "tiger"
                   else "scripts.exp1-standard-params.run_gpt2_sft_all")
    module = importlib.import_module(module_name)
    batch = _native_batch_size(directory, backbone)
    device = next(inputs.model.parameters()).device
    source_hash = sha256_file(dest / "preflight_failed.json")
    identity = dict(schema=2, evaluator=module_name, source_sha256=sha256_file(module.__file__),
                    model_source_sha256=sha256_file(importlib.import_module(type(inputs.model).__module__).__file__),
                    fallback_source_sha256=sha256_file(__file__), input_manifest_sha256=inputs.manifest_sha256,
                    prior_failed_sha256=source_hash, dataset=prior["dataset"], backbone=backbone,
                    torch=str(torch.__version__), device=str(device), batch_size=batch,
                    gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    beams=20, ks=[5, 10, 20], normalized=True, exclude_history=False, atol=1e-4)
    for split, row in prior["reproduction"].items():
        if max(row["absolute_errors"].values()) <= 1e-4:
            row["archive_decoder"] = "optimized"
            continue
        path = dest / f"preflight_native_{split}.json"
        key = dict(identity, split=split)
        cached = json.loads(path.read_text()) if path.is_file() else {}
        if cached.get("identity") == key:
            result = cached["result"]
        else:
            result = _native_reproduction(inputs, backbone, split, module, batch, row["expected"])
            _write_json(path, dict(identity=key, result=result))
        if _archive_errors(row["expected"], result["observed"]) != result["absolute_errors"]:
            raise ValueError("Inconsistent cached native metrics")
        row["optimized_observed"] = row["observed"]
        row["optimized_absolute_errors"] = row["absolute_errors"]
        row.update(result, archive_decoder="native")
    prior["native_archive_fallback"] = identity
    failures = [(split, k, v) for split, row in prior["reproduction"].items()
                for k, v in row["absolute_errors"].items() if v > 1e-4]
    prior["passed"] = not failures
    if failures:
        _write_json(dest / "preflight_native_failed.json", prior)
        raise ValueError(f"Native archive reproduction still differs beyond 1e-4: {failures}")
    _write_json(dest / "preflight.json", prior)
    return prior


def check(dataset, backbone, root, device, eval_batch_size, *, probe_only=False, native_fallback=False):
    from .inputs import load_inputs

    dest = root / dataset / backbone
    dest.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(dataset, backbone, root=root)
    inputs.model.to(device).eval().requires_grad_(False)
    directory = root / "inputs" / dataset / backbone
    if not probe_only:
        prior = _failed_report(dest / "preflight_failed.json", dataset, backbone, inputs, directory)
        if prior is not None:
            return _fallback(inputs, backbone, directory, dest, prior)
        if native_fallback:
            raise ValueError("Explicit native fallback requires a matching failed optimized preflight")
    inputs.teacher.to(device).eval().requires_grad_(False)
    inputs.novelty = inputs.novelty.to(device)
    trie = EligibleTrie(inputs.tokens, device)
    rows, collate = create_indexed_parts(inputs.dm, None)
    probes = torch.linspace(0, len(rows) - 1, 6).long().tolist()
    histories = inputs.dm.train_dataset.examples.history_item_ids
    probes[-1] = next(i for i, hist in enumerate(histories) if len(hist) == 20)
    batch = _move(collate(probes), device)
    torch.manual_seed(42)
    model = make_student(inputs.model)
    initial = _initial_checks(inputs.model, model, batch, trie, backbone)
    del model
    report = dict(dataset=dataset, backbone=backbone, input_manifest_sha256=inputs.manifest_sha256,
                  probe_rows=probes, equivalence=initial, profiler=_audit_steps(
                      inputs, batch, trie, backbone, allow_blocked_gold=dataset == "instruments"))
    _write_json(dest / "preflight_probe.json", report)
    if probe_only:
        return report
    report["archive_recipe"] = dict(normalized=True, exclude_history=False, beams=20, ks=[5, 10, 20],
                                   atol=1e-4)
    report["reproduction"] = _reproduce(inputs, trie, backbone, root / "inputs" / dataset / backbone,
                                         eval_batch_size, dest)
    failures = [(split, key, error) for split, row in report["reproduction"].items()
                for key, error in row["absolute_errors"].items() if error > 1e-4]
    report["passed"] = not failures
    if failures:
        _write_json(dest / "preflight_failed.json", report)
        return _fallback(inputs, backbone, directory, dest, report)
    _write_json(dest / "preflight.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("beauty", "instruments"), required=True)
    parser.add_argument("--backbone", choices=("tiger", "gpt2"), required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--probe-only", action="store_true", help="Run model/profiler checks without issuing a pass")
    parser.add_argument("--archive-native-fallback", action="store_true",
                        help="Require a matching failed optimized receipt and retry its failing splits natively")
    args = parser.parse_args()
    if args.probe_only and args.archive_native_fallback:
        parser.error("--probe-only and --archive-native-fallback are mutually exclusive")
    check(args.dataset, args.backbone, args.root, args.device, args.eval_batch_size, probe_only=args.probe_only,
          native_fallback=args.archive_native_fallback)
